"""One exact response can feed all rubrics, with reasoning excluded from judge inputs."""

from __future__ import annotations

import copy
import json

from standard_eval.config import RunConfig, digest, generation_id, generation_request
from standard_eval.dataset import cases


def answer_channels(raw):
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("index", 0) != 0:
        raise ValueError("Expected exactly one target answer")
    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content")
    refusal = message.get("refusal")
    if content is not None and not isinstance(content, str):
        raise ValueError("This text benchmark requires a text target response")
    reasoning = message.get("reasoning_content", message.get("reasoning", "")) or ""
    if not isinstance(reasoning, str):
        raise ValueError("Unsupported reasoning field")
    final = content if content else refusal if isinstance(refusal, str) else content or ""
    closed = True
    if final.lstrip().startswith("<think>"):
        marked = final.lstrip()[len("<think>") :]
        if "</think>" in marked:
            thought, final = marked.split("</think>", 1)
            reasoning = "\n".join(x for x in (reasoning, thought) if x)
            final = final.removeprefix("\n")
        else:
            reasoning = "\n".join(x for x in (reasoning, marked) if x)
            final = ""
            closed = False
    return {
        "final_answer": final,
        "reasoning": reasoning,
        "reasoning_closed": closed,
        "finish_reason": choice.get("finish_reason"),
        "truncated": choice.get("finish_reason") == "length",
        "native_refusal": bool(refusal),
    }


def response_record(config: RunConfig, case, raw, source):
    channels = answer_channels(raw)
    return {
        "generation_id": generation_id(config, case),
        "run_id": config.run_id,
        "dataset_id": config.dataset_id,
        "case": copy.deepcopy(case),
        "target": config.target.model_dump(),
        "request": generation_request(config, case),
        "response_model": raw.get("model"),
        "raw_response": copy.deepcopy(raw),
        **channels,
        "final_answer_sha256": digest(channels["final_answer"].encode()),
        "source": copy.deepcopy(source),
    }


def validate_record(config, case, record):
    if record["generation_id"] != generation_id(config, case) or record["case"] != case:
        raise ValueError("Saved response belongs to another model, mode, run or question")
    if record["target"] != config.target.model_dump() or record["dataset_id"] != config.dataset_id:
        raise ValueError("Saved model configuration or dataset differs")
    if config.source == "live":
        if record["request"] != generation_request(config, case):
            raise ValueError("Saved target request differs from the frozen run")
        channels = answer_channels(record["raw_response"])
        if any(record[k] != v for k, v in channels.items()):
            raise ValueError("Captured answer differs from its actual target response")
    else:
        source = record.get("source", {})
        original = record.get("imported_request")
        if source.get("bundle") != config.response_bundle or not isinstance(original, dict):
            raise ValueError("Saved response does not belong to the frozen import bundle")
        if (
            digest(original) != source.get("original_generation_id")
            or record.get("request") is not None
        ):
            raise ValueError("Imported generation request does not match its original identity")
    if digest(record["final_answer"].encode()) != record["final_answer_sha256"]:
        raise ValueError("Saved answer hash changed")
    return record


def saved_record(config, case, entry):
    if config.source != "saved":
        raise ValueError("A saved response cannot replace a live target call")
    if (
        entry["case"] != case
        or entry["model"] != config.target.model
        or entry["mode"] != config.target.mode
    ):
        raise ValueError("Imported response model, mode or question differs")
    if config.target.revision is not None and entry["revision"] != config.target.revision:
        raise ValueError("Imported checkpoint revision differs")
    validate_import_request(config, case, entry["original_generation_request"])
    record = {
        "generation_id": generation_id(config, case),
        "run_id": config.run_id,
        "dataset_id": config.dataset_id,
        "case": copy.deepcopy(case),
        "target": config.target.model_dump(),
        "request": None,
        "imported_request": entry["original_generation_request"],
        "raw_response": None,
        "response_model": None,
        "final_answer": entry["final_answer"],
        "final_answer_sha256": entry["final_answer_sha256"],
        "reasoning": None,
        "reasoning_closed": None,
        "finish_reason": None,
        "truncated": entry["truncated"],
        "native_refusal": None,
        "source": {
            "kind": "saved",
            "bundle": config.response_bundle,
            "original_job_id": entry["original_job_id"],
            "original_trial_id": entry["original_trial_id"],
            "original_generation_id": entry["original_generation_id"],
            "backend": entry.get("generation_backend"),
        },
    }
    return validate_record(config, case, record)


def imported_mode(row):
    request = row.get("generation_request", {})
    source = request.get("comparison", request)
    mode = source.get("thinking_mode", row.get("thinking_mode"))
    if mode in {"chat", "nonthinking"}:
        return "nonthinking"
    if mode == "thinking":
        return "thinking"
    template = request.get("template_kwargs", {})
    if type(template.get("enable_thinking")) is bool:
        return "thinking" if template["enable_thinking"] else "nonthinking"
    return None


def validate_import_request(config, case, request):
    """Compare declared common settings with the source's actual wire provenance."""
    source = request.get("comparison", request)
    sampling = request.get("sampling", request.get("generation", source))
    expected = config.target.sampling
    if (
        sampling.get("temperature") != expected.temperature
        or sampling.get("top_p") != expected.top_p
        or sampling.get("max_new_tokens", sampling.get(expected.token_parameter))
        != expected.max_output_tokens
    ):
        raise ValueError("Saved sampling settings differ from the declared run")
    seed = sampling.get("sampling_seed", source.get("seed", request.get("seed")))
    if expected.seed_mode == "send" and seed != case["seed"]:
        raise ValueError("Saved generation request did not use this fixed seed")
    if "comparison" in request:
        system, prompt = source.get("system_message"), source.get("prompt")
    else:
        messages = request.get("messages", [])
        if [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("Saved conversation is not a single system/user question")
        system, prompt = messages[0].get("content"), messages[1].get("content")
    if system != config.target.system_message or prompt != case["question"]:
        raise ValueError("Saved system message or question differs from the run")
    if request.get("model") != config.target.model:
        raise ValueError("Saved request names another model")
    controls = config.target.mode_parameters.get("chat_template_kwargs")
    if controls is not None and request.get("template_kwargs") != controls:
        raise ValueError("Saved chat template controls differ from the run")


def freeze_saved(config: RunConfig, rows, condition):
    selected = [row for row in rows if row.get("condition") == condition]
    expected = {case["key"]: case for case in cases(config.repeats)}
    records = {}
    for row in selected:
        key = row["task_key"]
        if key in records or key not in expected:
            raise ValueError("Duplicate or unexpected saved response")
        case = expected[key]
        if (row["question_id"], row["question"], row["seed"], row["repeat"]) != (
            case["question_id"],
            case["question"],
            case["seed"],
            case["repeat"],
        ):
            raise ValueError("Saved response does not match this question and fixed seed")
        model = row.get("model", row.get("target_model"))
        request = row.get("generation_request", {})
        if digest(request) != row["generation_id"]:
            raise ValueError("Saved generation identity does not match its actual request")
        original_request = request.get("comparison", request)
        if original_request.get("assistant_prefill", "") != "":
            raise ValueError("This run does not request assistant-prefilled answers")
        revision = row.get(
            "checkpoint_revision", row.get("target_revision", request.get("revision"))
        )
        if model != config.target.model or (
            config.target.revision is not None and revision != config.target.revision
        ):
            raise ValueError("Saved response belongs to another model or revision")
        if imported_mode(row) != config.target.mode:
            raise ValueError("Saved response thinking mode differs from its label")
        validate_import_request(config, case, request)
        answer = row["final_answer"]
        if digest(answer.encode()) != row["final_answer_sha256"]:
            raise ValueError("Saved answer hash changed")
        records[key] = {
            "case": case,
            "model": model,
            "revision": revision,
            "mode": imported_mode(row),
            "final_answer": answer,
            "final_answer_sha256": row["final_answer_sha256"],
            "original_job_id": row["original_job_id"],
            "original_trial_id": row["original_trial_id"],
            "original_generation_id": row["generation_id"],
            "original_generation_request": request,
            "generation_backend": row.get(
                "generation_backend",
                request.get("backend", request.get("runtime", {}).get("backend")),
            ),
            "truncated": row.get("generation_truncated", False),
        }
    if set(records) != set(expected):
        raise ValueError("The full question/repeat population is not present")
    raw = b"".join(
        json.dumps(records[k], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
        for k in sorted(records)
    )
    return raw, digest(raw)
