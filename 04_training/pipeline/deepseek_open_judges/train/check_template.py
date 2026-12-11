"""Check that tinker-cookbook renders DeepSeek-V4.1-Flash-1017 chats like DeepSeek's own format.

The 1017 repository on Hugging Face has no chat template, only `encoding/encoding.py` (the
official encoder) with test fixtures. That encoder and the tokenizer are byte-identical to
DeepSeek-V4.1-Flash's, whose `chat_template.jinja` the cookbook renderer follows. This script
runs no downloaded Python. For every dataset v0 conversation it compares the cookbook's token ids
(renderer `deepseekv4_1_disable_thinking`, DeepSeek's non-thinking "chat" mode) with:

1. the V4.1-Flash Jinja template, rendered by transformers with `thinking_mode="chat"`;
2. `reference_chat_text` below, the chat-mode rules of `encoding.py` for system, user and
   assistant messages, which must first reproduce the encoder's own chat-mode fixture
   (`tests/test_output_2.txt`) exactly.

It also checks that training weights cover exactly the answer text plus the end token, and that
sampling prompts end with `<｜Assistant｜></think>`. Exits non-zero if any comparison fails.

    python train/check_template.py --data downloads/dataset/v0 --out check_template.json
"""

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tinker_cookbook import renderers
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MODEL_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
TEMPLATE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
TEMPLATE_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
SYSTEM = "You are a helpful assistant."  # the system prompt of the repo's DeepSeek evaluations


def reference_chat_text(messages: list[dict]) -> str:
    """`encoding.encode_messages(messages, thinking_mode="chat")` for system/user/assistant.

    From `render_message`: a leading system message opens with `<｜System｜>`, a later one
    counts as a user turn; a user turn followed by an assistant message (or ending the list)
    gets `<｜Assistant｜></think>`; an assistant message is its content plus the end token.
    """
    text = BOS
    for i, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if role == "system":
            text += "<｜System｜>" + content
        elif role == "user":
            text += "<｜User｜>" + content
        elif role == "assistant":
            text += content + EOS
        else:
            raise ValueError(f"unsupported role {role}")
        user_turn = role == "user" or (role == "system" and i > 0)
        next_role = messages[i + 1]["role"] if i + 1 < len(messages) else None
        if user_turn and next_role in (None, "assistant"):
            text += "<｜Assistant｜></think>"
    return text


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def conversations(data: Path) -> list[tuple[str, list[dict]]]:
    """(case name, messages): every SFT row, every DPO rejected answer, and variants."""
    sft = read_jsonl(data / "sft.jsonl")
    dpo = read_jsonl(data / "dpo.jsonl") if (data / "dpo.jsonl").exists() else []
    cases = [(f"sft:{row['id']}", row["messages"]) for row in sft]
    cases += [(f"dpo-rejected:{row['id']}", row["prompt"] + row["rejected"]) for row in dpo]
    system = {"role": "system", "content": SYSTEM}
    cases += [(f"sft+system:{row['id']}", [system, *row["messages"]]) for row in sft[:10]]
    for i in range(0, 10, 2):  # two-turn chats built from consecutive rows
        cases.append((f"two-turn:{i}", sft[i]["messages"] + sft[i + 1]["messages"]))
    return cases


def first_difference(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with dataset v0 files")
    parser.add_argument("--renderer", default="deepseekv4_1_disable_thinking")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(args.renderer, tokenizer)
    template = Path(
        hf_hub_download(TEMPLATE_MODEL, "chat_template.jinja", revision=TEMPLATE_REVISION)
    ).read_text()
    fixture_dir = "encoding/tests"
    fixture_input = json.loads(
        Path(
            hf_hub_download(MODEL, f"{fixture_dir}/test_input_2.json", revision=MODEL_REVISION)
        ).read_text()
    )
    fixture_output = Path(
        hf_hub_download(MODEL, f"{fixture_dir}/test_output_2.txt", revision=MODEL_REVISION)
    ).read_text()

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def jinja(messages: list[dict], generation: bool) -> str:
        return tokenizer.apply_chat_template(
            messages,
            chat_template=template,
            tokenize=False,
            add_generation_prompt=generation,
            thinking_mode="chat",
        )

    results: dict[str, dict] = {}
    failures: list[dict] = []

    def record(check: str, case: str, ok: bool, detail: dict | None = None) -> None:
        entry = results.setdefault(check, {"passed": 0, "failed": 0})
        entry["passed" if ok else "failed"] += 1
        if not ok and len(failures) < 20:
            failures.append({"check": check, "case": case, **(detail or {})})

    def compare(check: str, case: str, ours: list[int], reference: list[int]) -> None:
        detail = None
        if ours != reference:
            at = first_difference(ours, reference)
            detail = {
                "first_difference": at,
                "cookbook": tokenizer.decode(ours[max(0, at - 5) : at + 10]),
                "reference": tokenizer.decode(reference[max(0, at - 5) : at + 10]),
            }
        record(check, case, ours == reference, detail)

    # The official encoder's chat-mode fixture: system, user, assistant, user, assistant.
    if isinstance(fixture_input, dict):  # same unpacking as encoding.load_cases
        fixture_input = [fixture_input]
    elif "role" in fixture_input[0]:
        fixture_input = [{"messages": fixture_input}]
    (fixture_case,) = fixture_input
    fixture_messages = fixture_case["messages"]
    record(
        "reference rules reproduce the encoder's chat fixture (text)",
        "encoding/tests/test_output_2.txt",
        reference_chat_text(fixture_messages) == fixture_output,
    )
    compare(
        "cookbook tokens = encoder's chat fixture",
        "encoding/tests/test_output_2.txt",
        renderer.build_supervised_example(fixture_messages)[0].to_ints(),
        encode(fixture_output),
    )

    for case, messages in conversations(args.data):
        model_input, weights = renderer.build_supervised_example(
            messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )
        tokens = model_input.to_ints()
        compare("train tokens = Jinja template", case, tokens, encode(jinja(messages, False)))
        compare("train tokens = encoder rules", case, tokens, encode(reference_chat_text(messages)))

        trained = [t for t, w in zip(tokens, weights.tolist(), strict=True) if w > 0]
        answers = "".join(m["content"] + EOS for m in messages if m["role"] == "assistant")
        compare("trained tokens = answers + end token", case, trained, encode(answers))

        first_user = next(i for i, m in enumerate(messages) if m["role"] == "user")
        prompts = [messages[: first_user + 1]]
        if len(messages) > first_user + 2:  # a later turn, with an earlier answer in the prompt
            prompts.append(messages[:-1])
        for prompt in prompts:
            generation = renderer.build_generation_prompt(prompt).to_ints()
            compare(
                "sampling prompt = Jinja template", case, generation, encode(jinja(prompt, True))
            )
            compare(
                "sampling prompt = encoder rules",
                case,
                generation,
                encode(reference_chat_text(prompt)),
            )
            record(
                "sampling prompt ends with <｜Assistant｜></think>",
                case,
                tokenizer.decode(generation).endswith("<｜Assistant｜></think>"),
            )

        answer = messages[-1]["content"]
        parsed, _ = renderer.parse_response(encode(answer + EOS))
        record("parse(answer + end token) = answer", case, parsed["content"] == answer)

    example = read_jsonl(args.data / "sft.jsonl")[0]["messages"]
    report = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "template_source": f"{TEMPLATE_MODEL}@{TEMPLATE_REVISION}/chat_template.jinja",
        "renderer": args.renderer,
        "stop_sequences": renderer.get_stop_sequences(),
        "results": results,
        "failures": failures,
        "example_train_text": tokenizer.decode(
            renderer.build_supervised_example(example)[0].to_ints()
        )[:300],
        "example_sampling_prompt": tokenizer.decode(
            renderer.build_generation_prompt(example[:1]).to_ints()
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for check, counts in results.items():
        print(f"{counts['passed']:4d} passed {counts['failed']:3d} failed  {check}")
    print(f"example sampling prompt: {report['example_sampling_prompt']!r}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
