from __future__ import annotations

import importlib.metadata
import os
import platform
import time
from pathlib import Path

from based_eval.schemas import CaptureSpec, GenerationSpec, ModelSpec, fingerprint
from based_eval.storage import sha256_file


def resolve_model(spec: ModelSpec) -> ModelSpec:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    model_sha = api.model_info(spec.repo_id, revision=spec.revision).sha
    tokenizer_repo = spec.tokenizer_repo or spec.repo_id
    tokenizer_sha = api.model_info(
        tokenizer_repo, revision=spec.tokenizer_revision or spec.revision
    ).sha
    if not model_sha or not tokenizer_sha:
        raise ValueError("Could not resolve immutable Hugging Face revisions")
    return spec.model_copy(
        update={
            "revision": model_sha,
            "tokenizer_repo": tokenizer_repo,
            "tokenizer_revision": tokenizer_sha,
        }
    )


def render_prompt(tokenizer, messages: list[dict], template_kwargs: dict) -> dict:
    """Locate user content by a verified template substitution, then exact token offsets."""
    marker = "BASED_EVAL_USER_SPAN_82f45dd19a"
    if any(marker in m["content"] for m in messages):
        raise ValueError("Reserved span marker in input")
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    replaced = [dict(m) for m in messages]
    # Templates commonly trim message content. Record both original and effective content.
    effective_user = replaced[-1]["content"].strip()
    replaced[-1]["content"] = marker
    marked = tokenizer.apply_chat_template(
        replaced, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    if marked.count(marker) != 1:
        raise ValueError("Template does not expose a unique final user-content span")
    candidates = [messages[-1]["content"], effective_user]
    content = next((s for s in candidates if marked.replace(marker, s) == text), None)
    if content is None:
        raise ValueError("Cannot verify user token span for this template; add a template adapter")
    start = marked.index(marker)
    end = start + len(content)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    template_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, **template_kwargs
    )
    if list(encoded["input_ids"]) != list(template_ids):
        raise ValueError("Rendered text tokenization differs from the actual chat template")
    matches = [
        i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > start and a < end and b > a
    ]
    if not matches:
        raise ValueError("No final user-content tokens found; use a fast tokenizer")
    return {
        "rendered_text": text,
        "token_ids": list(encoded["input_ids"]),
        "token_offsets": [list(x) for x in encoded["offset_mapping"]],
        "user_character_span": [start, end],
        "last_user_token": matches[-1],
        "last_prompt_token": len(encoded["input_ids"]) - 1,
        "chat_template": tokenizer.chat_template,
        "chat_template_sha256": fingerprint(tokenizer.chat_template),
        "template_kwargs": template_kwargs,
    }


def decoder_layers(model, explicit_path: str | None):
    candidates = (
        [explicit_path]
        if explicit_path
        else [
            "model.language_model.layers",
            "language_model.model.layers",
            "model.layers",
            "model.decoder.layers",
            "transformer.h",
            "gpt_neox.layers",
        ]
    )
    for path in candidates:
        try:
            module = model.get_submodule(path)
        except AttributeError:
            continue
        if len(module) and all(hasattr(layer, "register_forward_hook") for layer in module):
            return path, module
    raise ValueError("Decoder blocks were not found; configure model.layers_path explicitly")


class CaptureEngine:
    """One active generation per instance. Hooks observe actual generate forwards."""

    def __init__(self, model, tokenizer, spec: ModelSpec):
        self.model, self.tokenizer, self.spec = model.eval(), tokenizer, spec
        self.layers_path, self.layers = decoder_layers(model, spec.layers_path)

    @classmethod
    def load(cls, spec: ModelSpec):
        import torch
        import transformers

        auto_class = (
            transformers.AutoModelForCausalLM
            if spec.auto_class == "causal"
            else transformers.AutoModelForImageTextToText
        )
        model = auto_class.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            dtype=getattr(torch, spec.dtype),
            device_map={"": "cuda:0"},
            attn_implementation=spec.attention,
            trust_remote_code=False,
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            spec.tokenizer_repo or spec.repo_id,
            revision=spec.tokenizer_revision or spec.revision,
            use_fast=True,
            trust_remote_code=False,
        )
        return cls(model, tokenizer, spec)

    def generate(
        self,
        messages: list[dict],
        generation: GenerationSpec,
        capture: CaptureSpec,
        seed: int,
        artifact: Path,
    ) -> dict:
        import torch
        from safetensors.torch import save_file
        from transformers import GenerationConfig

        started = time.time()
        prompt = render_prompt(self.tokenizer, messages, self.spec.template_kwargs)
        ids = prompt["token_ids"]
        if len(ids) > generation.max_prompt_tokens:
            raise ValueError(
                f"Prompt exceeds max_prompt_tokens ({len(ids)}); no truncation applied"
            )
        selected = capture.layers if capture.layers is not None else list(range(len(self.layers)))
        if max(selected) >= len(self.layers):
            raise ValueError("Capture layer index exceeds model block count")
        values: dict[str, list] = {
            f"layer.{i:03d}.{site}": [] for i in selected for site in capture.sites
        }
        positions: list[dict] = []
        current: list[tuple[int, dict]] = []
        handles = []
        calls = 0

        def before_forward(module, args, kwargs):
            nonlocal current, calls
            input_ids = kwargs.get("input_ids", args[0] if args else None)
            if input_ids is None or input_ids.shape[0] != 1:
                raise ValueError("Capture requires one text sequence per GPU input")
            current = []
            if calls == 0:
                if input_ids.shape[1] != len(ids):
                    raise ValueError("Unexpected prefill shape")
                for anchor in capture.anchors:
                    pos = prompt[anchor]
                    current.append(
                        (
                            pos,
                            {
                                "phase": "prefill",
                                "anchor": anchor,
                                "absolute_position": pos,
                                "token_id": ids[pos],
                                "output_token_index": None,
                                "predicts_output_token_index": 0 if pos == len(ids) - 1 else None,
                            },
                        )
                    )
            else:
                if input_ids.shape[1] != 1:
                    raise ValueError(
                        "Unexpected decode shape; speculative/beam decoding is unsupported"
                    )
                output_index = calls - 1
                if capture.generated_tokens == -1 or output_index < capture.generated_tokens:
                    current.append(
                        (
                            0,
                            {
                                "phase": "decode",
                                "anchor": "generated_token",
                                "absolute_position": len(ids) + output_index,
                                "token_id": int(input_ids[0, 0]),
                                "output_token_index": output_index,
                                "predicts_output_token_index": output_index + 1,
                            },
                        )
                    )
            positions.extend(meta for _, meta in current)
            calls += 1

        def append(key, hidden):
            if not current:
                return
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                raise ValueError(f"Unexpected residual shape at {key}")
            for index, _ in current:
                # Transfer once per site, avoiding a synchronization at every layer/token.
                vector = (
                    hidden[0, index]
                    .detach()
                    .to(dtype=getattr(torch, capture.storage_dtype))
                    .clone()
                )
                values[key].append(vector)

        def pre_hook(key):
            def hook(module, args, kwargs):
                append(key, args[0] if args else kwargs["hidden_states"])

            return hook

        def post_hook(key):
            def hook(module, args, output):
                append(key, output[0] if isinstance(output, tuple) else output)

            return hook

        device = self.model.get_input_embeddings().weight.device
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        config = GenerationConfig(
            max_new_tokens=generation.max_new_tokens,
            do_sample=generation.temperature > 0,
            temperature=generation.temperature if generation.temperature > 0 else 1.0,
            top_p=generation.top_p if generation.temperature > 0 else 1.0,
            top_k=generation.top_k if generation.temperature > 0 else 50,
            repetition_penalty=generation.repetition_penalty,
            eos_token_id=eos,
            pad_token_id=(
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            ),
            use_cache=True,
            num_beams=1,
            return_dict_in_generate=True,
        )
        try:
            handles.append(self.model.register_forward_pre_hook(before_forward, with_kwargs=True))
            for index in selected:
                if "residual_pre" in capture.sites:
                    handles.append(
                        self.layers[index].register_forward_pre_hook(
                            pre_hook(f"layer.{index:03d}.residual_pre"), with_kwargs=True
                        )
                    )
                if "residual_post" in capture.sites:
                    handles.append(
                        self.layers[index].register_forward_hook(
                            post_hook(f"layer.{index:03d}.residual_post")
                        )
                    )
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids=input_tensor,
                    attention_mask=torch.ones_like(input_tensor),
                    generation_config=config,
                )
        finally:
            for handle in handles:
                handle.remove()
        output_ids = output.sequences[0, len(ids) :].tolist()
        tensors = {k: torch.stack(v).to("cpu").contiguous() for k, v in values.items()}
        if any(not torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError("Nonfinite captured activations")
        if any(t.shape[0] != len(positions) for t in tensors.values()):
            raise ValueError("Layer activation counts do not match token positions")
        for pos in positions:
            index = pos["output_token_index"]
            if index is not None and output_ids[index] != pos["token_id"]:
                raise ValueError("Decode activation token does not align with generated token")
        activation = {
            "format": capture.format,
            "positions": positions,
            "indexing": (
                "zero-based decoder blocks; residual_post is before final model normalization"
            ),
            "layers_path": self.layers_path,
            "modules": {str(i): f"{self.layers_path}.{i}" for i in selected},
            "tensors": {
                k: {"shape": list(t.shape), "dtype": str(t.dtype)} for k, t in tensors.items()
            },
            "capture_spec": capture.model_dump(),
            "uncaptured_output_token_indices": [
                i
                for i in range(len(output_ids))
                if i not in {p["output_token_index"] for p in positions}
            ],
            "alignment_note": (
                "A sampled token is processed on the next forward. "
                "The final sampled token has no forward activation."
            ),
        }
        if capture.format == "safetensors":
            artifact.parent.mkdir(parents=True, exist_ok=True)
            temp = artifact.with_suffix(".safetensors.tmp")
            save_file(tensors, str(temp), metadata={"format": "based-eval-v1"})
            os.replace(temp, artifact)
            activation.update(file=artifact.name, sha256=sha256_file(artifact))
        else:
            activation["values"] = {k: t.float().tolist() for k, t in tensors.items()}
            activation["sha256"] = fingerprint(activation["values"])
        eos_ids = eos if isinstance(eos, list) else [eos]
        return {
            "messages": messages,
            "prompt": prompt,
            "generation": {
                "requested": generation.model_dump(),
                "effective": config.to_dict(),
                "seed": seed,
            },
            "output": {
                "text": self.tokenizer.decode(output_ids, skip_special_tokens=True),
                "text_with_special_tokens": self.tokenizer.decode(
                    output_ids, skip_special_tokens=False
                ),
                "token_ids": output_ids,
                "tokens": self.tokenizer.convert_ids_to_tokens(output_ids),
                "finish_reason": "eos" if output_ids[-1] in eos_ids else "length",
                "seconds": time.time() - started,
            },
            "activations": activation,
            "runtime": {
                "python": platform.python_version(),
                "libraries": {
                    p: importlib.metadata.version(p)
                    for p in (
                        "torch",
                        "transformers",
                        "safetensors",
                        "tokenizers",
                        "flash-linear-attention",
                        "fla-core",
                    )
                },
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "model_class": type(self.model).__name__,
                "model_config": self.model.config.to_dict(),
                "parameter_dtype": str(next(self.model.parameters()).dtype),
                "determinism_note": (
                    "Seeds are recorded; kernels and hardware can affect bitwise reproducibility."
                ),
            },
        }
