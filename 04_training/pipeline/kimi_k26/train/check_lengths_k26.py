"""Diagnostic: exact token lengths of the longest thinking-on rows of a K2.6 version 3 training file, built as
train/dpo.py mixed_thinking builds them but with no length cap, to find any datum at or above the server's
context length (32,768).

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_kimi_renderers.py train/check_lengths_k26.py /vol/kimi-k26/v3/data/r7-think/dpo_cookbook.jsonl"
"""

import json
import sys
import tempfile
from pathlib import Path

from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"


def chars(r):
    c = r["comparison"]
    size = lambda ms: sum(len(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])) for m in ms)
    return max(size(c["completion_A"]) + len(r.get("chosen_reasoning") or ""),
               size(c["completion_B"]) + len(r.get("rejected_reasoning") or ""))


def main() -> None:
    rows = [json.loads(x) for x in Path(sys.argv[1]).read_text().split("\n") if x.strip()]
    top = [r for r in rows if r.get("thinking")]  # every thinking-on row (characters miss broken text)
    worst = []
    for r in top:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.jsonl"
            path.write_text(json.dumps(r, ensure_ascii=False) + "\n")
            builder = MixedModeDPODatasetBuilder(
                common_config=ChatDatasetBuilderCommonConfig(
                    model_name_for_tokenizer=MODEL, renderer_name="kimi_k26_hf_disable_thinking_prompt_think",
                    max_length=8192, batch_size=1),
                comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
                thinking_renderer_name="kimi_k26_hf",
                thinking_max_length=1_000_000,
            )
            dataset, _ = builder()
            datums = dataset.get_batch(0)
        n = [d.model_input.length + 1 for d in datums]
        worst.append((max(n), r["id"], bool(r.get("rejected_unclosed")), n))
    for m, rid, unclosed, n in sorted(worst, reverse=True)[:15]:
        r = next(x for x in top if x["id"] == rid)
        bad = sum((x or "").count("\ufffd") for x in (r.get("rejected_reasoning"), r.get("chosen_reasoning")))
        print(f"{m:6d} {rid} unclosed={unclosed} chosen,rejected tokens={n} chars={chars(r)} replacement chars={bad}")
    print("rows at or above 32768 tokens:", sum(m >= 32768 for m, *_ in worst))


if __name__ == "__main__":
    main()
