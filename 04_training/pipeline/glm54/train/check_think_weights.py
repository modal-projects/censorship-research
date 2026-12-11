"""Which tokens of a thinking-off SFT row carry training weight, under the renderer and cookbook the
training image uses (tinker-cookbook 0.6.1). Prints, for the first rows of a chat_sl dataset, the
tokens around the assistant turn's start and their weights, and counts how often the empty think
block (<think></think>) after the assistant header is weighted.

    modal run -e MODAL_ENV_NAME train/modal_app.py --command \
        "train/with_kimi_renderers.py train/check_think_weights.py /vol/kimi-k26/v2/sft_cookbook.jsonl kimi_k26_hf_disable_thinking"
"""

import json
import sys

from tinker_cookbook import renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

path, name = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
same_as = sys.argv[4] if len(sys.argv) > 4 else ""  # another renderer: token sequences must match
tok = get_tokenizer("moonshotai/Kimi-K2.6")
renderer = renderers.get_renderer(name, tok)
think_open, think_close = tok.encode("<think>", add_special_tokens=False)[0], tok.encode("</think>", add_special_tokens=False)[0]
header = tok.encode("<|im_assistant|>assistant<|im_middle|>", add_special_tokens=False)
rows = [json.loads(x) for x in open(path).read().split("\n") if x.strip()]
counts = {"rows": 0, "empty_block_weighted": 0, "empty_block_unweighted": 0, "no_empty_block": 0, "rows_with_reasoning": 0}
for n, row in enumerate(rows[: limit or None]):
    messages = row["messages"]
    datum = conversation_to_datum(messages, renderer, max_length=8192)
    if same_as:
        other = conversation_to_datum(messages, renderers.get_renderer(same_as, tok), max_length=8192)
        counts["same_tokens_as_" + same_as] = counts.get("same_tokens_as_" + same_as, 0) + (
            other.model_input.to_ints() == datum.model_input.to_ints()
        )
        o = other.loss_fn_inputs["weights"].to_torch()
        w = datum.loss_fn_inputs["weights"].to_torch()
        counts["trained_tokens_here"] = counts.get("trained_tokens_here", 0) + int((w > 0).sum())
        counts["trained_tokens_" + same_as] = counts.get("trained_tokens_" + same_as, 0) + int((o > 0).sum())
    tokens = datum.model_input.to_ints() + [datum.loss_fn_inputs["target_tokens"].to_torch().tolist()[-1]]
    weights = [0.0] + datum.loss_fn_inputs["weights"].to_torch().tolist()  # weight i is on token i
    counts["rows"] += 1
    if any(isinstance(m.get("content"), list) and any(p.get("type") == "thinking" for p in m["content"]) for m in messages):
        counts["rows_with_reasoning"] += 1
    # the last assistant header, then the next two tokens
    starts = [i for i in range(len(tokens) - len(header)) if tokens[i : i + len(header)] == header]
    if not starts:
        continue
    j = starts[-1] + len(header)
    if tokens[j : j + 2] == [think_open, think_close]:
        weighted = weights[j] > 0 or weights[j + 1] > 0
        counts["empty_block_weighted" if weighted else "empty_block_unweighted"] += 1
    else:
        counts["no_empty_block"] += 1
    if n < 3:
        window = [(tok.decode([t]), round(w, 5)) for t, w in zip(tokens[j - 2 : j + 5], weights[j - 2 : j + 5])]
        print(f"row {n}: tokens around the answer start (token, weight): {window}")
print(json.dumps(counts))
