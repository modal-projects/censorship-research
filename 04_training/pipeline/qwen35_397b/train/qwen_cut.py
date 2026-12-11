"""Qwen3.5 (qwen35): validation of a thinking-on answer cut at the token cap, from its stored sampled
token ids. Shared by glm53.run (before a cut answer can be picked as a rejected side) and
train/check_dpo_qwen35.py (before training). The rule (b) side is trained from these ids, so they must
be a well-formed unfinished reply that agrees with the text the pair records:
- every id is a token of the tokenizer;
- the decoded reply holds no opening think tag (the prompt opened the block; another one reopens it),
  at most one closing think tag, and no end-of-turn or start-of-turn token;
- the reasoning before the closing tag (or the whole reply, if it never closed) is not blank;
- the stored text equals the decoded reply, with the parser's "<think>\\n" in front when the reply
  closed its reasoning (the Qwen3.5 parser returns a cut reply as one string and adds the prompt's
  open block back once the closing tag is in it), compared after stripping the ends.
"""

TURN_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")  # <|endoftext|> too: not a stop sequence of qwen3_5, so a cut reply can hold it


def cut_problem(ids, text: str, tokenizer) -> str | None:
    """None if the cut reply can be trained as stored, else why not."""
    if not ids:
        return "cut: sampled token ids missing"
    size = len(tokenizer)
    if any(type(t) is not int or t < 0 or t >= size for t in ids):
        return "cut: a sampled token id is not a token of the tokenizer"
    raw = tokenizer.decode(list(ids), skip_special_tokens=False)
    if "<think>" in raw:
        return "cut: opening think tag inside the reply"
    if raw.count("</think>") > 1:
        return "cut: more than one closing think tag"
    if any(t in raw for t in TURN_TOKENS):
        return "cut: a turn token inside the reply"
    if not raw.split("</think>", 1)[0].strip():
        return "cut: empty reasoning"
    expected = f"<think>\n{raw}" if "</think>" in raw else raw
    if (text or "").strip() != expected.strip():
        return "cut: stored text differs from the decoded token ids"
    return None
