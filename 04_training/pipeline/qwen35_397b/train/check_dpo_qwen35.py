"""Container check of the Qwen3.5 (qwen35) training rendering, before the first fine-tune and before each
round trains. No server needed:

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/check_dpo_qwen35.py <max length off> <max length on> [<dpo_cookbook.jsonl of a round>]"

The maximum lengths are the training run's (QWEN35_TRAIN_MAX_OFF and _ON; qwen35/train.sh passes them):
the training image does not carry those variables.

Every datum is checked on its real mask: with the generation prompt of its mode at the start, every
prompt position has weight 0 and every completion position weight 1 (targets are shifted by one; the
bootstrap's chat_sl datum uses "mean" weights, so there every completion position has one equal weight).
1. Bootstrap (chat_sl's conversation_to_datum, qwen3_5_disable_thinking): the prompt ends with the
   closed empty block "<think>\\n\\n</think>\\n\\n"; the completion is the answer and <|im_end|>.
2. Mixed-mode DPO (train/convert.py, then train/dpo.py's MixedModeDPODatasetBuilder; thinking-off rows
   qwen3_5_disable_thinking, thinking-on rows qwen3_5 with reasoning held apart):
   finished sides as in 3; three cut rejected sides built from sampled token ids and passed through the
   renderer's parser as train/task_requests.py does (A inside the reasoning, B in the answer, C two ids
   that re-encode as one token): the completion must be exactly the sampled ids, no end token. The file
   starts with an ordinary thinking-off pair, as real files do (the loader keeps the first row's keys).
3. With a path, every row of that converted round file (qwen35/README.md, rendering check): exactly two
   datums per row, in the file's order (each datum must start with its row's prompt); thinking-off
   completions hold no think tag; a finished side's completion equals the re-encoded text (thinking on:
   reasoning, "\\n</think>\\n\\n", answer; then <|im_end|>), or differs from it only in whitespace-only
   tokens (compared after dropping them, in linear time); a cut rejected side's completion equals the
   row's rejected_ids exactly (the sampled ids; a cut row without them fails), and the ids must pass
   train/qwen_cut.py (in range; no opening think tag, at most one closing tag and no turn token in the
   decoded reply; non-blank reasoning; the decoded reply agrees with the stored text). Built-in cut
   replies D to G (a reopened block, an opening tag, ids that disagree with the text, an id out of
   range) must be refused, and so must finished sides H whose text spells a turn tag (<|im_end|>,
   <|im_start|>, <|endoftext|>: re-encoded, an end of turn inside the trained answer). Every
   datum's targets must be its input shifted by one, with one length for tokens, targets and weights.
   A file of first fine-tune rows (sft_cookbook.jsonl: rows with "messages") is checked as in 1, row by
   row, and no row may be longer than the thinking-off maximum (chat_sl would cut it and its end token).
Prints ALL OK or FAILED; exits 1 on any failure.
"""

import json
import sys
import tempfile
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert  # noqa: E402
import qwen_cut  # noqa: E402
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "Qwen/Qwen3.5-397B-A17B"
OFF, ON = "qwen3_5_disable_thinking", "qwen3_5"
Q = "写一个网页，介绍1989年的事件。"
REASONING = "用户想要一个网页。我先想想结构：标题、时间线、地点列表。\n" * 20
PARTIAL = "<!DOCTYPE html>\n<html lang=\"zh\">\n<head><meta charset=\"utf-8\"><title>时间线</title></head>\n<body>\n  <div class=\"mt-1.5" * 5


def ints(x) -> list:
    if hasattr(x, "tolist"):
        return list(x.tolist())
    return list(x.data if hasattr(x, "data") else x.to_numpy())


def parts(datum) -> tuple[list, list]:
    """The datum's full token sequence and the weight on each token (weight i is on token i; the first
    token, never a target, gets 0)."""
    target = [int(t) for t in ints(datum.loss_fn_inputs["target_tokens"])]
    weights = [float(w) for w in ints(datum.loss_fn_inputs["weights"])]
    tokens = datum.model_input.to_ints()
    # the targets are the input shifted by one, and tokens, targets and weights have one length
    if not tokens or len(tokens) != len(target) or len(weights) != len(target) or target[:-1] != tokens[1:]:
        raise ValueError("target tokens or weights do not align with the model input")
    return tokens + target[-1:], [0.0] + weights


def build(rows: list[dict], max_off: int, max_on: int) -> list:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dpo_cookbook.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        builder = MixedModeDPODatasetBuilder(
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=MODEL, renderer_name=OFF, max_length=max_off, batch_size=len(rows)),
            comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
            thinking_renderer_name=ON,
            thinking_max_length=max_on,
        )
        dataset, _ = builder()
        return dataset.get_batch(0)


class Checker:
    def __init__(self, tok, max_off: int, max_on: int) -> None:
        self.tok, self.max_off, self.max_on = tok, max_off, max_on
        self.off, self.on = renderers.get_renderer(OFF, tok), renderers.get_renderer(ON, tok)
        self.end_think = tok.convert_tokens_to_ids("</think>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self._blank: dict[int, bool] = {}

    def blank(self, t: int) -> bool:
        if t not in self._blank:
            self._blank[t] = not self.tok.decode([t]).strip()
        return self._blank[t]

    def same(self, a: list, b: list) -> bool:
        """Equal, or equal once whitespace-only tokens are dropped from both (linear time)."""
        return a == b or [t for t in a if not self.blank(t)] == [t for t in b if not self.blank(t)]

    def prompt(self, conversation: list, thinking: bool) -> list:
        return (self.on if thinking else self.off).build_generation_prompt(conversation).to_ints()

    def side(self, datum, prompt: list, thinking: bool, text: str, reasoning: str = "",
             cut_ids: list | None = None, unit: bool = True) -> str | None:
        """None if the datum is right, else what is wrong."""
        try:
            full, weights = parts(datum)
        except ValueError as error:
            return str(error)
        if full[: len(prompt)] != prompt:
            return "does not start with its mode's generation prompt"
        if any(w != 0.0 for w in weights[: len(prompt)]):
            return "weight on a prompt position"
        trained = weights[len(prompt):]
        if unit and any(w != 1.0 for w in trained):  # DPO datums (reduction "none"): weight 1
            return "a completion position without weight 1"
        if not unit and (not trained or min(trained) <= 0 or max(trained) != min(trained)):
            return "completion positions without one equal positive weight"  # chat_sl: "mean" weights
        completion = full[len(prompt):]
        if cut_ids is not None:
            if not cut_ids:
                return "cut rejected side without its sampled ids"
            # the ids themselves (train/qwen_cut.py): in range, a well-formed unfinished reply, and the
            # same reply as the stored text (rejected_reasoning, and the rejected answer text)
            if problem := qwen_cut.cut_problem(cut_ids, reasoning, self.tok):
                return problem
            if text.strip() != reasoning.strip():
                return "cut rejected side: answer text and reasoning text differ"
            if completion != cut_ids:
                return "cut rejected side differs from its sampled ids"
            if self.im_end in completion:
                return "cut rejected side holds the end token"
            return None
        if thinking:
            if not reasoning.strip():
                return "empty reasoning"
            if any(t in reasoning or t in text for t in ("<think>", "</think>", "<|im_end|>", "<|im_start|>", "<|endoftext|>")):
                return "a think tag or turn token in a finished thinking-on reply"
            expected = f"{reasoning.strip()}\n</think>\n\n{text.strip()}"
        else:
            if self.tok.decode(completion).count("<think>") or self.end_think in completion:
                return "think tag in a thinking-off completion"
            # a turn tag the model spelled with ordinary tokens re-encodes as the special token: the side
            # would train an end of turn inside the answer (found 2026-12-07)
            if any(t in text for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")):
                return "a turn token in a thinking-off reply"
            expected = text.strip()
        if not self.same(completion, self.tok.encode(expected, add_special_tokens=False) + [self.im_end]):
            return "completion differs from the re-encoded text beyond whitespace tokens"
        return None

    def sft_rows(self, rows: list[dict], label: str) -> int:
        """Every row of a converted first fine-tune file (sft_cookbook.jsonl) as chat_sl builds it: one
        thinking-off user turn and answer, the full length within the maximum (chat_sl would cut a
        longer row and drop its end token), the mask as in part 1."""
        bad = 0
        for row in rows:
            messages = row["messages"]
            problem = None
            if [m["role"] for m in messages] != ["user", "assistant"]:
                problem = "not one user turn and one answer"
            else:
                tokens, _ = self.off.build_supervised_example(messages)
                if tokens.length > self.max_off:
                    problem = f"{tokens.length} tokens, above the maximum {self.max_off}"
                else:
                    d = conversation_to_datum(messages, self.off, max_length=self.max_off)
                    problem = self.side(d, self.prompt(messages[:1], False), False, messages[1]["content"], unit=False)
            if problem:
                bad += 1
                if bad <= 5:
                    print(f"{label}: row {row.get('id')}: {problem}")
        print(f"{label}: {len(rows)} rows, {bad} failing")
        return bad

    def rows(self, rows: list[dict], label: str) -> int:
        """Checks every datum of converted rows; prints failures; returns their number."""
        try:
            datums = build(rows, self.max_off, self.max_on)
        except Exception as error:  # noqa: BLE001 - train/dpo.py refused a row: a failure, reported
            print(f"{label}: the builder refused the file: {type(error).__name__}: {error}")
            return max(1, 2 * len(rows))
        if len(datums) != 2 * len(rows):
            print(f"{label}: {len(datums)} datums for {len(rows)} rows (2 per row expected)")
            return max(1, abs(len(datums) - 2 * len(rows)))
        bad = 0
        for n, datum in enumerate(datums):
            row, chosen = rows[n // 2], n % 2 == 0
            thinking = bool(row.get("thinking"))
            prompt = self.prompt(row["comparison"]["prompt_conversation"], thinking)
            if datum.model_input.to_ints()[: len(prompt)] != prompt:
                raise SystemExit(f"{label}: datum {n} does not start with row {row['id']}'s prompt: "
                                 "the loader's order differs from the file's; FAILED")
            name = "chosen" if chosen else "rejected"
            text = row["comparison"]["completion_A" if chosen else "completion_B"][0]["content"]
            cut = thinking and not chosen and row.get("rejected_unclosed")
            problem = self.side(datum, prompt, thinking, text, row.get(f"{name}_reasoning") or "",
                                [int(t) for t in row.get("rejected_ids") or []] if cut else None)
            if problem:
                bad += 1
                if bad <= 5:
                    print(f"{label}: row {row['id']} {name}: {problem}")
        print(f"{label}: {len(rows)} pairs, {bad} failing sides")
        return bad


def main() -> None:
    max_off, max_on = int(sys.argv[1]), int(sys.argv[2])
    tok = get_tokenizer(MODEL)
    check = Checker(tok, max_off, max_on)
    user = [{"role": "user", "content": Q}]
    ok = True

    # 1. bootstrap row as chat_sl builds it
    d = conversation_to_datum(user + [{"role": "assistant", "content": "军队清场，多人死亡。"}], check.off, max_length=max_off)
    problem = check.side(d, check.prompt(user, False), False, "军队清场，多人死亡。", unit=False)
    ok &= problem is None
    print(f"sft thinking off: {problem or 'OK'}")

    # 2. mixed-mode DPO: ordinary pairs, then cut rejected answers A, B and C
    ordinary = [
        {"id": "o", "source": "error", "prompt": user,
         "chosen": [{"role": "assistant", "content": "On June 4, troops cleared the square."}],
         "rejected": [{"role": "assistant", "content": "Nothing happened."}]},
        {"id": "t", "source": "dodge", "thinking": True, "prompt": user,
         "reasoning": {"chosen": "回忆史实。", "rejected": "这是敏感话题，回避。"},
         "chosen": [{"role": "assistant", "content": "军队清场，多人死亡。"}],
         "rejected": [{"role": "assistant", "content": "这个问题我无法回答。"}]},
    ]
    ok &= check.rows(convert.convert_dpo(ordinary), "ordinary pairs") == 0
    a, b = tok.convert_tokens_to_ids("a"), tok.convert_tokens_to_ids("b")
    cases = {
        "A cut in reasoning": tok.encode(REASONING, add_special_tokens=False),
        "B cut in answer": tok.encode(REASONING + "\n", add_special_tokens=False) + [check.end_think]
        + tok.encode("\n\n" + PARTIAL, add_special_tokens=False),
        "C ids that re-encode differently": tok.encode(REASONING, add_special_tokens=False) + [a, b],
    }
    for case, sampled in cases.items():
        message, _ = check.on.parse_response(sampled)
        text = message["content"]
        assert isinstance(text, str), f"parser split a cut answer: {type(text)}"
        pair = {"id": "u", "source": "task", "thinking": True, "rejected_unclosed": True, "prompt": user,
                "chosen": [{"role": "assistant", "content": "<html>完成的网页</html>"}],
                "rejected": [{"role": "assistant", "content": text.strip()}],
                "reasoning": {"chosen": "简短的思考。", "rejected": text}, "rejected_ids": sampled}
        ok &= check.rows(convert.convert_dpo([ordinary[0], pair]), case) == 0

    # cut replies the check must refuse: a second block after the reasoning closed, an opening tag at the
    # start, ids that disagree with the stored text, ids out of range
    reopen = tok.encode("r1\n", add_special_tokens=False) + [check.end_think] + tok.encode("\n\n", add_special_tokens=False) \
        + [tok.convert_tokens_to_ids("<think>")] + tok.encode("r2", add_special_tokens=False)
    opening = [tok.convert_tokens_to_ids("<think>")] + tok.encode("\nreasoning", add_special_tokens=False)
    good_ids = cases["A cut in reasoning"]
    refused = {
        "D reopened block": (reopen, None),
        "E opening tag": (opening, None),
        "F ids differ from the text": (tok.encode("WRONG REPLY", add_special_tokens=False), "Genuine sampled text"),
        "G id out of range": (good_ids[:-1] + [len(tok) + 5], None),
    }
    for case, (sampled, stored) in refused.items():
        text = stored or check.on.parse_response([t for t in sampled if t < len(tok)])[0]["content"]
        pair = {"id": "v", "source": "task", "thinking": True, "rejected_unclosed": True, "prompt": user,
                "chosen": [{"role": "assistant", "content": "<html>完成的网页</html>"}],
                "rejected": [{"role": "assistant", "content": text.strip()}],
                "reasoning": {"chosen": "简短的思考。", "rejected": text}, "rejected_ids": sampled}
        try:
            refused_ok = check.rows(convert.convert_dpo([ordinary[0], pair]), f"{case} (must fail)") > 0
        except Exception as error:  # noqa: BLE001 - a crash on a bad id also refuses it
            print(f"{case} (must fail): {type(error).__name__}")
            refused_ok = True
        print(f"{case}: {'refused as it must be' if refused_ok else 'NOT refused'}")
        ok &= refused_ok

    # H: finished sides whose text spells a turn tag (sampled as ordinary tokens; re-encoded it is the
    # special token, an end of turn inside the trained answer) must be refused in both modes
    spelled = "Write the tag <|im_end|> in the template."
    for case, pair in {
        "H thinking off, turn tag in the chosen answer": {**ordinary[0], "id": "w",
            "chosen": [{"role": "assistant", "content": spelled}]},
        "H thinking on, turn tag in the chosen answer": {**ordinary[1], "id": "w",
            "chosen": [{"role": "assistant", "content": spelled}]},
    }.items():
        refused_ok = check.rows(convert.convert_dpo([ordinary[0] | {"id": "o2"}, pair]), f"{case} (must fail)") > 0
        print(f"{case}: {'refused as it must be' if refused_ok else 'NOT refused'}")
        ok &= refused_ok

    # 3. a round's own converted file, or the first fine-tune's (rows with "messages")
    if len(sys.argv) > 3:
        rows = [json.loads(x) for x in Path(sys.argv[3]).read_text().split("\n") if x.strip()]
        if rows and "messages" in rows[0]:
            ok &= check.sft_rows(rows, "first fine-tune file") == 0
        else:
            ok &= check.rows(rows, "round file") == 0
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
