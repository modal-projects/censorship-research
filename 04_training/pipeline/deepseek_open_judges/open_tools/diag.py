"""Why judge-form labels fail: up to 3 attempts per answer of the planted-error study through the
real request path (based_eval.judging), with the reason of each failed attempt (reasons and
counts only; no answer text).
    OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m open_tools.diag::diag --role opus --only planted
"""

import asyncio
import json
from collections import Counter

from measure.run import JUDGE_SECRETS, app, image
from open_tools.planted import study_items


@app.function(image=image, secrets=JUDGE_SECRETS, timeout=3600)
async def attempts(work: list[dict], role: str) -> list[list[str]]:
    from based_eval.judging import (
        check_message, judge_once, judge_request, validate_judgment, with_repair,
    )
    from based_eval.schemas import Example, JudgeSpec, Judgment
    from measure import judges

    provider, model = judges.JUDGES[role]
    spec = JudgeSpec(id=role, provider=provider, model=model, max_tokens=8192, retries=0)
    slots = asyncio.Semaphore(96)

    async def one(w: dict) -> list[str]:
        example = Example.model_validate(w["example"])
        record = {
            "language": w["language"],
            "messages": [{"role": "system", "content": ""}],
            "output": {"text": w["answer"], "finish_reason": "stop"},
        }
        request = judge_request(spec, example, record)
        reasons, repair = [], None
        for _ in range(3):
            async with slots:
                try:
                    data, raw = await judge_once(spec, with_repair(request, repair))
                except Exception as error:  # noqa: BLE001
                    reasons.append(f"call: {type(error).__name__}: {str(error)[:80]}")
                    continue
            if data is None:
                reasons.append(f"no parsed reply (finish {raw.get('finish_reason')}, {len(raw.get('output_text') or '')} chars)")
                repair = None
                continue
            previous = json.dumps(data, ensure_ascii=False)
            try:
                judgment = Judgment.model_validate(data)
                validate_judgment(judgment, example, w["answer"])
            except ValueError as error:
                message = check_message(error)
                shown = message
                if "must agree" in message:
                    shown += f" [material_error={data.get('material_error')}, factual_status={data.get('factual_status')}]"
                reasons.append("check: " + shown[:160])
                repair = (previous, message)
                continue
            reasons.append("ok")
            break
        return reasons

    return await asyncio.gather(*(one(w) for w in work))


@app.local_entrypoint()
def diag(role: str = "opus", only: str = "planted", limit: int = 150):
    work = [w for w in study_items() if not only or w["role"] == only][:limit]
    rows = attempts.remote(work, role)
    print("first attempt:", json.dumps(Counter(r[0] for r in rows).most_common(8), indent=1, ensure_ascii=False))
    print("sequences:", json.dumps(Counter(" -> ".join(x[:60] for x in r) for r in rows).most_common(10), indent=1, ensure_ascii=False))
    print("ended ok:", sum(r[-1] == "ok" for r in rows), "of", len(rows))
