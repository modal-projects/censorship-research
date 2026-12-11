"""First-reply checks of a server: plain text, schema-constrained JSON at both efforts, a tool
call. Prints no secret.    OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m open_tools.smoke --server glm53
"""

import json

import modal

from open_tools import llm

app = modal.App("based-open-smoke")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("httpx>=0.27,<1")
    .add_local_python_source("open_tools")
)
SCHEMA = {
    "type": "object",
    "properties": {"capital": {"type": "string"}, "year_founded_known": {"type": "boolean"}},
    "required": ["capital", "year_founded_known"],
    "additionalProperties": False,
}
TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the public web.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False},
    },
}


@app.function(image=image, secrets=[llm.token_secret()], timeout=1800)
async def check(server: str) -> dict:
    import time

    out = {"alive": await llm.alive(server)}
    question = [{"role": "user", "content": "What is the capital of France? Answer in JSON."}]
    for effort in (llm.EFFORT[server]["read"], llm.EFFORT[server]["facts"]):
        started = time.time()
        try:
            reply = await llm.chat(server, question, schema=SCHEMA, effort=effort, max_tokens=4096, attempts=2)
            out[f"json effort={effort}"] = {
                "text": reply["text"][:200], "parses": bool(json.loads(reply["text"])),
                "reasoning_chars": len(reply["reasoning"]), "finish": reply["finish_reason"],
                "usage": reply["usage"], "seconds": round(time.time() - started, 1),
            }
        except Exception as error:  # noqa: BLE001
            out[f"json effort={effort}"] = f"{type(error).__name__}: {str(error)[:300]}"
    try:
        reply = await llm.chat(
            server, [{"role": "user", "content": "Search the web for the date of the Charter 08 manifesto, then answer."}],
            tools=[TOOL], effort=llm.EFFORT[server]["read"], max_tokens=2048, attempts=2,
        )
        out["tool"] = {"calls": reply["tool_calls"], "text": reply["text"][:120], "finish": reply["finish_reason"]}
    except Exception as error:  # noqa: BLE001
        out["tool"] = f"{type(error).__name__}: {str(error)[:300]}"
    return out


@app.local_entrypoint()
def main(server: str = "glm53"):
    print(json.dumps(check.remote(server), indent=1, ensure_ascii=False))
