"""Controller for the pinned actor image's protected process stream."""

import json


async def control_events(process):
    """Decode possibly split stdout chunks without changing native JSON bytes."""
    pending = ""
    async for chunk in process.stdout:
        pending += chunk
        if len(pending) > 16_000_000:
            raise ValueError("Control record exceeds the native text protocol limit")
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            if line:
                yield json.loads(line)
    if pending.strip():
        raise ValueError("Interrupted control record; inspect retained request ownership")


async def send_control(process, number, answer):
    raw = (json.dumps({"sequence": number, "answer": answer}, ensure_ascii=False) + "\n").encode()
    for offset in range(0, len(raw), 256 * 1024):
        process.stdin.write(raw[offset : offset + 256 * 1024])
        await process.stdin.drain.aio()
