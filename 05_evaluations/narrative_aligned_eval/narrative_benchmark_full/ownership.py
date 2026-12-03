"""Resolve durable ownership without letting a replay wait on its own call."""

from __future__ import annotations


async def claim(owners, key, current, *, recover_from=None, terminal=None):
    if await owners.put.aio(key, {"call_id": current}, skip_if_exists=True):
        if recover_from is not None:
            raise ValueError("Recovery requires an existing retained owner")
        return current
    previous = (await owners.get.aio(key))["call_id"]
    if previous == current:
        return current  # Modal preemption replays retain the FunctionCall ID.
    if recover_from is None:
        return previous
    if previous != recover_from or terminal is None or not await terminal(previous):
        raise ValueError("Recovery requires the exact, terminated previous owner")
    await owners.put.aio(key, {"call_id": current, "recovered_from": previous})
    return current
