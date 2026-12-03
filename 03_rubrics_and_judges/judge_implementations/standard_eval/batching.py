"""Coalesce metadata writes while every caller waits for its durable acknowledgement."""

from __future__ import annotations

import asyncio
import copy


class PersistenceError(RuntimeError):
    pass


class DurableBatchWriter:
    def __init__(self, update, *, delay=0.02):
        self.update = update
        self.delay = delay
        self.pending = {}
        self.lock = asyncio.Lock()

    async def write(self, key, value):
        future = asyncio.get_running_loop().create_future()
        previous = self.pending.get(key)
        waiters = previous[1] if previous else []
        waiters.append(future)
        self.pending[key] = copy.deepcopy(value), waiters
        try:
            # A caller flushes a batch itself; there is no orphan background
            # task whose RPC context could outlive the initiating input.
            async with self.lock:
                if not future.done():
                    await asyncio.sleep(self.delay)
                    batch, self.pending = self.pending, {}
                    try:
                        await self.update({k: entry[0] for k, entry in batch.items()})
                    except BaseException as error:
                        for _, waiting in batch.values():
                            for item in waiting:
                                if not item.done():
                                    if item is future and isinstance(error, asyncio.CancelledError):
                                        item.cancel()
                                    else:
                                        item.set_exception(PersistenceError(type(error).__name__))
                        if isinstance(error, asyncio.CancelledError):
                            raise
                    else:
                        for _, waiting in batch.values():
                            for item in waiting:
                                if not item.done():
                                    item.set_result(None)
            await future
        except asyncio.CancelledError:
            future.cancel()
            raise
