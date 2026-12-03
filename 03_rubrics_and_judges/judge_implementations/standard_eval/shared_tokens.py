"""Subdivide durable shared reservations without storing prompts or judgments.

Each process abandons its pools on restart. A fresh process always obtains a
new reservation from the authoritative service, so crashes or overlapping
deployment versions can waste capacity but cannot allocate the same tokens.
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid


class SharedTokenPool:
    def __init__(self, reserve, *, clock=time.time, batch_tokens=1_000_000):
        self.reserve = reserve
        self.clock = clock
        self.batch_tokens = batch_tokens
        self.pool = None
        self.lock = asyncio.Lock()

    async def allocate(self, tokens, stale_generation=None):
        if type(tokens) is not int or not 0 < tokens <= 7_500_000:
            raise ValueError("Invalid shared input-token reservation")
        async with self.lock:
            fresh = False
            pool = self.pool
            if pool and pool["reservation"]["generation"] == stale_generation:
                pool = self.pool = None

            def offset(value):
                reservation = value["reservation"]
                elapsed = max(0, self.clock() - reservation["not_before"])
                # Never assign a slot in an elapsed portion of the reservation.
                return max(
                    value["used"], math.ceil(elapsed * reservation["tokens_per_minute"] / 60)
                )

            if pool is None or offset(pool) + tokens > pool["size"]:
                size = max(tokens, self.batch_tokens)
                reservation = await self.reserve(size)
                if not reservation.get("accepted"):
                    return reservation
                if (
                    not math.isfinite(reservation["not_before"])
                    or not math.isfinite(reservation["tokens_per_minute"])
                    or reservation["tokens_per_minute"] <= 0
                    or type(reservation["generation"]) is not int
                ):
                    raise ValueError("Invalid authoritative shared reservation")
                pool = {"id": uuid.uuid4().hex, "reservation": reservation, "size": size, "used": 0}
                self.pool = pool
                fresh = True
            # The first request owns the beginning of its new reservation,
            # as with a direct shared-service reservation. Later allocations
            # skip elapsed unused capacity; a completely expired pool is lost.
            if fresh and offset(pool) >= pool["size"]:
                self.pool = None
                return {"accepted": False, "reason": "reservation_window_elapsed", "retry_after": 1}
            start = 0 if fresh else offset(pool)
            if start + tokens > pool["size"]:
                # Upstream delay exhausted the entire new window. Abandon it;
                # no caller may use expired capacity. The caller can try later.
                self.pool = None
                return {"accepted": False, "reason": "reservation_window_elapsed", "retry_after": 1}
            pool["used"] = start + tokens
            reservation = pool["reservation"]
            return {
                "accepted": True,
                "method": "pooled_shared_reservation",
                "pool_id": pool["id"],
                "generation": reservation["generation"],
                "not_before": reservation["not_before"]
                + start * 60 / reservation["tokens_per_minute"],
                "server_time": reservation["server_time"],
                "tokens_per_minute": reservation["tokens_per_minute"],
                "allocated_tokens": tokens,
                "pool_offset_tokens": start,
                "pool_reserved_tokens": pool["size"],
                "expires_at": reservation["not_before"]
                + pool["size"] * 60 / reservation["tokens_per_minute"],
                "authoritative_reservation": reservation,
            }
