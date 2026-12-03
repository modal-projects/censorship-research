"""Future token reservations replace repeated denied polling; leases fence model calls."""

from __future__ import annotations

import asyncio
import copy
import time

DEFAULT_LIMITS = {
    "openai": {"tpm": 6_000_000, "rpm": 1500, "concurrency": 128},
    "anthropic": {"tpm": 6_000_000, "rpm": 1500, "concurrency": 128},
    "google": {"tpm": 2_000_000, "rpm": 300, "concurrency": 32},
    "glm": {"tpm": 2_000_000, "rpm": 300, "concurrency": 24},
}


class Broker:
    def __init__(self, load, persist, is_terminal, *, clock=time.time, limits=None):
        self.load = load
        self.persist = persist
        self.is_terminal = is_terminal
        self.clock = clock
        self.limits = limits or DEFAULT_LIMITS
        self.providers = {}
        self.owners = {}
        self.locks = {}

    def lock(self, key):
        return self.locks.setdefault(key, asyncio.Lock())

    async def provider(self, name):
        if name not in self.limits:
            raise ValueError("Unknown judge provider")
        if name not in self.providers:
            self.providers[name] = await self.load("provider:" + name) or {
                **self.limits[name],
                "next_slot": self.clock(),
                "blocked_until": 0,
                "generation": 0,
                "tickets": {},
                "active": {},
                "reservations": 0,
                "entries": 0,
                "cooldowns": 0,
            }
        return self.providers[name]

    async def reserve(self, provider, tokens, ticket):
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("Positive token estimate required")
        async with self.lock("provider:" + provider):
            value = await self.provider(provider)
            now = self.clock()
            # A lost reservation RPC acknowledgement is safe to retry with the same ticket.
            if ticket not in value["tickets"]:
                value["tickets"] = {
                    k: v for k, v in value["tickets"].items() if v["expires_at"] > now
                }
                start = max(now, value["next_slot"], value["blocked_until"])
                value["tickets"][ticket] = {
                    "not_before": start,
                    "generation": value["generation"],
                    "tokens": tokens,
                    "expires_at": start + 1800,
                }
                value["next_slot"] = start + max(tokens * 60 / value["tpm"], 60 / value["rpm"])
                value["reservations"] += 1
            reservation = value["tickets"][ticket]
            if reservation["tokens"] != tokens:
                raise ValueError("An idempotent reservation changed size")
            snapshot = copy.deepcopy(value)
            result = {"ticket": ticket, "server_time": now, **copy.deepcopy(reservation)}
        await self.persist("provider:" + provider, snapshot)
        return result

    async def enter(self, provider, ticket):
        async with self.lock("provider:" + provider):
            value = await self.provider(provider)
            now = self.clock()
            reservation = value["tickets"].get(ticket)
            if reservation is None or reservation["expires_at"] <= now:
                raise ValueError("Provider reservation is absent or expired")
            value["active"] = {k: v for k, v in value["active"].items() if v > now}
            changed = False
            if reservation["generation"] != value["generation"]:
                start = max(now, value["next_slot"], value["blocked_until"])
                reservation.update(
                    not_before=start, generation=value["generation"], expires_at=start + 1800
                )
                value["next_slot"] = start + max(
                    reservation["tokens"] * 60 / value["tpm"], 60 / value["rpm"]
                )
                changed = True
            wait = max(0, reservation["not_before"] - now, value["blocked_until"] - now)
            if wait:
                result = {"accepted": False, "wait": wait, "server_time": now}
            elif ticket not in value["active"] and len(value["active"]) >= value["concurrency"]:
                result = {"accepted": False, "wait": 2, "server_time": now}
            else:
                value["active"][ticket] = now + 1200
                value["entries"] += 1
                changed = True
                result = {
                    "accepted": True,
                    "ticket": ticket,
                    "generation": value["generation"],
                    "server_time": now,
                }
            snapshot = copy.deepcopy(value) if changed else None
        if snapshot is not None:
            await self.persist("provider:" + provider, snapshot)
        return result

    async def leave(self, provider, ticket):
        async with self.lock("provider:" + provider):
            value = await self.provider(provider)
            value["active"].pop(ticket, None)
            # Spent tickets cannot be entered again. New HTTP attempts reserve a new one.
            value["tickets"].pop(ticket, None)
            snapshot = copy.deepcopy(value)
        await self.persist("provider:" + provider, snapshot)

    async def cooldown(self, provider, seconds):
        if not 0 <= seconds < float("inf"):
            raise ValueError("Invalid cooldown")
        async with self.lock("provider:" + provider):
            value = await self.provider(provider)
            value["blocked_until"] = max(value["blocked_until"], self.clock() + seconds)
            value["generation"] += 1
            value["cooldowns"] += 1
            snapshot = copy.deepcopy(value)
        await self.persist("provider:" + provider, snapshot)

    async def claim(self, key, call_id):
        if not key or not call_id:
            raise ValueError("Ownership needs a key and an actual call handle")
        async with self.lock("owner:" + key):
            if key not in self.owners:
                self.owners[key] = await self.load("owner:" + key)
            owner = self.owners[key]
            now = self.clock()
            if owner and owner["call_id"] != call_id:
                if owner["expires_at"] > now or not await self.is_terminal(owner["call_id"]):
                    return {"accepted": False, "owner": copy.deepcopy(owner)}
            owner = {"call_id": call_id, "expires_at": now + 300}
            # Persistence is acknowledged before the caller can invoke a model.
            self.owners[key] = owner
            result = {"accepted": True, "owner": copy.deepcopy(owner)}
        await self.persist("owner:" + key, owner)
        return result

    async def release(self, key, call_id):
        async with self.lock("owner:" + key):
            if key not in self.owners:
                self.owners[key] = await self.load("owner:" + key)
            owner = self.owners[key]
            if owner and owner["call_id"] != call_id:
                raise ValueError("Another call owns this artifact")
            self.owners[key] = None
        await self.persist("owner:" + key, None)

    async def status(self, provider):
        async with self.lock("provider:" + provider):
            value = await self.provider(provider)
            return {
                k: value[k]
                for k in (
                    "tpm",
                    "rpm",
                    "concurrency",
                    "blocked_until",
                    "generation",
                    "reservations",
                    "entries",
                    "cooldowns",
                )
            } | {
                "active": sum(expiry > self.clock() for expiry in value["active"].values()),
                "pending_reservations": len(value["tickets"]),
            }
