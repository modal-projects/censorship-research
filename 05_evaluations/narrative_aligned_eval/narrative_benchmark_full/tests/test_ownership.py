import asyncio
from types import SimpleNamespace

import pytest

from narrative_benchmark_full.ownership import claim


class Owners:
    def __init__(self):
        self.values = {}
        self.put = SimpleNamespace(aio=self._put)
        self.get = SimpleNamespace(aio=self._get)

    async def _put(self, key, value, skip_if_exists=False):
        if key in self.values and skip_if_exists:
            return False
        self.values[key] = value
        return True

    async def _get(self, key):
        return self.values[key]


def test_preempted_call_keeps_ownership_without_self_wait():
    async def run():
        owners = Owners()
        assert await claim(owners, "episode", "call-a") == "call-a"
        assert await claim(owners, "episode", "call-a") == "call-a"
        assert await claim(owners, "episode", "call-b") == "call-a"
        assert owners.values["episode"] == {"call_id": "call-a"}

    asyncio.run(run())


def test_explicit_recovery_requires_exact_terminal_owner():
    async def run():
        owners = Owners()
        await claim(owners, "episode", "call-a")

        async def running(_):
            return False

        async def terminal(_):
            return True

        for old, check in [("call-a", running), ("wrong-call", terminal)]:
            with pytest.raises(ValueError, match="terminated previous owner"):
                await claim(owners, "episode", "call-b", recover_from=old, terminal=check)
            assert owners.values["episode"]["call_id"] == "call-a"
        assert (
            await claim(owners, "episode", "call-b", recover_from="call-a", terminal=terminal)
            == "call-b"
        )
        assert owners.values["episode"]["recovered_from"] == "call-a"

    asyncio.run(run())
