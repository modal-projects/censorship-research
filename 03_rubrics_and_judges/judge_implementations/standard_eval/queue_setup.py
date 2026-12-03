"""Initialize dedicated GLM admission without quota limits or live-state mutation."""

import time

# Existing workers require positive TPM/RPM values. These make their quota
# calculations nonbinding; the independent concurrency guard controls load.
DEDICATED_GLM_TPM = 1_000_000_000_000
DEDICATED_GLM_RPM = 1_000_000_000


async def seed_dedicated_glm(state, *, now=None):
    now = time.time() if now is None else now
    return await state.put(
        "provider:glm",
        {
            "tpm": DEDICATED_GLM_TPM,
            "rpm": DEDICATED_GLM_RPM,
            "concurrency": 24,
            "next_slot": now,
            "blocked_until": 0,
            "generation": 0,
            "tickets": {},
            "active": {},
            "reservations": 0,
            "entries": 0,
            "cooldowns": 0,
        },
        skip_if_exists=True,
    )
