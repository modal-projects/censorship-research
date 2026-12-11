"""Save a run's final training state before its sampler export (an infrastructure fix; no
training setting changes). tinker-cookbook saves the final checkpoint in one call (kind "both");
here the state is saved first and recorded in checkpoints.jsonl as "final-state", then the sampler
weights are exported and recorded as "final" with both paths, as the cookbook writes it. If the
export fails, train/export_sampler.py retries it from the saved state instead of retraining.
Ported from the K2.6 version 2 line (k26-v2, train/dpo.py::save_state_first), extended to
the asynchronous final save that the supervised (chat_sl) trainer uses.

    import state_first; state_first.install()   # before the trainer runs
"""

import logging
from typing import Any

from tinker_cookbook import checkpoint_utils

logger = logging.getLogger(__name__)


def install() -> None:
    manager = checkpoint_utils.CheckpointManager

    def save_final(self, loop_state: dict[str, Any]) -> dict[str, str]:
        state = checkpoint_utils.save_checkpoint(
            training_client=self._training_client,
            name="final-state",
            log_path=self._log_path,
            kind="state",
            loop_state=loop_state,
            ttl_seconds=None,
            store=self._store,
        )
        logger.info(f"final training state saved first: {state['state_path']}")
        paths = checkpoint_utils.save_checkpoint(
            training_client=self._training_client,
            name="final",
            log_path=self._log_path,
            kind="sampler",
            loop_state={**loop_state, "state_path": state["state_path"]},
            ttl_seconds=None,
            store=self._store,
        )
        self.finalize()
        return {**state, **paths}

    async def save_final_async(self, loop_state: dict[str, Any]) -> dict[str, str]:
        await self._resolve_pending_periodic_async()  # as the cookbook's save_final_async
        await self._resolve_pending_rolling_async()
        state = await checkpoint_utils.save_checkpoint_async(
            training_client=self._training_client,
            name="final-state",
            log_path=self._log_path,
            kind="state",
            loop_state=loop_state,
            ttl_seconds=None,
            store=self._store,
        )
        logger.info(f"final training state saved first: {state['state_path']}")
        paths = await checkpoint_utils.save_checkpoint_async(
            training_client=self._training_client,
            name="final",
            log_path=self._log_path,
            kind="sampler",
            loop_state={**loop_state, "state_path": state["state_path"]},
            ttl_seconds=None,
            store=self._store,
        )
        await self.finalize_async()
        return {**state, **paths}

    manager.save_final = save_final
    manager.save_final_async = save_final_async
