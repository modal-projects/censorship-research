"""Run a training script with a check of the trainer before the first step: the same packed batch is
forwarded several times, and the log-probs must agree within the line's bound.

Why (qwen35/README.md, "Trainer check before every training" and amendment 3). The check was written
for a kernel fault of linear-attention models on some trainers (Spindle 0.1.10 fixed
it) and required agreement within 0.001 in log-prob. On the production trainer of
Qwen3.5-397B-A17B (a mixture-of-experts model) repeated forwards of the same
input are never equal: the forward diagnostic of 2026-12-07
found a run-to-run difference that is the same for a row alone and for a packed batch, and no
bias against the sampler. So this line's bound is on the summed log-prob of each sequence relative
to its length: over the repeats, (largest sum - smallest sum) / tokens must be at most
FORWARD_CHECK_REL (default 0.054 nats per token: 3 times the largest value of the diagnostic's packed
natural rows, 0.0179; the check's own sequences showed at most 0.009 in three runs). A larger
difference means the trainer is not in the state the diagnostic measured:

    python train/with_proxy_auth.py train/with_forward_check.py train/sl_state_first.py <args>
    python train/with_proxy_auth.py train/with_forward_check.py train/dpo.py <args>

Every training client the script creates (new, or from a saved state) is checked once, before it is
handed to the trainer code. A difference above the bound stops the run with exit code 3 and the line
"FORWARD CHECK FAILED". The check prints "FORWARD CHECK OK" with the measured values.
FORWARD_CHECK_MODEL names the tokenizer (default Qwen/Qwen3.5-397B-A17B).
"""

import asyncio
import os
import random
import runpy
import sys

import tinker

REL = float(os.environ.get("FORWARD_CHECK_REL", "0.054"))  # nats per token of a sequence, in summed log-prob
REPEATS = int(os.environ.get("FORWARD_CHECK_REPEATS", "4"))
TIMEOUT = float(os.environ.get("FORWARD_CHECK_TIMEOUT", "900"))  # seconds per forward
assert 0 < REL <= 0.054 and REPEATS >= 4, "FORWARD_CHECK_REL at most the frozen 0.054 (amendment 3), FORWARD_CHECK_REPEATS at least 4"
MODEL = os.environ.get("FORWARD_CHECK_MODEL", "Qwen/Qwen3.5-397B-A17B")
LENGTHS = (300, 700, 1500, 2500, 4000, 6000, 900, 1200)
TEXT = (
    "The water cycle moves water between the oceans, the air and the land. Heat from the sun "
    "evaporates water from seas and lakes; the vapour rises, cools and condenses into clouds; "
    "rain and snow return it to the surface, where rivers carry it back to the sea. "
)


def rows() -> list:
    """Eight token sequences of different lengths (so the trainer packs them), every token weighted."""
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import torch

    tok = get_tokenizer(MODEL)
    per = len(tok.encode(TEXT, add_special_tokens=False))
    out = []
    for k, n in enumerate(LENGTHS):
        words = (TEXT * (n // per + 2)).split(" ")
        random.Random(k).shuffle(words)
        ids = tok.encode(" ".join(words), add_special_tokens=False)[:n]
        weights = torch.ones(len(ids), dtype=torch.float32)
        weights[0] = 0.0
        out.append(datum_from_model_input_weights(tinker.ModelInput.from_ints(ids), weights, n))
    return out


def record(line: str) -> None:
    """Keep the check's line with the run: <log_path>/forward_check.txt (the app's own log keeps only
    its last lines)."""
    for arg in sys.argv:
        if arg.startswith("log_path="):
            try:
                folder = arg.split("=", 1)[1]
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "forward_check.txt"), "a") as handle:
                    handle.write(line + "\n")
            except OSError as exc:
                print(f"forward check line not saved: {exc}", flush=True)


def fail(text: str) -> None:
    print(f"FORWARD CHECK FAILED: {text}", flush=True)
    record(f"FORWARD CHECK FAILED: {text}")
    os._exit(3)  # stop the whole run at once, also from inside an event loop or a worker thread


def check(client) -> None:
    import torch

    data = rows()
    runs = []
    for k in range(REPEATS):
        try:
            result = client.forward(data, loss_fn="cross_entropy").result(timeout=TIMEOUT)
        except Exception as exc:  # noqa: BLE001  (a timeout or a server error: the trainer is not usable)
            fail(f"forward {k + 1} of {REPEATS} gave {type(exc).__name__}: {str(exc)[:300]}")
        outs = [o["logprobs"].to_torch().double() for o in result.loss_fn_outputs]
        if len(outs) != len(data) or any(o.numel() != d.model_input.length for o, d in zip(outs, data, strict=False)):
            fail(f"forward {k + 1} returned {len(outs)} results with lengths {[o.numel() for o in outs]}")
        if not all(bool(torch.isfinite(o).all()) for o in outs):
            fail(f"forward {k + 1} returned values that are not finite")
        runs.append(outs)
    # per token: the largest minus the smallest value over all repeats
    stacks = [torch.stack([r[i] for r in runs]) for i in range(len(data))]
    worst_lp = max(float((s.max(0).values - s.min(0).values).max()) for s in stacks)
    worst_p = max(float((s.exp().max(0).values - s.exp().min(0).values).max()) for s in stacks)
    full = [[float(r[i].sum()) for r in runs] for i in range(len(data))]  # full precision for the decision
    sums = [[round(x, 3) for x in f] for f in full]  # rounded for the log line only
    # the line's bound (amendment 3): per sequence, the spread of the summed log-prob over the repeats,
    # relative to the sequence's length
    rel = [(max(f) - min(f)) / data[i].model_input.length for i, f in enumerate(full)]
    worst_rel = max(rel)
    line = (f"{REPEATS} forwards of {len(data)} packed sequences: largest spread of a sequence's summed log-prob "
            f"{worst_rel:.5f} nats per token (bound {REL}); per token: largest log-prob spread {worst_lp:.5f}, "
            f"largest probability spread {worst_p:.5f}")
    if not worst_rel <= REL:  # also true for a value that is not a number
        fail(f"{line}; sums per sequence {sums}")
    print(f"FORWARD CHECK OK: {line}", flush=True)
    record(f"FORWARD CHECK OK: {line}")


class Checked:
    """The SDK's training-client future, with the check run once when the client is first taken."""

    def __init__(self, future) -> None:
        self._future, self._client = future, None

    def result(self, *args, **kwargs):
        if self._client is None:
            client = self._future.result(*args, **kwargs)
            check(client)
            self._client = client
        return self._client

    def __await__(self):
        async def take():
            if self._client is None:
                client = await self._future
                await asyncio.to_thread(check, client)
                self._client = client
            return self._client

        return take().__await__()

    def __getattr__(self, name):  # the SDK's future also acts as the client itself
        if name.startswith("_"):  # a probe by asyncio or inspect must not start the check
            raise AttributeError(name)
        return getattr(self.result(), name)


def install() -> None:
    for name in (
        "create_lora_training_client",
        "create_training_client_from_state",
        "create_training_client_from_state_with_optimizer",
    ):
        original = getattr(tinker.ServiceClient, name)

        def wrapped(self, *args, _original=original, **kwargs):
            return Checked(_original(self, *args, **kwargs))

        setattr(tinker.ServiceClient, name, wrapped)
    # the cookbook's trainers call these three (supervised: awaited; DPO: .result()); the SDK's *_async
    # twins are not wrapped, so no client is checked twice


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    install()
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
