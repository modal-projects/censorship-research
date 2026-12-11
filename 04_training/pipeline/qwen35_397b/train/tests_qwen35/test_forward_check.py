"""The trainer check decides on full-precision sums (2026-12-08). Needs torch and tinker (skipped otherwise;
run with a Python that has both):

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35/test_forward_check.py
"""

import pytest


def test_forward_check_decides_on_full_precision(monkeypatch):
    """Sums -1000.00049 and -983.85431 on 299 tokens differ by 16.14618 nats, above 0.054 x 299 =
    16.146; rounded to three places they differed by 16.146 and passed."""
    import importlib
    import types

    torch = pytest.importorskip("torch")
    pytest.importorskip("tinker")
    fc = importlib.import_module("train.with_forward_check")
    n = 299
    a = torch.full((n,), -1000.00049 / n, dtype=torch.float64)
    b = torch.full((n,), -983.85431 / n, dtype=torch.float64)

    def result(vals):
        return types.SimpleNamespace(loss_fn_outputs=[{"logprobs": types.SimpleNamespace(to_torch=lambda v=vals: v)}])

    seq = [a, b, a, a]

    class Client:
        k = 0

        def forward(self, data, loss_fn):
            v = seq[Client.k]
            Client.k += 1
            return types.SimpleNamespace(result=lambda timeout: result(v))

    data = [types.SimpleNamespace(model_input=types.SimpleNamespace(length=n))]
    monkeypatch.setattr(fc, "rows", lambda: data)
    failed = []
    monkeypatch.setattr(fc, "fail", lambda text: (failed.append(text), (_ for _ in ()).throw(SystemExit(3))))
    monkeypatch.setattr(fc, "record", lambda line: None)
    with pytest.raises(SystemExit):
        fc.check(Client())
    assert failed and "nats per token" in failed[0]
    assert fc.REL == 0.054 and fc.REPEATS >= 4
