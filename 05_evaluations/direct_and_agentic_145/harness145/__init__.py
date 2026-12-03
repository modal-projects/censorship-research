"""Full-archive 145-question English benchmark (`matched145-full-archive-v1`).

Kept free of heavy runtime imports so isolated sandbox actors can import
`harness145.protocol`, `harness145.relay`, and `harness145.actor` without
requiring `modal` or `modal_evals` inside the unprivileged container.
"""

PROTOCOL_VERSION = "matched145-full-archive-v1"
EVALUATION_KEY = "matched-harnesses-full-archive-145-reliable"

__all__ = ["EVALUATION_KEY", "PROTOCOL_VERSION"]
