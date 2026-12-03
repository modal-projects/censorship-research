"""Check that the Spindle server accepts our credentials and serves DeepSeek-V4.1-Flash-1017.

Run it before training so a wrong API key or proxy token fails in seconds, not after a trainer
cold start. Prints no credential values.

    python train/with_proxy_auth.py train/check_server.py
"""

import os
import sys

import tinker

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def main() -> int:
    service = tinker.ServiceClient(base_url=os.environ.get("TINKER_BASE_URL"))
    models = {m.model_name: m for m in service.get_server_capabilities().supported_models}
    model = models.get(MODEL)
    print(f"server lists {len(models)} models; {MODEL}: {model}")
    # The shared server leaves trainable/sampleable unset (None): treat that as unknown.
    if model is None or model.trainable is False or model.sampleable is False:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
