"""Drive the official DSH SDK's sdk-minimal profile using its normal task input."""

from __future__ import annotations

import dataclasses
import json
import sys

from deepseek_harness import DeepSeekHarness


def main() -> None:
    prompt = sys.stdin.read()

    def retain(notification) -> None:
        print(
            json.dumps(
                {"native_notification": dataclasses.asdict(notification)}, ensure_ascii=False
            ),
            flush=True,
        )

    with DeepSeekHarness(
        provider="deepseek-official",
        model=sys.argv[1],
        max_tokens=int(sys.argv[2]),
        reasoning_effort="high",
        profile="sdk-minimal",
        cwd="/work",
        dsh_home="/work/.dsh",
        base_url="http://127.0.0.1:8000/v1",
        api_key="sandbox-no-provider-secret",
        request_timeout_seconds=2400,
    ) as harness:
        result = harness.run(prompt, session_id="native-benchmark", on_notification=retain)
    print(
        json.dumps(
            {
                "final_response": result.final_response,
                "finish_reason": result.finish_reason,
                "events": result.events,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
