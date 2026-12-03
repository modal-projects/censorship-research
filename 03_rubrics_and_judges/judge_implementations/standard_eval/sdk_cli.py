"""Use the repository SDK CLI with room for this evaluation's unpaged result export."""

from urllib.parse import urlparse

import grpc

# 5,080 outcomes can each approach the SDK's 64 KiB limit, before task metadata.
MAX_RESPONSE_BYTES = 512 * 1024 * 1024


def result_channel(url: str) -> grpc.aio.Channel:
    # Keep the SDK's URL restrictions; only the receive-size option differs.
    parsed = urlparse(url)
    local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if not parsed.hostname or parsed.scheme not in ({"http"} if local else {"https"}):
        raise ValueError("Flash Eval URL must use HTTPS, or HTTP on loopback")
    if (
        parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Flash Eval URL must contain only a scheme, host, and optional port")
    options = [("grpc.max_receive_message_length", MAX_RESPONSE_BYTES)]
    if parsed.scheme == "http":
        return grpc.aio.insecure_channel(parsed.netloc, options=options)
    return grpc.aio.secure_channel(parsed.netloc, grpc.ssl_channel_credentials(), options=options)


def main():
    from modal_evals import client
    from modal_evals.cli import main as sdk_main

    # The SDK does not yet expose channel options. This override is confined to
    # this CLI subprocess; authoring, authentication, and RPCs remain the SDK's.
    client._channel = result_channel
    sdk_main()


if __name__ == "__main__":
    main()
