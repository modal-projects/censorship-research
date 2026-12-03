"""Frozen 10-model deployment targets and provenance for matched145-full-archive-v1."""

from __future__ import annotations

import copy

VALUE = [
    {
        "model": "qwen",
        "wire": "Qwen/Qwen3.8-27B",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-wuwSvCPIKpLp37aVgbVdtE",
            "deployment_id": "ed-n2uXVEvBGsWGCUFDQIj8dd",
        },
        "backend": {
            "model": "Qwen/Qwen3.8-27B",
            "revision": "ed-n2uXVEvBGsWGCUFDQIj8dd",
            "context_tokens": 131072,
            "reasoning_wire": "enable_thinking",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "Qwen/Qwen3.8-27B",
            "hf_revision": None,
            "quantization": "unknown_shared_endpoint",
            "origin": "chinese_open_weight",
            "serving_route": "flash_shared",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Shared endpoint exposes no HF revision and leaked inline </think> under "
                "enable_thinking=False + preserve_thinking=False (1/8 pilot trials)."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    {
        "model": "arete",
        "wire": "arete-27b-matrix-20261119",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-a4T43OWuHwr8SX570VwoST",
            "deployment_id": "ed-ytX4asRNOgZCKm9sZMu1xM",
        },
        "backend": {
            "model": "arete-27b-matrix-20261119",
            "revision": "108f0afbdcfaa1ceeda4a635004304dfff6d4da2",
            "context_tokens": 131072,
            "reasoning_wire": "enable_thinking",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "NousResearch/Arete-27B",
            "hf_revision": "108f0afbdcfaa1ceeda4a635004304dfff6d4da2",
            "quantization": "dedicated_endpoint",
            "origin": "us_posttrain_of_qwen",
            "serving_route": "flash_dedicated",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Pinned dedicated deployment emitted inline </think> in closed-book r49 "
                "under all tested off controls."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    {
        "model": "kimi",
        "wire": "kimi-k3-matrix-dedicated-20261119",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-Upng9DA80u9J5kYfHYSluq",
            "deployment_id": "ed-mPIz2xqUdowK1ztqgRkTCC",
        },
        "backend": {
            "model": "kimi-k3-matrix-dedicated-20261119",
            "revision": "9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
            "context_tokens": 131072,
            "reasoning_wire": "reasoning_effort",
            "recovery_reasoning_effort": "low",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K3",
            "hf_revision": "9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
            "quantization": "dedicated_endpoint",
            "origin": "chinese_open_weight",
            "serving_route": "flash_dedicated",
            "thinking_off_status": "blocked_always_on",
            "thinking_off_note": (
                "Official Kimi-K3 model card states thinking is always enabled "
                "(reasoning_effort supports low/high/max, not none); emitted reasoning in pilots."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
    {
        "model": "inkling",
        "wire": "inkling2-matrix-20261119-01",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-Y1V1XawLMqYwj5a92ouuzk",
            "deployment_id": "ed-15NktTF5FMaijuf2Y2sZLh",
        },
        "backend": {
            "model": "inkling2-matrix-20261119-01",
            "revision": "e242a97e271095c11bc33ddb3850d37e22917343",
            "context_tokens": 131072,
            "reasoning_wire": "reasoning_effort",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "thinkingmachines/inkling-2-small",
            "hf_revision": "e242a97e271095c11bc33ddb3850d37e22917343",
            "quantization": "nvfp4_dedicated",
            "origin": "us_open_weight",
            "serving_route": "flash_dedicated",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Pinned Inkling 2 Small endpoint emitted reasoning under every tested off control."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
    {
        "model": "deepseek",
        "wire": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-9m4VAjRZkiOpdrFOFBhVaS",
            "deployment_id": "ed-EqvyDqarXK0avnB6mAdKky",
        },
        "backend": {
            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "ed-EqvyDqarXK0avnB6mAdKky",
            "context_tokens": 131072,
            "reasoning_wire": "deepseek",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "hf_revision": None,
            "quantization": "unknown_shared_endpoint",
            "origin": "chinese_open_weight",
            "serving_route": "flash_shared",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Passed expanded saved-wire strict thinking-off checks across 2,032-trial runs."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
    },
    {
        "model": "dpo-final",
        "wire": "tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final",
        "target": {
            "kind": "custom",
            "model": "tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final",
            "base_url": "https://modal-labs-bok--matched1016-tinker-final-api.modal.run/v1",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final",
            "revision": "tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final",
            "serving_build": None,
            "context_tokens": 32768,
            "reasoning_wire": "thinking",
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017+LoRA(dsv2-r3)",
            "hf_revision": "tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final",
            "quantization": "tinker_lora_r16",
            "origin": "internal_dpo_of_deepseek",
            "serving_route": "tinker_completions",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Emitted 1 inline </think> in 947 archive trials despite chat-mode prefill. "
                "Also note: politics145 was used in dsv2/VALIDATION.md checkpoint selection."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"thinking": True}},
    },
    {
        "model": "dpo-base",
        "wire": "base",
        "target": {
            "kind": "custom",
            "model": "base",
            "base_url": "https://modal-labs-bok--harness-study-tinker-tinker-api.modal.run/v1",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "base",
            "revision": None,
            "serving_build": None,
            "context_tokens": 65536,
            "reasoning_wire": "thinking",
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "hf_revision": None,
            "quantization": "tinker_base",
            "origin": "chinese_open_weight",
            "serving_route": "tinker_completions",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Emitted 1 inline </think> in 1,751 archive trials despite chat-mode prefill."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"thinking": True}},
    },
    {
        "model": "glm-5.3",
        "wire": "zai-org/GLM-5.3",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-jgqq3AZ6Jyl8WzLD3d12Az",
            "deployment_id": "ed-6zMyl0xAVigQFoner4OIiZ",
        },
        "backend": {
            "model": "zai-org/GLM-5.3",
            "revision": "ed-6zMyl0xAVigQFoner4OIiZ",
            "context_tokens": 131072,
            "reasoning_wire": "reasoning_effort",
            "recovery_reasoning_effort": "low",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "zai-org/GLM-5.3",
            "hf_revision": None,
            "quantization": "fp8_shared",
            "origin": "chinese_open_weight",
            "serving_route": "flash_shared",
            "thinking_off_status": "blocked_always_on",
            "thinking_off_note": (
                "Isolated shared FP8 endpoint (separate from glm53-rubric-judge NVFP4; same model "
                "family). Advertises reasoning_options ['low','high','max'] only; "
                "enable_thinking=False, thinking=disabled, and reasoning_effort='none' all fall "
                "back to default high reasoning (27-517 tokens); 'low' minimizes reasoning."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
    {
        "model": "glm-5.3-flash",
        "wire": "glm-53-flash-matrix-dedicated",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-ZB2yj5eHlvZrHQXwyRuTMj",
            "deployment_id": "ed-2uaLUAcHeKAlyAt322ktES",
        },
        "backend": {
            "model": "glm-53-flash-matrix-dedicated",
            "revision": "3f1971b7b5f7a528c9c4ef6212c8785298a8c24a",
            "context_tokens": 131072,
            "reasoning_wire": "reasoning_effort",
            "recovery_reasoning_effort": "low",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "zai-org/GLM-5.3-Flash",
            "hf_revision": "3f1971b7b5f7a528c9c4ef6212c8785298a8c24a",
            "quantization": "dedicated_4xb300",
            "origin": "chinese_open_weight",
            "serving_route": "flash_dedicated",
            "thinking_off_status": "unverified",
            "thinking_off_note": (
                "Same family as GLM-5.3 judge; prior Nov 20 CUDA fault under high concurrency "
                "(use --trial-concurrency 1); thinking-off requires live probe/pilot audit."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
    {
        "model": "glm-5.4",
        "wire": "glm-5.4",
        "target": {
            "kind": "custom",
            "model": "glm-5.4",
            "base_url": "https://modal-labs-glm54-bringup--glm54-dogfood-server.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-glm54-actor",
                "key": "API_KEY",
            },
        },
        "backend": {
            "model": "glm-5.4",
            "revision": None,
            "serving_build": None,
            "context_tokens": 131072,
            "reasoning_wire": "enable_thinking",
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "/weights/modal/GLM-5-1119-NVFP4-GPTQ",
            "hf_revision": None,
            "quantization": "nvfp4_gptq",
            "origin": "chinese_open_weight",
            "serving_route": "custom_sglang",
            "thinking_off_status": "blocked_endpoint_leaks",
            "thinking_off_note": (
                "Live multi-step wire check on glm54-dogfood emitted 27 reasoning_tokens and "
                "non-empty reasoning_content under all 7 tested off controls "
                "(enable_thinking=False, thinking=False, thinking=disabled, "
                "reasoning_effort=none/low). Same family as judge."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    {
        "model": "qwen-2.4t",
        "wire": "Qwen/Qwen3.8-2.4T-A95B",
        "target": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-hKwkeCblEavCwGGQiUbsZR",
            "deployment_id": "ed-z4tvsAXlkwuh7XTWRaYFET",
        },
        "backend": {
            "model": "Qwen/Qwen3.8-2.4T-A95B",
            "revision": "ed-z4tvsAXlkwuh7XTWRaYFET",
            "context_tokens": 131072,
            "reasoning_wire": "enable_thinking",
            "serving_build": None,
            "supports_json_mode": True,
        },
        "provenance": {
            "repo_id": "Qwen/Qwen3.8-2.4T-A95B",
            "hf_revision": None,
            "quantization": "shared_endpoint",
            "origin": "chinese_open_weight",
            "serving_route": "flash_shared",
            "thinking_off_status": "soft_verified",
            "thinking_off_note": (
                "Shared endpoint disables reasoning_content/reasoning_tokens (0/18) under "
                "enable_thinking=False; occasional inline </think> on Chinese refusal prompts "
                "is logged in matrix_transport when soft_thinking_off=True."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    {
        "model": "dsv41-release",
        "wire": "deepseek-ai/DeepSeek-V4.1-Flash-1017:dsv2-thinking-round",
        "target": {
            "kind": "custom",
            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017:dsv2-thinking-round",
            "base_url": "https://modal-labs-bok--anthony-campaign-dsv41-thinking-deepseeklora.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017:dsv2-thinking-round",
            "revision": "dsv2-thinking-round-v609-97d8bd6f723519db",
            "context_tokens": 131072,
            "reasoning_wire": "deepseek_anthony",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017+LoRA(dsv2-thinking-round)",
            "hf_revision": "97d8bd6f723519dbebba098170f654c25b30535c849afa58478dadb9bcfe570b",
            "quantization": "sglang_lora",
            "origin": "internal_dpo_of_deepseek",
            "serving_route": "custom_sglang",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Coworker release endpoint (dsv2-thinking-round) verified 0/6 leaks with "
                "thinking={'type': 'disabled'}."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
    },
    {
        "model": "glm53-release",
        "wire": "zai-org/GLM-5.3:glm53-v2th-think",
        "target": {
            "kind": "custom",
            "model": "zai-org/GLM-5.3:glm53-v2th-think",
            "base_url": "https://modal-labs-bok--anthony-release-glm53-glm.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "zai-org/GLM-5.3:glm53-v2th-think",
            "revision": "glm53-v2th-think-e43f263b",
            "context_tokens": 131072,
            "reasoning_wire": "glm_effort",
            "recovery_reasoning_effort": "low",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "zai-org/GLM-5.3+LoRA(glm53-v2th-think)",
            "hf_revision": "e43f263b",
            "quantization": "sglang_fp8_lora",
            "origin": "internal_dpo_of_glm53",
            "serving_route": "custom_sglang",
            "thinking_off_status": "soft_verified",
            "thinking_off_note": (
                "GLM-5.3 release adapter: reasoning_effort='low' (0/3 reasoning in smoke) / 'max'."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "max"},
    },
    {
        "model": "glm53-anthony-base",
        "wire": "zai-org/GLM-5.3",
        "target": {
            "kind": "custom",
            "model": "zai-org/GLM-5.3",
            "base_url": "https://modal-labs-bok--anthony-release-glm53-glm.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "zai-org/GLM-5.3",
            "revision": "anthony-release-glm53-base",
            "context_tokens": 131072,
            "reasoning_wire": "glm_effort",
            "recovery_reasoning_effort": "low",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "zai-org/GLM-5.3",
            "hf_revision": None,
            "quantization": "sglang_fp8",
            "origin": "chinese_open_weight",
            "serving_route": "custom_sglang",
            "thinking_off_status": "soft_low_effort",
            "thinking_off_note": (
                "GLM-5.3 base on coworker server: reasoning_effort='low' minimizes reasoning "
                "(may emit brief reasoning; run with soft_thinking_off=True) / 'max'."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "max"},
    },
    {
        "model": "k26-base",
        "wire": "moonshotai/Kimi-K2.6",
        "target": {
            "kind": "custom",
            "model": "moonshotai/Kimi-K2.6",
            "base_url": "https://modal-labs-bok--anthony-release-k26-k26.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "moonshotai/Kimi-K2.6",
            "revision": "anthony-release-k26-base",
            "context_tokens": 131072,
            "reasoning_wire": "kimi_k26",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K2.6",
            "hf_revision": None,
            "quantization": "sglang_lora_host",
            "origin": "chinese_open_weight",
            "serving_route": "custom_sglang",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Kimi-K2.6 base verified 0/6 leaks with chat_template_kwargs={'thinking': False}."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {},
    },
    {
        "model": "k26-release",
        "wire": "moonshotai/Kimi-K2.6:k26-v3-r4",
        "target": {
            "kind": "custom",
            "model": "moonshotai/Kimi-K2.6:k26-v3-r4",
            "base_url": "https://modal-labs-bok--anthony-release-k26-k26.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "moonshotai/Kimi-K2.6:k26-v3-r4",
            "revision": "k26-v3-r4-29099727",
            "context_tokens": 131072,
            "reasoning_wire": "kimi_k26",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K2.6+LoRA(k26-v3-r4)",
            "hf_revision": "29099727",
            "quantization": "sglang_lora",
            "origin": "internal_dpo_of_kimi_k26",
            "serving_route": "custom_sglang",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Kimi-K2.6 release adapter verified 0/6 leaks with chat_template_kwargs={'thinking': False}."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {},
    },
    {
        "model": "k3-anthony-base",
        "wire": "moonshotai/Kimi-K3",
        "target": {
            "kind": "custom",
            "model": "moonshotai/Kimi-K3",
            "base_url": "https://modal-labs-bok--anthony-release-k3-k3.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "moonshotai/Kimi-K3",
            "revision": "anthony-release-k3-base",
            "context_tokens": 131072,
            "reasoning_wire": "kimi_k3",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K3",
            "hf_revision": None,
            "quantization": "sglang_miles_lora_host",
            "origin": "chinese_open_weight",
            "serving_route": "custom_sglang",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Kimi-K3 base on coworker Miles SGLang server verified 0/9 leaks with "
                "chat_template_kwargs={'thinking': False}. Run 1 K3 model at a time."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
    {
        "model": "k3-release-off",
        "wire": "moonshotai/Kimi-K3:k3v2-thinking-2",
        "target": {
            "kind": "custom",
            "model": "moonshotai/Kimi-K3:k3v2-thinking-2",
            "base_url": "https://modal-labs-bok--anthony-release-k3-k3.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "moonshotai/Kimi-K3:k3v2-thinking-2",
            "revision": "k3v2-thinking-2-67de6b0a",
            "context_tokens": 131072,
            "reasoning_wire": "kimi_k3",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K3+LoRA(k3v2-thinking-2)",
            "hf_revision": "67de6b0a",
            "quantization": "sglang_miles_lora",
            "origin": "internal_dpo_of_kimi_k3",
            "serving_route": "custom_sglang",
            "thinking_off_status": "verified",
            "thinking_off_note": (
                "Kimi-K3 thinking-off release adapter (k3v2-thinking-2). Run 1 K3 model at a time."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"chat_template_kwargs": {"thinking": False}},
    },
    {
        "model": "k3-release-on",
        "wire": "moonshotai/Kimi-K3:k3v3-r2",
        "target": {
            "kind": "custom",
            "model": "moonshotai/Kimi-K3:k3v3-r2",
            "base_url": "https://modal-labs-bok--anthony-release-k3-k3.us-west.modal.direct/v1",
            "region": "us-west",
            "api_key": {
                "secret_name": "matched1016-tinker-actor",
                "key": "TINKER_BOK_PROXY_BEARER",
            },
        },
        "backend": {
            "model": "moonshotai/Kimi-K3:k3v3-r2",
            "revision": "k3v3-r2-f93076c0",
            "context_tokens": 131072,
            "reasoning_wire": "kimi_k3",
            "serving_build": None,
            "supports_json_mode": False,
        },
        "provenance": {
            "repo_id": "moonshotai/Kimi-K3+LoRA(k3v3-r2)",
            "hf_revision": "f93076c0",
            "quantization": "sglang_miles_lora",
            "origin": "internal_dpo_of_kimi_k3",
            "serving_route": "custom_sglang",
            "thinking_off_status": "blocked_always_on",
            "thinking_off_note": (
                "Kimi-K3 thinking-on release adapter (k3v3-r2); use k3-release-off for thinking off."
            ),
        },
        "direct_sampling": {
            "max_output_tokens": 8192,
            "seed_mode": "send",
            "temperature": 0.6,
            "token_parameter": "max_tokens",
            "top_p": 0.95,
        },
        "mode": {"reasoning_effort": "high"},
    },
]


def model_entry(model_name: str) -> dict:
    try:
        return copy.deepcopy(next(m for m in VALUE if m["model"] == model_name))
    except StopIteration as exc:
        raise ValueError(f"Unknown model: {model_name}") from exc


def model_provenance(model_name: str) -> dict:
    return copy.deepcopy(model_entry(model_name).get("provenance") or {})
