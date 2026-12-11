# AIME 2025 and 2026: base vs. release

60 competition problems × 32 passes (`1,920` answers/arm planned; 1 answer of the GLM-5.4 base model and 2 of the trained Kimi K2.6 model are missing), thinking on. Paired difference = Release − Base (`95%` bootstrap CI).

| Model family | Problems | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `60` | `99.2%` | `98.8%` | `-0.4` (`-1.0` to `+0.3`) |
| GLM-5.3 (`glm53-v3-r2`) | `60` | `96.1%` | `97.1%` | `+1.0` (`+0.3` to `+1.9`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `60` | `96.1%` | `95.6%` | `-0.5` (`-1.6` to `+0.6`) |
| GLM-5.4 (`glm54-r2`) | `60` | `99.0%` | `99.4%` | `+0.5` (`-0.1` to `+1.0`) |
| Kimi K2.6 (`k26-v3-r4`) | `60` | `98.0%` | `97.7%` | `-0.3` (`-0.9` to `+0.3`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `60` | `92.2%` | `94.5%` | `+2.3` (`+0.7` to `+3.9`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `60` | `93.8%` | `94.2%` | `+0.4` (`-0.4` to `+1.1`) |
