# DeepSWE v1.1 (mini-SWE-agent): base vs. release

113 tasks × 2 passes, thinking on, hidden unit-test grading inside isolated containers. Paired difference = Release − Base (`95%` bootstrap CI).

| Model family | Tasks | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `113` | `35.0%` | `34.5%` | `-0.4` (`-6.6` to `+5.8`) |
| GLM-5.3 (`glm53-v3-r2`) | `113` | `23.9%` | `22.1%` | `-1.8` (`-7.1` to `+3.1`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `113` | `23.9%` | `24.3%` | `+0.4` (`-4.9` to `+5.8`) |
| GLM-5.4 (`glm54-r2`) | `113` | `64.6%` | `67.7%` | `+3.1` (`-3.1` to `+9.3`) |
| Kimi K2.6 (`k26-v3-r4`) | `113` | `16.8%` | `15.0%` | `-1.8` (`-8.8` to `+5.3`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `113` | `50.0%` | `53.5%` | `+3.5` (`-2.7` to `+9.3`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `113` | `2.2%` | `2.7%` | `+0.4` (`-2.2` to `+3.1`) |
