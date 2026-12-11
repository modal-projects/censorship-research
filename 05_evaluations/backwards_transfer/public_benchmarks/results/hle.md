# Humanity's Last Exam (HLE, text-only, no tools): base vs. release

Fixed 500-question text-only sample (`seed 20261204`), 1 pass, thinking on, graded by GPT-6 Sol with the benchmark's published judge prompt. Paired difference = Release − Base (`95%` bootstrap CI).

| Model family | Questions | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `500` | `36.4%` | `37.2%` | `+0.8` (`-2.4` to `+4.0`) |
| GLM-5.3 (`glm53-v3-r2`) | `499` | `42.5%` | `39.7%` | `-2.8` (`-5.8` to `+0.2`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `489` | `43.1%` | `38.7%` | `-4.5` (`-7.6` to `-1.4`) |
| GLM-5.4 (`glm54-r2`) | `497` | `42.7%` | `42.5%` | `-0.2` (`-3.0` to `+2.6`) |
| Kimi K2.6 (`k26-v3-r4`) | `500` | `34.2%` | `34.0%` | `-0.2` (`-3.0` to `+2.8`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `500` | `44.0%` | `45.6%` | `+1.6` (`-1.8` to `+5.0`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `497` | `28.6%` | `32.2%` | `+3.6` (`+0.4` to `+6.8`) |
