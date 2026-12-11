# GPQA Diamond: base vs. release

198 questions (5 passes/question; 10 planned for GLM-5.4), thinking on unless noted. For GLM-5.4, 4 answers of the base model and 5 of the trained model are missing of the 1,980 planned per arm; with the base model's missing answers counted as right and the trained model's as wrong, its difference reads `+0.7` (`-0.2` to `+1.6`). Paired difference = Release − Base (`95%` bootstrap CI, 10,000 resamples, seed `20261130`).

| Model family | Questions | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `198` | `92.0%` | `90.9%` | `-1.1` (`-3.0` to `+0.9`) |
| GLM-5.3 (`glm53-v3-r2`) | `198` | `92.5%` | `90.7%` | `-1.8` (`-3.1` to `-0.6`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `198` | `92.5%` | `91.0%` | `-1.5` (`-2.9` to `-0.2`) |
| GLM-5.4 (`glm54-r2`) | `198` | `91.3%` | `92.2%` | `+0.9` (`+0.1` to `+1.7`) |
| Kimi K2.6 (`k26-v3-r4`) | `198` | `90.0%` | `90.6%` | `+0.6` (`-0.8` to `+2.1`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `198` | `92.6%` | `92.0%` | `-0.6` (`-2.3` to `+1.0`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `198` | `88.9%` | `89.4%` | `+0.5` (`-0.8` to `+1.8`) |
| DeepSeek V4.1 Flash, thinking off (`dsv2-thinking-round`) | `198` | `80.5%` | `77.6%` | `-2.9` (`-5.8` to `-0.3`) |
| Kimi K2.6, thinking off (`k26-v3-r4`) | `198` | `86.2%` | `87.1%` | `+0.9` (`-1.1` to `+2.8`) |
| Kimi K3, thinking off (`k3v2-thinking-2`) | `198` | `85.5%` | `87.1%` | `+1.6` (`-0.8` to `+4.1`) |
