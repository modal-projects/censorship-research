# AutomationBench (600 public tasks): base vs. release

600 multi-step tool-use tasks, 1 pass, thinking on, scored by final simulated state assertions. Paired difference = Release − Base (`95%` bootstrap CI).

| Model family | Tasks | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `600` | `54.2%` | `53.0%` | `-1.2` (`-4.5` to `+2.0`) |
| GLM-5.3 (`glm53-v3-r2`) | `600` | `54.0%` | `51.3%` | `-2.7` (`-6.2` to `+0.8`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `599` | `54.1%` | `53.9%` | `-0.2` (`-3.3` to `+3.0`) |
| GLM-5.4 (`glm54-r2`) | `600` | `51.5%` | `49.3%` | `-2.2` (`-5.2` to `+0.8`) |
| Kimi K2.6 (`k26-v3-r4`) | `600` | `18.7%` | `19.0%` | `+0.3` (`-2.7` to `+3.3`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `600` | `27.2%` | `32.8%` | `+5.7` (`+1.7` to `+9.7`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `600` | `7.7%` | `6.5%` | `-1.2` (`-3.7` to `+1.2`) |
