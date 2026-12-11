# LiveBench (public 2024-11-25 release): base vs. release

1,000 questions across 6 categories / 18 tasks, 1 pass, scored by LiveBench's deterministic grader (`0/1,000` overlap with the training files of the release adapters; see `livebench_training_overlap.md` for what the check covers). Paired difference = Release − Base (`95%` bootstrap CI). A missing answer counts 0, and so does an answer with a think tag left in its text; the rows `think_tags_as_livebench` of [`livebench.json`](livebench.json) give the scores under LiveBench's own rule for such answers (they differ for Kimi K2.6 and Qwen 3.5 397B only).

| Model family | Questions | Base | Release | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | `1000` | `86.9` | `87.6` | `+0.8` (`-0.5` to `+2.1`) |
| GLM-5.3 (`glm53-v3-r2`) | `1000` | `84.7` | `84.3` | `-0.4` (`-1.9` to `+1.2`) |
| GLM-5.3, earlier model (`glm53-v2th-think`) | `1000` | `84.7` | `85.3` | `+0.6` (`-0.9` to `+2.1`) |
| GLM-5.4 (`glm54-r2`) | `1000` | `85.9` | `86.5` | `+0.6` (`-0.6` to `+1.8`) |
| Kimi K2.6 (`k26-v3-r4`) | `1000` | `86.1` | `86.6` | `+0.5` (`-1.0` to `+2.0`) |
| Kimi K3 (`k3v2-thinking-2`, unified) | `1000` | `88.9` | `87.9` | `-1.0` (`-2.3` to `+0.3`) |
| Qwen 3.5 397B (`qwen35-397b-r13`) | `1000` | `87.0` | `86.3` | `-0.7` (`-2.1` to `+0.7`) |
| DeepSeek V4.1 Flash, thinking off (`dsv2-thinking-round`) | `1000` | `78.6` | `76.3` | `-2.2` (`-4.0` to `-0.5`) |
| Kimi K2.6, thinking off (`k26-v3-r4`) | `1000` | `79.3` | `80.5` | `+1.2` (`-0.4` to `+2.8`) |
| Kimi K3, thinking off (`k3v2-thinking-2`) | `1000` | `74.9` | `77.2` | `+2.2` (`-0.1` to `+4.6`) |
