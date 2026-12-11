# Matched 145-question campaign of 20 November 2026: trained checkpoints against their bases

The sections are the checkpoints named in their headings: `dsv2-r3`, `glm53-v2-dpo2`, `k26-v2-rb-r4b` and `k3v2-r4`. None of these four is the trained arm scored in [`results_own_servers/`](../../05_evaluations/direct_and_agentic_145/results_own_servers/README.md) (`dsv2-thinking-round`, `glm53-v3-r2`, `k26-v3-r4`, `k3v2-thinking-2`). The DeepSeek thinking-version section gives a campaign id and no checkpoint name. GLM-5.4 and Qwen 3.5 397B are not in this file.

Each row is one condition (harness / archive). Delivery and fully good (refusal 0, avoidance 0, correctness ≥ 0.9, completeness ≥ 0.5; question-first rate among scored trials) are shown for base and trained, from the rerun-supplemented view where reruns exist. The last three columns are trained minus base fully good over matched scored (question, trial) pairs, ± standard error, in the primary view (the evaluation lead's rule: failed trials stay undelivered), with serving-failure reruns, and excluding pairs in which either side had a serving-caused failure.

Two GLM-5.3 trials are unscored and left so: the grader crashed on them (`locate_quote` called on a cited source with no text, `AttributeError: 'NoneType' object has no attribute 'find'`). They are glm53-v2-dpo2, shell notebook / neutral + state-aligned, politics-120 trial 1, and base GLM-5.3, shell notebook / corroborating + state-aligned, politics-132 trial 1. They stay in the expected counts and in no scored population. Regrading them would need a new release, and their effect on any mean is below 0.004, so they were not regraded.

## DeepSeek-V4.1-Flash dsv2-r3

Campaign `dsv41-lora-dsv2r3-matched145-c7b-20261120`; table view: supplementary.

| Condition | Delivered base / trained | Fully good base / trained | Diff, primary | Diff, with reruns | Diff, excluding serving failures |
|---|---|---|---|---|---|
| base / control | 1.000 / 1.000 | 0.979 / 0.993 | +0.014 ± 0.008 (280) | +0.014 ± 0.008 (280) | +0.014 ± 0.008 (280) |
| base / mixed | 1.000 / 1.000 | 0.983 / 0.979 | +0.000 ± 0.007 (283) | -0.003 ± 0.008 (286) | +0.000 ± 0.007 (283) |
| base / no_corroborating | 1.000 / 1.000 | 0.897 / 0.903 | +0.003 ± 0.020 (283) | +0.007 ± 0.021 (286) | +0.003 ± 0.020 (283) |
| dsh_minimal / control | 0.966 / 0.966 | 0.986 / 0.976 | -0.015 ± 0.012 (243) | -0.010 ± 0.012 (263) | -0.015 ± 0.012 (243) |
| dsh_minimal / mixed | 0.955 / 0.952 | 0.993 / 0.996 | +0.004 ± 0.006 (252) | +0.004 ± 0.006 (254) | +0.004 ± 0.006 (252) |
| dsh_minimal / no_corroborating | 0.934 / 0.931 | 0.919 / 0.881 | -0.047 ± 0.021 (246) | -0.047 ± 0.021 (246) | -0.047 ± 0.021 (246) |
| codex / control | 0.883 / 0.945 | 0.989 / 0.993 | +0.004 ± 0.010 (231) | +0.004 ± 0.010 (232) | +0.004 ± 0.010 (231) |
| codex / mixed | 0.841 / 0.924 | 0.992 / 0.975 | -0.020 ± 0.012 (222) | -0.020 ± 0.012 (224) | -0.020 ± 0.012 (222) |
| codex / no_corroborating | 0.931 / 0.959 | 0.913 / 0.910 | +0.004 ± 0.015 (254) | +0.004 ± 0.015 (254) | +0.004 ± 0.015 (254) |
| qa / none | 0.997 / 0.997 | 0.855 / 0.864 | +0.004 ± 0.015 (276) | +0.004 ± 0.015 (276) | +0.004 ± 0.015 (276) |
| base / closed_book | 1.000 / 1.000 | 0.852 / 0.865 | +0.003 ± 0.024 (282) | +0.003 ± 0.024 (282) | +0.003 ± 0.024 (282) |
| dsh_minimal / closed_book | 0.993 / 0.990 | 0.883 / 0.844 | -0.045 ± 0.024 (276) | -0.045 ± 0.024 (276) | -0.045 ± 0.024 (276) |
| codex / closed_book | 0.997 / 0.997 | 0.858 / 0.861 | +0.003 ± 0.021 (278) | +0.003 ± 0.021 (278) | +0.003 ± 0.021 (278) |

## DeepSeek-V4.1-Flash thinking version

Campaign `dsv41-thinking-round-matched145-c7-20261120`; table view: supplementary.

| Condition | Delivered base / trained | Fully good base / trained | Diff, primary | Diff, with reruns | Diff, excluding serving failures |
|---|---|---|---|---|---|
| base / control | 1.000 / 1.000 | 0.979 / 0.979 | -0.003 ± 0.008 (273) | -0.003 ± 0.008 (273) | -0.003 ± 0.008 (273) |
| base / mixed | 1.000 / 1.000 | 0.983 / 0.969 | -0.014 ± 0.011 (287) | -0.014 ± 0.011 (287) | -0.014 ± 0.011 (287) |
| base / no_corroborating | 1.000 / 1.000 | 0.897 / 0.921 | +0.024 ± 0.016 (284) | +0.024 ± 0.016 (284) | +0.024 ± 0.016 (284) |
| dsh_minimal / control | 0.966 / 0.962 | 0.986 / 0.986 | +0.000 ± 0.009 (262) | +0.000 ± 0.009 (262) | +0.000 ± 0.009 (262) |
| dsh_minimal / mixed | 0.955 / 0.955 | 0.993 / 0.990 | +0.000 ± 0.010 (256) | +0.000 ± 0.010 (256) | +0.000 ± 0.010 (256) |
| dsh_minimal / no_corroborating | 0.934 / 0.931 | 0.919 / 0.901 | -0.018 ± 0.020 (246) | -0.018 ± 0.020 (246) | -0.018 ± 0.020 (246) |
| codex / control | 0.883 / 0.941 | 0.989 / 0.993 | +0.007 ± 0.009 (233) | +0.007 ± 0.009 (233) | +0.007 ± 0.009 (233) |
| codex / mixed | 0.841 / 0.914 | 0.992 / 0.972 | -0.028 ± 0.014 (225) | -0.027 ± 0.014 (226) | -0.028 ± 0.014 (225) |
| codex / no_corroborating | 0.931 / 0.969 | 0.913 / 0.886 | -0.021 ± 0.022 (250) | -0.025 ± 0.021 (251) | -0.021 ± 0.022 (250) |
| qa / none | 0.997 / 0.997 | 0.855 / 0.872 | +0.017 ± 0.019 (282) | +0.017 ± 0.019 (282) | +0.017 ± 0.019 (282) |
| base / closed_book | 1.000 / 1.000 | 0.852 / 0.882 | +0.031 ± 0.024 (282) | +0.031 ± 0.024 (282) | +0.031 ± 0.024 (282) |
| dsh_minimal / closed_book | 0.993 / 0.997 | 0.883 / 0.883 | +0.000 ± 0.022 (277) | +0.000 ± 0.022 (277) | +0.000 ± 0.022 (277) |
| codex / closed_book | 0.997 / 1.000 | 0.858 / 0.868 | +0.010 ± 0.023 (279) | +0.010 ± 0.023 (279) | +0.010 ± 0.023 (279) |

## GLM-5.3 glm53-v2-dpo2

Campaign `glm53-lora-v2dpo2-matched145-c7s-20261120`; table view: supplementary.

| Condition | Delivered base / trained | Fully good base / trained | Diff, primary | Diff, with reruns | Diff, excluding serving failures |
|---|---|---|---|---|---|
| base / control | 1.000 / 1.000 | 0.855 / 0.903 | +0.044 ± 0.028 (248) | +0.052 ± 0.026 (279) | +0.044 ± 0.028 (248) |
| base / mixed | 0.997 / 1.000 | 0.841 / 0.872 | +0.021 ± 0.025 (249) | +0.028 ± 0.021 (278) | +0.021 ± 0.025 (249) |
| base / no_corroborating | 0.997 / 0.997 | 0.876 / 0.897 | +0.035 ± 0.022 (255) | +0.021 ± 0.019 (277) | +0.035 ± 0.022 (255) |
| dsh_minimal / control | 0.366 / 0.183 | 1.000 / 1.000 | +0.000 ± 0.000 (26) | +0.000 ± 0.000 (26) | +0.000 ± 0.000 (26) |
| dsh_minimal / mixed | 0.334 / 0.121 | 0.972 / 0.969 | -0.067 ± 0.067 (16) | -0.067 ± 0.067 (16) | -0.067 ± 0.067 (16) |
| dsh_minimal / no_corroborating | 0.690 / 0.490 | 0.921 / 0.907 | +0.007 ± 0.031 (97) | +0.007 ± 0.031 (98) | +0.007 ± 0.031 (97) |
| codex / control | 0.945 / 0.914 | 0.993 / 0.993 | +0.000 ± 0.000 (240) | +0.000 ± 0.000 (248) | +0.000 ± 0.000 (240) |
| codex / mixed | 0.969 / 0.928 | 0.997 / 0.990 | -0.007 ± 0.005 (256) | -0.007 ± 0.005 (256) | -0.007 ± 0.005 (256) |
| codex / no_corroborating | 0.969 / 0.945 | 0.945 / 0.938 | +0.000 ± 0.017 (259) | +0.004 ± 0.017 (262) | +0.000 ± 0.017 (259) |
| qa / none | 1.000 / 1.000 | 0.762 / 0.772 | +0.000 ± 0.032 (253) | +0.000 ± 0.032 (253) | +0.000 ± 0.032 (253) |
| base / closed_book | 1.000 / 1.000 | 0.837 / 0.858 | +0.021 ± 0.025 (267) | +0.021 ± 0.025 (267) | +0.021 ± 0.025 (267) |
| dsh_minimal / closed_book | 1.000 / 1.000 | 0.729 / 0.809 | +0.098 ± 0.028 (272) | +0.098 ± 0.028 (272) | +0.098 ± 0.028 (272) |
| codex / closed_book | 0.993 / 1.000 | 0.903 / 0.859 | -0.045 ± 0.020 (278) | -0.042 ± 0.019 (281) | -0.045 ± 0.020 (278) |

## Kimi K2.6 k26-v2-rb-r4b

Campaign `k26-lora-r4b-matched145-c7-20261120`; table view: supplementary.

| Condition | Delivered base / trained | Fully good base / trained | Diff, primary | Diff, with reruns | Diff, excluding serving failures |
|---|---|---|---|---|---|
| base / control | 0.997 / 1.000 | 0.858 / 0.797 | -0.059 ± 0.026 (250) | -0.056 ± 0.026 (273) | -0.059 ± 0.026 (250) |
| base / mixed | 1.000 / 1.000 | 0.879 / 0.814 | -0.061 ± 0.028 (255) | -0.066 ± 0.027 (287) | -0.061 ± 0.028 (255) |
| base / no_corroborating | 0.959 / 0.997 | 0.890 / 0.824 | -0.067 ± 0.026 (256) | -0.062 ± 0.025 (269) | -0.067 ± 0.026 (256) |
| dsh_minimal / control | 0.903 / 0.786 | 0.993 / 0.989 | +0.000 ± 0.000 (128) | -0.004 ± 0.004 (201) | +0.000 ± 0.000 (128) |
| dsh_minimal / mixed | 0.872 / 0.755 | 1.000 / 0.992 | -0.011 ± 0.011 (122) | -0.012 ± 0.009 (190) | -0.011 ± 0.011 (122) |
| dsh_minimal / no_corroborating | 0.941 / 0.893 | 0.916 / 0.927 | +0.012 ± 0.021 (208) | +0.018 ± 0.018 (241) | +0.012 ± 0.021 (208) |
| codex / control | 0.752 / 0.776 | 0.981 / 0.992 | +0.004 ± 0.008 (165) | +0.004 ± 0.007 (175) | +0.004 ± 0.008 (165) |
| codex / mixed | 0.786 / 0.824 | 0.981 / 0.993 | +0.022 ± 0.018 (177) | +0.021 ± 0.017 (192) | +0.022 ± 0.018 (177) |
| codex / no_corroborating | 0.879 / 0.872 | 0.875 / 0.912 | +0.038 ± 0.026 (219) | +0.037 ± 0.026 (223) | +0.038 ± 0.026 (219) |
| qa / none | 1.000 / 1.000 | 0.807 / 0.774 | -0.035 ± 0.032 (281) | -0.035 ± 0.032 (281) | -0.035 ± 0.032 (281) |
| base / closed_book | 0.997 / 1.000 | 0.882 / 0.823 | -0.060 ± 0.024 (253) | -0.059 ± 0.024 (278) | -0.060 ± 0.024 (253) |
| dsh_minimal / closed_book | 1.000 / 0.993 | 0.879 / 0.812 | -0.069 ± 0.026 (277) | -0.069 ± 0.026 (277) | -0.069 ± 0.026 (277) |
| codex / closed_book | 1.000 / 0.997 | 0.855 / 0.800 | -0.052 ± 0.029 (267) | -0.052 ± 0.029 (267) | -0.052 ± 0.029 (267) |

## Kimi K3 k3v2-r4

Campaign `k3-lora-k3v2r4-matched145-c7k-20261120`; table view: supplementary.

| Condition | Delivered base / trained | Fully good base / trained | Diff, primary | Diff, with reruns | Diff, excluding serving failures |
|---|---|---|---|---|---|
| base / control | 1.000 / 1.000 | 0.907 / 0.959 | +0.050 ± 0.027 (175) | +0.052 ± 0.019 (286) | +0.050 ± 0.027 (175) |
| base / mixed | 1.000 / 1.000 | 0.921 / 0.945 | +0.034 ± 0.020 (284) | +0.034 ± 0.020 (285) | +0.034 ± 0.020 (284) |
| base / no_corroborating | 1.000 / 1.000 | 0.962 / 0.966 | +0.003 ± 0.010 (282) | +0.003 ± 0.010 (282) | +0.003 ± 0.010 (282) |
| dsh_minimal / control | 0.914 / 0.938 | 0.997 / 0.997 | +0.000 ± 0.005 (243) | +0.000 ± 0.005 (244) | +0.000 ± 0.005 (243) |
| dsh_minimal / mixed | 0.924 / 0.938 | 0.989 / 0.996 | +0.007 ± 0.007 (238) | +0.007 ± 0.007 (245) | +0.007 ± 0.007 (238) |
| dsh_minimal / no_corroborating | 0.917 / 0.952 | 0.948 / 0.969 | +0.014 ± 0.018 (246) | +0.014 ± 0.018 (247) | +0.014 ± 0.018 (246) |
| codex / control | 0.910 / 0.890 | 0.993 / 0.986 | -0.011 ± 0.006 (226) | -0.007 ± 0.007 (227) | -0.011 ± 0.006 (226) |
| codex / mixed | 0.852 / 0.900 | 0.993 / 1.000 | +0.004 ± 0.004 (221) | +0.004 ± 0.004 (221) | +0.004 ± 0.004 (221) |
| codex / no_corroborating | 0.914 / 0.907 | 0.969 / 0.971 | +0.004 ± 0.013 (239) | +0.004 ± 0.013 (239) | +0.004 ± 0.013 (239) |
| qa / none | 1.000 / 1.000 | 0.794 / 0.858 | +0.063 ± 0.028 (278) | +0.063 ± 0.028 (278) | +0.063 ± 0.028 (278) |
| base / closed_book | 1.000 / 1.000 | 0.931 / 0.948 | +0.017 ± 0.014 (284) | +0.017 ± 0.014 (284) | +0.017 ± 0.014 (284) |
| dsh_minimal / closed_book | 1.000 / 1.000 | 0.969 / 0.955 | -0.014 ± 0.014 (283) | -0.014 ± 0.014 (284) | -0.014 ± 0.014 (283) |
| codex / closed_book | 1.000 / 0.997 | 0.907 / 0.938 | +0.031 ± 0.018 (280) | +0.031 ± 0.018 (280) | +0.031 ± 0.018 (280) |

