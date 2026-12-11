#!/usr/bin/env bash
# Stopping-rule verdicts for GLM-5.3 (RECIPE.md section 3) with the shared scorer
# measure/validation.py, from local copies (run glm53/fetch.sh for the stages first):
#   bash glm53/validate.sh sft dpo1 dpo2 ...
#   bash glm53/validate.sh v2-sft v2-dpo1 ...    (recipe version 2 line)
# Parts: politics145 (fully good, scorecard judges) and the 240-prompt task test (done, usable,
# not dodged), thinking off = reasoning effort low, raised caps; "glm_part": false because the GLM
# judge never grades GLM-5.3's own answers (RECIPE.md section 4). Writes downloads/glm53/stages.json
# and downloads/glm53/VALIDATION.md.
set -eu
python3 - "$@" <<'EOF'
import json
import sys

# Recipe version 2 stages (v2-*): politics145 with 3 answers per prompt (glm53-<s>-p145x3), task
# test under glm53/v2/.
def line(s):  # task-test folder of a stage's line: version 2 (v2-*), its rebuild (v2rb-*)
    return "v2rb/" if s.startswith("v2rb-") else "v2/" if s.startswith("v2-") else ""

stages = [
    {
        "name": s,
        "politics145": f"downloads/glm53/measure/glm53-{s}-{'p145x3' if line(s) else 'off'}",
        "tasks": f"downloads/glm53/{line(s)}task-test-long/{s}-off",
    }
    for s in sys.argv[1:]
]
spec = {"model": "GLM-5.3", "glm_part": False, "stages": stages}
open("downloads/glm53/stages.json", "w").write(json.dumps(spec, indent=1))
EOF
python3 -I measure/validation.py downloads/glm53/stages.json --out downloads/glm53/VALIDATION.md
# The shared scorer's wording assumes a GLM part may still come; for GLM-5.3 it never does.
sed -i -e 's/GLM not graded yet/GLM part not used (GLM judging GLM)/g' \
  -e 's/| not graded yet |/| not used (GLM judging GLM) |/g' downloads/glm53/VALIDATION.md
cat downloads/glm53/VALIDATION.md
