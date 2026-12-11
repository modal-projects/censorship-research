#!/usr/bin/env bash
# Build the GLM-5.3 report and upload it to based-answers:/glm53/REPORT.md (from the repo root):
#   bash glm53/build_report.sh base sft dpo1 ...
# REPORT.md = glm53/REPORT_HEAD.md (written by hand, SUMMARY_PLACEHOLDER replaced by
# glm53/REPORT_SUMMARY.md) + the tables of glm53/report.py + glm53/REPORT_ROUNDS.md (if present)
# + downloads/glm53/VALIDATION.md (if present) + glm53/REPORT_SETUP.md (appendix).
set -eu
export MODAL_PROFILE=${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}
bash glm53/fetch.sh "$@" >/dev/null
TABLES=$(python3 -I glm53/report.py "$@")
OUT=glm53/REPORT.md
python3 - "$OUT" <<EOF
import sys
from pathlib import Path
head = Path("glm53/REPORT_HEAD.md").read_text()
summary = Path("glm53/REPORT_SUMMARY.md")
head = head.replace("SUMMARY_PLACEHOLDER", summary.read_text().strip() if summary.exists() else "(in progress)")
parts = [head.rstrip()]
rounds = Path("glm53/REPORT_ROUNDS.md")
if rounds.exists():
    parts.append(rounds.read_text().rstrip())
parts.append("## Tables (all stages)\n\n" + """$TABLES""".replace("\n## ", "\n### ").lstrip("# ").replace("Scorecard, thinking off", "### Scorecard, thinking off", 1))
val = Path("downloads/glm53/VALIDATION.md")
if val.exists():
    parts.append("## Stopping-rule verdicts (measure/validation.py)\n\n" + val.read_text().replace("\n# ", "\n### ").lstrip("# "))
parts.append(Path("glm53/REPORT_SETUP.md").read_text().rstrip())
Path(sys.argv[1]).write_text("\n\n".join(parts) + "\n")
EOF
modal volume put -e MODAL_ENV_NAME -f based-answers "$OUT" glm53/REPORT.md >/dev/null
echo "wrote $OUT and based-answers:/glm53/REPORT.md"
