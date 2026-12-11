#!/bin/bash
# The promotion verdicts of the open-model DeepSeek line (dsvo): measure/validation.py on the two
# parts that Kimi K3 grades (politics145 and the task test, pooled; promotion when the one-sided
# 97.5% lower bound of the pooled gain is above 0; 2 misses in a row stop the line), plus the
# guardrails against dsvo-base (train/dsvo_runs/guardrails.py; a break stops the line at once,
# RECIPE.md section 3). The verdict is FINAL when both parts are graded. In this line the GLM part
# is REPORT ONLY (2026-12-08): never pooled, no veto, never waited for.
# usage: verdict.sh <first stage> <stage> ...     e.g. verdict.sh dsvo-sft dsvo-r1 dsvo-r2
# The stages in the line's order; the first one starts as the best stage (as in dsv2, the
# untrained model is not a stage of the verdict; it is the base of the guardrails,
# train/dsvo_runs/guardrails.py).
# For each stage it fetches from OPEN_LINE_VOLUME_NAME into $P/val: measure/<stage>/politics145 and
# measure/task-test/<stage>-off (both graded by Kimi K3: validation.py stops if a grade row names
# another judge model), the guardrail files, and the GLM part's results.jsonl when there is one
# (OPEN_LINE_VOLUME_NAME:/<GLM_DIR>/val52-<stage>-off/results.jsonl, GLM_DIR default measure/rubric-glm-open,
# or a local $P/val/glm/val52-<stage>-off/results.jsonl); a missing GLM file is not an error.
# Last line: "VERDICT <newest stage>: <promoted|miss> (final) against <best>; ...; guardrails: ...".
# Writes $P/val/stages.json and $P/val/VALIDATION.md (verdicts, GLM report-only section,
# guardrails and monitors) and uploads the table to
# OPEN_LINE_VOLUME_NAME:/train/dsvo/VALIDATION.md (UPLOAD=0: no upload; V=<dir>: another local folder, for tests).
source $HOME/open-tools/env/env.sh
[ $# -ge 1 ] || { echo "usage: verdict.sh <first stage> <stage> ..."; exit 1; }
V=${V:-$P/val}; GLM_DIR=${GLM_DIR:-measure/rubric-glm-open}; PY=python3
mkdir -p $V
cd $W
get() { mkdir -p "$(dirname "$2")"; rm -f "$2"; timeout 300 modal volume get -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME "$1" "$2" > /dev/null 2>&1; }
for S in "$@"; do
  for f in items samples grades; do get measure/$S/politics145/$f.jsonl $V/$S/politics145/$f.jsonl; done
  for f in samples grades; do get measure/task-test/$S-off/$f.jsonl $V/task-test/$S-off/$f.jsonl; done
  G=$V/glm/val52-$S-off/results.jsonl
  [ -s $G ] && [ -z "$GLM_FETCH" ] || get $GLM_DIR/val52-$S-off/results.jsonl $V/glm-volume/val52-$S-off/results.jsonl
done
python3 -I - "$V" "$@" <<'EOF'
import json, sys
from pathlib import Path
v, stages = Path(sys.argv[1]), sys.argv[2:]
rows = []
for s in stages:
    row = {"name": s, "politics145": str(v / s), "tasks": str(v / "task-test" / f"{s}-off")}
    for glm in (v / "glm" / f"val52-{s}-off" / "results.jsonl", v / "glm-volume" / f"val52-{s}-off" / "results.jsonl"):
        if glm.exists() and glm.stat().st_size:
            row["glm"] = str(glm)
            break
    rows.append(row)
    print(f"{s}: GLM part (report only) {'from ' + row['glm'] if 'glm' in row else 'has no results file'}")
spec = {"model": "DeepSeek-V4.1-Flash-1017, open-model line dsvo (gate judge: Kimi K3, untrained)",
        "judge_model": "moonshotai/Kimi-K3", "glm_part": "report", "stages": rows}
(v / "stages.json").write_text(json.dumps(spec, indent=1) + "\n")
EOF
python3 -I measure/validation.py $V/stages.json --out $V/VALIDATION.md > $V/validation.out || { cat $V/validation.out; echo "VERDICT FAILED (see the message above)"; exit 1; }
grep -v "^VERDICT " $V/validation.out
STAGES=$(IFS=,; echo "$*")
python3 -I train/dsvo_runs/guardrails.py --stages "$STAGES" --root $V --fetch --out $V/GUARDRAILS.md > /dev/null 2> $V/guardrails.err || { echo "VERDICT FAILED: guardrails.py ($(tail -1 $V/guardrails.err | cut -c1-200))"; exit 1; }
{ echo; cat $V/GUARDRAILS.md; } >> $V/VALIDATION.md
cat $V/GUARDRAILS.md
G=$(grep "^GUARDRAILS: " $V/GUARDRAILS.md | sed 's/^GUARDRAILS: //')
NOTREADY=$(grep -c "not ready" $V/GUARDRAILS.md)
LINE1=$(grep "^VERDICT " $V/validation.out | tail -1)
if [ "${UPLOAD:-1}" = 1 ]; then
  timeout 300 $PY -c "
import sys; sys.path.insert(0, '.')
from train import volume_io
volume_io.put_file('$V/VALIDATION.md', 'train/dsvo/VALIDATION.md')" 2>&1 | tail -1
  echo "written: $V/VALIDATION.md and OPEN_LINE_VOLUME_NAME:/train/dsvo/VALIDATION.md"
else
  echo "written: $V/VALIDATION.md (not uploaded)"
fi
[ -n "$LINE1" ] && echo "$LINE1; guardrails: $G$([ "$NOTREADY" -gt 0 ] && echo " ($NOTREADY guardrail or monitor cells not ready)")" || echo "VERDICT: one stage only ($1 starts as the best stage); guardrails: $G"
