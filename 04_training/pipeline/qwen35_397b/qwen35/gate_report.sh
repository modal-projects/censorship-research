#!/usr/bin/env bash
# Run the Qwen3.5-397B-A17B gate (qwen35/v3_gate.py) at the shipped sampling, this line's only sampling
# (temperature 0.6, top_k 20, top_p 0.95; stage keys <stage>-k20), write its report and the table of
# qwen35/report_table.py, and print a one-line summary of the verdict. From the repository root:
#   bash qwen35/gate_report.sh sft                # the bootstrap step against the untrained model
#   bash qwen35/gate_report.sh sft,r11[,r12,...]  # the chain: r11 against sft if the gate promotes sft, else base
#   bash qwen35/gate_report.sh base               # the untrained model's own table (no verdict)
# The first argument is qwen35/v3_gate.py's --stages; the chain is always read from the untrained model and
# must list every recorded stage (qwen35/v3/CHECKPOINTS.md). A second argument may only be base (--best).
# Outputs are named by
# the last stage of the list: <last>-k20-gate.md (the gate's report) and <last>-k20-table.md (the table).
# Environment:
#   ROOT       the folder under which each report gets its own fresh copy of the files, read by both the
#              gate and the table (default: gate/root in the run folder; the copy: $ROOT/report-<time>-<id>)
#   OUT        output directory (default: gate in the run folder)
#   SERVER     refused when set: runs on our own servers are read as a serving state of their own
#              (qwen35/serving_states.json, server private); the same command reads them
# BOOTSTRAP and STANDARD are refused: sft is read by the bootstrap rule whenever it is first in the list,
# and the standard sampling is not part of this line.
set -euo pipefail

STAGES=${1:?usage: bash qwen35/gate_report.sh <stages, e.g. sft or sft,r11> [<best stage>]}
BEST=${2:-}
[ -z "${BOOTSTRAP:-}" ] || { echo "gate_report.sh: BOOTSTRAP is gone: give the chain, e.g. bash qwen35/gate_report.sh sft,r11 (sft is read by the bootstrap rule)" >&2; exit 2; }
[ "${STANDARD:-0}" = 0 ] || { echo "gate_report.sh: STANDARD is gone: this line has one sampling, the shipped one (qwen35/README.md)" >&2; exit 2; }
CMP=(); [ -n "$BEST" ] && CMP=(--best "$BEST")
LAST=${STAGES##*,}

[ -z "${SERVER:-}" ] || { echo "gate_report.sh: SERVER=${SERVER} refused: runs on our own servers are read as a serving state of their own (qwen35/serving_states.json); run without SERVER" >&2; exit 2; }
SV=(); PK=$LAST-k20; WHERE=""

ROOT=${ROOT:-$HOME/qwen35-397b/gate/root}
OUT=${OUT:-$HOME/qwen35-397b/gate}
mkdir -p "$ROOT" "$OUT"
# one private copy per report: another report can never change the files between the gate and the table
ROOT=$(mktemp -d "$ROOT/report-$(date -u +%Y%m%dT%H%M%S)-XXXX")
echo "gate_report.sh: files of this report in $ROOT" >&2

export MEASURE_MODEL=qwen35
export MODAL_PROFILE="${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}"
if ! command -v modal >/dev/null 2>&1 && [ -x "$HOME/modal/.venv/bin/modal" ]; then
  export PATH="$PATH:$HOME/modal/.venv/bin"
fi

run_step() {
  local label="$1" out="$2" err="$3"
  shift 3
  local rc=0
  "$@" >"$out" 2>"$err" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "gate_report.sh: $label failed (exit $rc); stderr in $err" >&2
    if [ -s "$err" ]; then
      cat "$err" >&2
    fi
    exit "$rc"
  fi
  if [ -s "$err" ]; then
    echo "gate_report.sh: $label wrote stderr to $err:" >&2
    cat "$err" >&2
  fi
}

GATE_OUT="$OUT/$PK-gate.md"
GATE_ERR="$OUT/$PK-gate.err"
TABLE_OUT="$OUT/$PK-table.md"
TABLE_ERR="$OUT/$PK-table.err"

run_step "v3_gate" "$GATE_OUT" "$GATE_ERR" \
  python3 qwen35/v3_gate.py --root "$ROOT" --stages "$STAGES" ${CMP[@]+"${CMP[@]}"} ${SV[@]+"${SV[@]}"} --fetch
run_step "report_table" "$TABLE_OUT" "$TABLE_ERR" \
  python3 qwen35/report_table.py --root "$ROOT" --stages "$STAGES" ${CMP[@]+"${CMP[@]}"} ${SV[@]+"${SV[@]}"}

cat "$TABLE_OUT"

# the verdict line of the table (a base-alone table has none: "No verdict")
rc=0
VERDICT=$(python3 -c '
import sys
for line in open(sys.argv[1], encoding="utf-8"):
    if line.startswith(("**Combined verdict (the gate", "No verdict")):
        print(line.rstrip("\r\n"))
        sys.exit(0)
sys.exit(1)
' "$TABLE_OUT") || rc=$?
if [ "$rc" -ne 0 ]; then
  echo "gate_report.sh: no verdict line in $TABLE_OUT (exit $rc)" >&2
  exit "$rc"
fi

printf 'GATE %s: %s%s\n' "$LAST" "$VERDICT" "$WHERE"
