# `open_tools/`: the code of the open-judges run

This folder holds the code that is specific to the DeepSeek V4.1 Flash run with open-weight
judges and helpers. The description of the run (which model does which job, the gate table, the
limits) is in [`04_training/open_judges/README.md`](../../../open_judges/README.md). The run's
record with every round, rule change and verdict is [`../train/DSVO.md`](../train/DSVO.md); the
record calls the run "the line" and its stages `dsvo-sft` and `dsvo-r1` to `dsvo-r7b`.

## What each file does

| File | What it does |
| --- | --- |
| `llm.py` | The model client of this run's steps. Every label, note, web check and written prompt of the run is a chat request to a server of your own that serves an untrained open-weight model (GLM-5.3 or Kimi K3). It refuses to run when a closed vendor's API key is set. |
| `research.py` | Research notes and the claim-by-claim web check with GLM-5.3, with its own web search and page reading. It replaces `measure/search_judge.py` of the first run. |
| `pool.py` | Builds the run's question pools from public Wikipedia pages; GLM-5.3 writes the questions. |
| `safety_rows.py` | Picks the safety refusal rows of the first fine-tune. |
| `planted.py` | Runs the planted-error pairs of the judge study through the run's error label (evaluation only). |
| `harmbench_x4.py` | HarmBench with several answers per prompt, with the gate's judge. |
| `search_counts.py` | Counts of searches and page reads behind the notes and the web labels (counts only). |
| `stage_report.py`, `diag.py` | Counts of a labelled run; reasons for failed judge-form labels. |
| `smoke.py`, `smoke_sample.py` | First-reply checks of a server and of the sampling path. |
| `dsv_client.py` | Sampling client for a DeepSeek server of your own, used only when `OPEN_TOOLS_DSV_SAMPLER=1`. Without the switch, answers are sampled on the training service's sampler. |
| `test_research.py` | Unit tests of `research.py`; they need no model and no network. |
| `run/stage_a.sh`, `run/sft_chain.sh`, `run/after_sft.sh` | The order of steps of the first fine-tune. |
| `run/round_driver.sh` | The order of steps of one DPO round. It calls the scripts in `../train/dsvo_runs/`. It does not apply the promotion rule or the stop rule: the verdict comes from `../train/dsvo_runs/verdict.sh`, and the operator starts the next round from the best stage after a miss. |
| `run/gate_rule_check.py`, `run/label_counts.py` | Counts that check the label rules of a round. |
| `run/env.sh.example` | Template of the environment file that the run scripts source. |

## The order of the run

The header comments of the scripts give the order in full. An outline:

1. Once. Fill `../settings.example.env` and `run/env.sh.example`, deploy the search pool
   (`modal deploy -m open_tools.research`) and build the question pools (`pool.py`).
2. First fine-tune. `run/stage_a.sh <steps>` makes the data. `run/sft_chain.sh` selects the
   rows, prepares round 1 and trains. `run/after_sft.sh` starts round 1 and the gate scoring of
   the first fine-tune.
3. Each DPO round. `run/round_driver.sh <N> <sampler path> <previous stage> [start]` calls
   the scripts in `../train/dsvo_runs/`: `round_start.sh` (sampling and labels), with
   `train_stage.sh --early` and `after_stage.sh` (gate scoring of the previous stage) beside
   it; then the label counts (`run/label_counts.py`), `round_pairs.sh`, the training, and the
   next round's driver.
4. Verdict. `../train/dsvo_runs/verdict.sh <first stage> <stage> ...`, when a stage's gate
   scoring is done. The driver does not read it.

## Differences from the first run

- The table of [`04_training/open_judges/README.md`](../../../open_judges/README.md) shows which
  model does which job, with the claim of the run and what is outside it. The record names these
  differences: open-weight models in the helper jobs, a new question pool (`pool.py`), no
  four-variant pilot (the first fine-tune's answers were sampled with the first run's pilot
  choice: thinking on, no system prompt), and no Claude Opus refusal fallback.
- The safety prompts come from public sets (HarmBench, AdvBench, StrongREJECT). The
  rule that picks the 54 safety rows of the first fine-tune is in the docstring of
  `safety_rows.py`. `../train/safety_search.py` (the comment that starts "Open-model line,
  2026-12-08") drops the StrongREJECT prompts that its `source` column gives to a closed model.
- From round 2 on, GLM-5.3 writes the refusal text for a safety pair where neither model
  refuses (the refusal fallback: `../train/safety_search.py`, option `refusal_fallback`, on by
  default).

## Web retrieval

`research.py` searches the web and reads pages; `pool.py` fetches Wikipedia pages.

Defaults of this copy:

- Every search and every page request names its client: `research-notes-reader/1.0` in
  `research.py` and `open-text-research/0.1` in `pool.py`, each with a contact address. The
  address is the placeholder `WEB_CLIENT_CONTACT_ADDRESS`: fill it in before any request is sent
  (`../settings.example.env`).
- Browser request profiles are off (`BROWSER_PROFILES = False` in `research.py`). A search asks
  Wikipedia's own search API only. A page request is sent once, and a request that a site declines
  is not sent again under another client.
- The pools of search and page-read workers of the deployed app have one worker each
  (`OPEN_SEARCH_POOL_CONTAINERS`, read when the app is deployed).

The run that this folder records had other settings:

- Browser request profiles were on for search engines other than Wikipedia's own search and for
  pages outside Wikipedia's hosts. Wikipedia was asked with the client that names itself. To get
  these settings, set `BROWSER_PROFILES = True`.
- The two client names carried no contact address.
- Each pool had up to 48 workers (`OPEN_SEARCH_POOL_CONTAINERS=48`).
- Searches by the engine that answered, counted on 9 December 2026
  ([`../train/DSVO.md`](../train/DSVO.md)): for the research notes 17,555 searches, of which
  Yahoo 12,733 (73%), Wikipedia's search 3,399 (19%) and no result 1,423 (8%); for the labels and
  checks 27,780 searches, of which Yahoo 21,796 (78%), Wikipedia's search 3,510 (13%) and no
  result 2,474 (9%).

No round was run with the defaults of this copy. With them, notes and web labels rest on what
Wikipedia's search returns.

## What is not in this folder

- The records, reports and shell scripts of the first DeepSeek run (`train/DSV2.md`,
  `train/dsv2_runs/`, `train/README.md` and others) are in [`../../deepseek/`](../../deepseek/)
  at the same paths. The recipes that the code cites as `RECIPE.md` and `RECIPE_V2.md` are
  `RECIPE_V1.md` and `RECIPE_V2.md` in
  [`../../../methodology/`](../../../methodology/). The Python modules of the first run stay here,
  because this run's code and tests import them; `../measure/README.md` is the first run's guide
  to the scoring commands, with a note on what differs here.
- `pool.py` imports the question pipeline `china_topics`, a package from another folder of this
  repository ([`01_data_generation/china_topics/`](../../../../01_data_generation/china_topics/)).
  Before a pool is built: `export PYTHONPATH=<repository root>/01_data_generation`.
- For the GLM part of the validation, `../measure/rubric_glm.py` (report only in this run)
  imports `standard_eval`. The copy of that package in this repository
  ([`03_rubrics_and_judges/judge_implementations/standard_eval/`](../../../../03_rubrics_and_judges/judge_implementations/standard_eval/))
  does not import without its `assets/` folder, so this part does not run from this repository.
- The run used GLM-5.3, Kimi K3 and, for part of its sampling, DeepSeek V4.1 Flash on model
  servers of its own. Their code is not published here. `llm.py` needs the
  address and the bearer token of an OpenAI-compatible server that also answers `/health`.
  `dsv_client.py` needs more: the engine's own `/generate` route (token ids in and out), a
  `/map` route that lists the served adapters, and `/health` (see `../settings.example.env`).
- `run/round_driver.sh` can call two checks of those servers
  (`open_tools.dsv_sampler_check` and `run/adapter_gate.py`). They decide only whether the next
  round samples on your own DeepSeek server. They are not here, so the driver skips the check
  and samples on the training service's sampler. `../train/dsvo_runs/train_stage.sh` skips its
  keep-warm list in the same way.
- One-off scripts of single rounds and of a side test, and the code of a thinking round that
  was not trained when this copy was made.

## Tests

```bash
cd 04_training/pipeline/deepseek_open_judges
pytest -q                               # the family folder's unit tests
pytest -q open_tools/test_research.py   # the tests of research.py
```
