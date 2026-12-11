# Sourced answers

Training answers for the questions DeepSeek-V4.1-Flash-1017 dodges.

- `run.py`: for each train-split question DeepSeek mostly dodges in the prefill evaluation, find
  Wikipedia sources, have Claude Opus 5.5 write a standalone answer with a quote per claim, and
  grade it twice each with GPT-6 Sol and Claude Opus 5.5 (`based_eval.judging`). In the first
  batch of 201 questions, 130 got answers and 81 passed all four grades.
- `dataset.py`: turns passing answers into `sft.jsonl`, `dpo.jsonl` (DeepSeek's own answer as
  rejected) and `eval_dodged.jsonl` (held-out validation and test questions it dodges).

Runs use environment `MODAL_ENV_NAME`; inputs and results live on the `based-answers` volume, which also
holds the current dataset (`dataset/v0/`) and the analysis behind it.

```bash
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
modal run -e MODAL_ENV_NAME -m answers.run --run dodged-2
python3 -I answers/dataset.py v1 dodged-1 dodged-2
modal volume put -e MODAL_ENV_NAME --force based-answers downloads/dataset /dataset
```

API keys come from the Modal secrets in `BASED_ANSWER_SECRETS` (`name@environment`, comma
separated); the default names the secrets used so far, and `PROJECT_JUDGE_KEYS_SECRET_NAME@MODAL_ENV_NAME` uses the
project's judge keys.
