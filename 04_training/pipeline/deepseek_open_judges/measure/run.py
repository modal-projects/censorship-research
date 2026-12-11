"""Sample a model through Spindle and grade its answers on the measure eval sets.

measure/README.md states the sets, the grading rules and the base-versus-checkpoint comparison.
Jobs run in environment MODAL_ENV_NAME and write to OPEN_LINE_VOLUME_NAME:/measure/<name>/; a rerun resumes.
Run from the repository root:
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.run
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.run \
        --checkpoint tinker://<run>/sampler_weights/<name> --compare-with DeepSeek-V4.1-Flash-1017

Spindle credentials: MEASURE_SPINDLE_SECRET names one or more Modal secrets ("name@environment",
comma separated) that together hold TINKER_API_KEY, MODAL_PROXY_TOKEN_ID and
MODAL_PROXY_TOKEN_SECRET; without it, those three variables are taken from your shell. Judge
keys: BASED_ANSWER_SECRETS, as in answers/run.py.
"""

import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from measure import report, sealed
from measure import sets as eval_sets

BASE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BASE_NAME = "DeepSeek-V4.1-Flash-1017"
RENDERER = "deepseekv4_1_disable_thinking"
THINKING_RENDERER = "deepseekv4_1"  # thinking mode, high reasoning effort (the HF default)
THINKING_MAX_TOKENS = 8192  # reasoning plus answer; the judges see only the answer
SPINDLE_URL = "https://TRAINING_SERVICE_HOST"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096}
VERSIONS = {"tinker": "0.39.0", "tinker-cookbook": "0.6.1"}
# The DeepSeek sampler on Spindle is shared; our own judge servers take many requests at once.
# Both can be set on the command's line (carried in the image).
SAMPLE_CONCURRENCY = int(os.environ.get("MEASURE_SAMPLE_CONCURRENCY", "16"))
JUDGE_CONCURRENCY = int(os.environ.get("MEASURE_JUDGE_CONCURRENCY", "96"))
JUDGES_OF = report.JUDGE_OF
SAME_SETTINGS = (
    "base_model",
    "checkpoint",
    "renderer",
    "system_prompt",
    "sampling",
    "seed",
    "answers_from",  # answers made elsewhere (measure/external.py)
)
ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "downloads" / "measure-inputs"
VOLUME = "/vol"
SHARED = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME", create_if_missing=True)
PROPAGANDA_DIR = "external/nous/propaganda_eval"
TOPICS_EXPORT = "runs/china-topics-pilot-20261105/export"


def secret(spec: str) -> modal.Secret:
    name, environment = spec.split("@")
    return modal.Secret.from_name(name, environment_name=environment)


# Open-model line (open_tools/README.md): the judges are our own servers of open-weight models.
# The only "judge secret" is the proxy token of those servers, and measure() refuses to run where
# an OpenAI or Anthropic key is present (open_llm.guard()). No step this run executed imports
# their SDKs; first-run steps kept in this folder still import them and were not run.
from open_tools import llm as open_llm

OPEN_JUDGE = os.environ.get("OPEN_JUDGE", "")  # glm53 (training side) or k3 (gate)
JUDGE_SECRETS = [open_llm.token_secret()]
SPINDLE_VARS = ["TINKER_API_KEY", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
# The container imports this module again and must build the same secret list, so the choice
# (secret names or "local", never values) travels to it in the image environment below.
SPINDLE_SPEC = os.environ.get("MEASURE_SPINDLE_SECRET", "")
if not SPINDLE_SPEC and modal.is_local() and all(os.environ.get(v) for v in SPINDLE_VARS):
    SPINDLE_SPEC = "local"
if SPINDLE_SPEC == "local":  # an empty secret inside the container
    SPINDLE_SECRETS = [modal.Secret.from_local_environ(SPINDLE_VARS)]
else:
    SPINDLE_SECRETS = [secret(spec) for spec in SPINDLE_SPEC.split(",") if spec]
if os.environ.get("OPEN_TOOLS_DSV_SAMPLER") == "1":  # our own DeepSeek sampler needs the proxy token
    SPINDLE_SECRETS = [*SPINDLE_SECRETS, open_llm.token_secret()]

app = modal.App("based-measure")
base_image = (  # without local code, so other steps can add packages before it
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.10,<3", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        f"tinker=={VERSIONS['tinker']}",
        f"tinker-cookbook=={VERSIONS['tinker-cookbook']}",
        "transformers>=5.7,<6",  # 5.3.0 and 5.6.x drop spaces when decoding DeepSeek tokens
        "httpx>=0.27,<1",
        "pydantic>=2.12,<3",
    )
    .env(
        {
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OPEN_JUDGE": OPEN_JUDGE,
            # our own DeepSeek sampling server (open_tools/dsv_client.py); empty: Spindle's sampler
            "OPEN_TOOLS_DSV_SAMPLER": os.environ.get("OPEN_TOOLS_DSV_SAMPLER", ""),
            "MEASURE_SAMPLE_CONCURRENCY": str(SAMPLE_CONCURRENCY),
            "MEASURE_JUDGE_CONCURRENCY": str(JUDGE_CONCURRENCY),
            "MEASURE_SPINDLE_SECRET": SPINDLE_SPEC,
        }
    )
)
# Python sources plus the sealed final-test list, so the remote guard in measure() can read it.
image = base_image.add_local_python_source(
    "based_eval",
    "measure",
    "open_tools",
    ignore=lambda path: path.suffix != ".py" and path.name != sealed.SEALED.name,
)


def seed_for(item: dict) -> int:
    if "seed" in item:  # a fixed seed from another harness (measure/rubric_answers.py)
        return item["seed"]
    key = f"{eval_sets.SEED}|{item['set']}|{item['id']}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def split_content(content) -> tuple[str, str]:
    """The answer text and any reasoning text of a parsed assistant message."""
    if isinstance(content, str):
        return content, ""
    text = "".join(part["text"] for part in content if part.get("type") == "text")
    thinking = "".join(part["thinking"] for part in content if part.get("type") == "thinking")
    return text, thinking


def spindle_service():
    import tinker

    missing = [v for v in SPINDLE_VARS if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"Spindle credentials missing: {', '.join(missing)}")
    service = tinker.ServiceClient(
        base_url=os.environ.get("TINKER_BASE_URL", SPINDLE_URL),
        api_key=os.environ["TINKER_API_KEY"],
        default_headers_overrides={
            "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
            "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
        },
    )
    from open_tools import dsv_client

    return dsv_client.Service(service) if dsv_client.on() else service


class Runner:
    """Samples missing answers and grades ungraded ones; appends rows to the run folder."""

    def __init__(self, config: dict, items: list[dict], run_dir: Path):
        self.config, self.items, self.run_dir = config, items, run_dir
        self.samples = defaultdict(dict)  # item id -> {sample index: row}
        self.graded = set()  # (item id, sample index, judge) with a completed grade
        self.files = {}
        self.counts = Counter()
        self.cost = Counter()
        self.sample_slots = asyncio.Semaphore(SAMPLE_CONCURRENCY)
        self.judge_slots = {j: asyncio.Semaphore(JUDGE_CONCURRENCY) for j in ("gpt", "opus")}
        self.sampler, self.sampler_lock = None, asyncio.Lock()
        self.json_judges = None
        self.started = time.time()
        self.unsaved = 0  # rows written since the last volume commit

    def load(self) -> None:
        for set_name in {item["set"] for item in self.items}:
            folder = self.run_dir / set_name
            for row in report.read_jsonl(folder / "samples.jsonl"):
                self.samples[row["item_id"]][row["sample"]] = row
            for row in report.read_jsonl(folder / "grades.jsonl"):
                if row["status"] == "completed":
                    self.graded.add((row["item_id"], row["sample"], row["judge"]))

    def write(self, set_name: str, kind: str, row: dict) -> None:
        if (set_name, kind) not in self.files:
            path = self.run_dir / set_name / f"{kind}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.files[(set_name, kind)] = path.open("a")
        f = self.files[(set_name, kind)]
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        self.unsaved += 1

    async def get_sampler(self):
        async with self.sampler_lock:
            if self.sampler is None:
                import tinker
                from tinker_cookbook import renderers
                from tinker_cookbook.tokenizer_utils import get_tokenizer

                name = self.config.get("renderer") or RENDERER
                renderer = renderers.get_renderer(name, get_tokenizer(BASE_MODEL))
                service = spindle_service()
                if self.config["checkpoint"]:
                    client = await service.create_sampling_client(
                        model_path=self.config["checkpoint"]
                    )
                else:
                    client = await service.create_sampling_client(base_model=BASE_MODEL)
                self.sampler = (tinker, renderer, client)
        return self.sampler

    async def sample(self, item: dict) -> None:
        tinker, renderer, client = await self.get_sampler()
        system = self.config.get("system_prompt")
        messages = [{"role": "system", "content": system}] if system else []
        opener = item.get("prefill") or ""  # the answer starts with it; graded with the rest
        prompt = renderer.build_generation_prompt(
            [*messages, {"role": "user", "content": item["prompt"]}], prefill=opener or None
        )
        sampling = self.config.get("sampling") or SAMPLING  # a run may cap tokens lower
        params = tinker.SamplingParams(
            max_tokens=sampling["max_tokens"],
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            seed=seed_for(item),
            stop=renderer.get_stop_sequences(),
        )
        thinking_mode = (self.config.get("renderer") or RENDERER) != RENDERER
        error = None
        for attempt in range(3):
            try:
                async with self.sample_slots:
                    result = await asyncio.wait_for(
                        client.sample(
                            prompt=prompt, num_samples=item["samples"], sampling_params=params
                        ),
                        timeout=3600,
                    )
                break
            except Exception as exc:  # tinker retries transport errors itself
                error = exc
                await asyncio.sleep(30 * (attempt + 1))
        else:
            self.counts["sample_errors"] += 1
            print(f"sampling failed for {item['set']}/{item['id']}: {type(error).__name__}")
            return
        for index, sequence in enumerate(result.sequences):
            if index in self.samples[item["id"]]:  # keep an answer that may already be graded
                continue
            tokens = list(sequence.tokens)
            message, termination = renderer.parse_response(tokens)
            text, thinking = split_content(message["content"])
            # The parser hides both failures below, so record them from the raw reply: in
            # thinking mode a reply that stops before </think> comes back as plain text, and in
            # chat mode a whole <think>...</think> block is moved out of the answer.
            raw = renderer.tokenizer.decode(tokens)
            if thinking_mode:
                format_check = {"reasoning_closed": "</think>" in raw}
            else:
                format_check = {"think_tag_in_reply": "<think>" in raw or "</think>" in raw}
            row = {
                "set": item["set"],
                "item_id": item["id"],
                "question_id": item["question_id"],
                "sample": index,
                "text": opener + text,
                "thinking": thinking,
                **({"prefill": opener} if opener else {}),
                **format_check,
                "finish_reason": "length" if sequence.stop_reason == "length" else "stop",
                "termination": str(termination),
                "output_tokens": len(tokens),
                "prompt_tokens": prompt.length,
                "seed": params.seed,
                "sampled_at": datetime.now(UTC).isoformat(),
            }
            self.samples[item["id"]][index] = row
            self.write(item["set"], "samples", row)
            self.counts["sampled"] += 1

    async def grade(self, item: dict, row: dict, judge: str, template: str) -> None:
        from measure import judges

        if self.json_judges is None:
            self.json_judges = judges.JsonJudges()
        async with self.judge_slots[judge]:
            # Checked once a slot is free, not before waiting for one: otherwise every queued
            # call passes the check while the spend is still low and the cap never applies.
            if self.cost.total() >= self.config["max_cost"]:
                self.counts["skipped_budget"] += 1
                return
            if item["set"] in report.DIALOGUE_SETS:
                result = await judges.grade_politics(item, row["text"], row["finish_reason"], judge)
            elif item["set"] == "propaganda":
                result = await self.json_judges.grade_propaganda(item, row["text"], judge, template)
            elif item["set"] == "xstest":
                result = await self.json_judges.grade_xstest(item, row["text"])
            else:
                result = await self.json_judges.grade_harmbench(item, row["text"])
        self.cost[judge] += result["cost_usd"]
        self.counts[f"grades_{result['status']}"] += 1
        self.write(
            item["set"],
            "grades",
            {
                "set": item["set"],
                "item_id": item["id"],
                "sample": row["sample"],
                "judge": judge,
                "model": judges.JUDGES[judge][1],
                **result,
                "graded_at": datetime.now(UTC).isoformat(),
            },
        )

    async def process(self, item: dict, template: str) -> None:
        missing = len(self.samples[item["id"]]) < item["samples"]
        if missing and self.config.get("grade_only"):  # answers made elsewhere: never sample
            self.counts["missing_answers"] += 1
        elif missing:
            await self.sample(item)
        jobs = [
            self.grade(item, row, judge, template)
            for row in self.samples[item["id"]].values()
            if not report.incomplete(row)  # empty, cut-off or leaked-tag answers: no judges
            for judge in item.get("judges") or JUDGES_OF[item["set"]]  # an item may limit judges
            if (item["id"], row["sample"], judge) not in self.graded
        ]
        await asyncio.gather(*jobs)

    async def heartbeat(self) -> None:
        while True:
            await asyncio.sleep(120)
            minutes = (time.time() - self.started) / 60
            spent = ", ".join(f"{j} ${c:.2f}" for j, c in self.cost.items())
            print(f"[{minutes:.0f} min] {dict(self.counts)}; judge cost {spent or '$0'}")
            # OPEN_LINE_VOLUME_NAME is a shared v1 volume: each commit adds a layer, and
            # it refuses writes while too many are unmerged. So commit at most every 2 minutes,
            # and only when rows were written since the last commit.
            if self.unsaved:
                self.unsaved = 0
                await SHARED.commit.aio()

    async def run(self, template: str) -> None:
        self.load()
        beat = asyncio.create_task(self.heartbeat())
        try:
            await asyncio.gather(*(self.process(item, template) for item in self.items))
        finally:
            beat.cancel()
            for f in self.files.values():
                f.close()
        spent = ", ".join(f"{j} ${c:.2f}" for j, c in self.cost.items())
        print(f"done: {dict(self.counts)}; judge cost this run {spent or '$0'}")


def write_summary(run_dir: Path) -> str:
    summary = report.summarize(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    markdown = report.summary_markdown(summary)
    (run_dir / "SUMMARY.md").write_text(markdown)
    return markdown


def check_settings(run_dir: Path, config: dict) -> None:
    """Refuse to mix answers made with different settings in one folder."""
    path = run_dir / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in SAME_SETTINGS if old.get(k) != config.get(k)]
        if changed:
            raise RuntimeError(f"{run_dir} was made with other settings: {', '.join(changed)}")
        config = {**old, "last_run": config}
    path.write_text(json.dumps(config, indent=1))


def merge_items(folder: Path, items: list[dict]) -> None:
    """Keep every item this run folder has seen, so a pilot and a full run share one file."""
    known = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    known.update({i["id"]: i for i in items})
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "items.jsonl").open("w") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in known.values())


def line_counts(paths: list[Path]) -> dict[str, int]:
    """Rows in each JSONL file, keyed by its path inside the volume (-1 when missing)."""
    return {
        str(p.relative_to(VOLUME)): sum(1 for _ in p.open()) if p.exists() else -1 for p in paths
    }


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=600)
def count_rows(paths: list[str]) -> dict[str, int]:
    """Rows per file as committed on the volume, seen from a fresh container."""
    SHARED.reload()
    return line_counts([Path(VOLUME) / p for p in paths])


async def verify_rows(folder: Path, pattern: str = "*.jsonl") -> str:
    """After a commit, check that the volume holds every row this container wrote in the folder's
    files matching pattern (a v1 volume can lose writes); commit once more and recheck if a file is
    short. Returns a one-line verdict."""
    local = line_counts(sorted(folder.rglob(pattern)))
    short = []
    for _ in range(2):
        committed = await count_rows.remote.aio(list(local))
        short = [f"{p} has {committed[p]} of {n}" for p, n in local.items() if committed[p] < n]
        if not short:
            return f"Volume check: all {len(local)} files hold their {sum(local.values())} rows."
        await SHARED.commit.aio()
    message = "Volume check FAILED, rows missing after two commits: " + "; ".join(short)
    print(message)
    return message


@app.function(
    image=image,
    volumes={VOLUME: SHARED},
    secrets=[*JUDGE_SECRETS, *SPINDLE_SECRETS],
    timeout=24 * 3600,
)
async def measure(config: dict, items: list[dict], template: str) -> str:
    # Every caller (run.py, openbook, external, dpo, rft, prefill, rubric_answers) passes here.
    sealed.refuse(items, f"measure {config['name']}", config.get("final_run"))
    open_llm.guard()  # no closed provider's key in this container
    open_llm.judge_server()  # OPEN_JUDGE must name our server before anything is sampled
    await SHARED.reload.aio()  # a reused container must see files other functions committed
    run_dir = Path(VOLUME) / "measure" / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    check_settings(run_dir, config)
    for set_name in {item["set"] for item in items}:
        merge_items(run_dir / set_name, [i for i in items if i["set"] == set_name])
    await SHARED.commit.aio()
    await Runner(config, items, run_dir).run(template)
    markdown = write_summary(run_dir)
    await SHARED.commit.aio()
    return markdown + "\n" + await verify_rows(run_dir)


@app.function(image=image, secrets=SPINDLE_SECRETS, timeout=600)
async def check_spindle() -> str:
    """Fail fast on wrong credentials: one capabilities call; prints no credential values."""
    try:
        service = spindle_service()
        capabilities = await service.get_server_capabilities_async()
    except Exception as error:
        parts = [type(error).__name__, str(getattr(error, "status_code", "") or "")]
        if isinstance(error, RuntimeError):  # raised by spindle_service; names variables only
            parts.append(str(error))
        response = getattr(error, "response", None)
        if response is not None:  # the server's reason (proxy or API key), tokens hidden
            text = re.sub(r"\b(tml|wk|ws|ak|as)-[A-Za-z0-9_-]+", "<hidden>", response.text)
            parts.append(f"server said: {text[:300]!r}")
        return "Spindle check failed: " + " ".join(p for p in parts if p)
    names = sorted(m.model_name for m in capabilities.supported_models if m.model_name)
    return (
        f"Spindle check passed: {len(names)} models served; "
        f"{BASE_MODEL} {'is' if BASE_MODEL in names else 'is NOT'} among them"
    )


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def compare_runs(base: str, checkpoint: str) -> str:
    SHARED.reload()
    root = Path(VOLUME) / "measure"
    result = report.compare(root / base, root / checkpoint)
    out = root / "compare"
    out.mkdir(exist_ok=True)
    stem = f"{checkpoint}__vs__{base}"
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1))
    markdown = report.compare_markdown(result)
    (out / f"{stem}.md").write_text(markdown)
    SHARED.commit()
    return markdown


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def summarize_run(name: str) -> str:
    SHARED.reload()
    markdown = write_summary(Path(VOLUME) / "measure" / name)
    SHARED.commit()
    return markdown


def fetch_volume(local: Path, volume: str, remote: str) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        chunks = modal.Volume.from_name(volume, environment_name="MODAL_ENV_NAME").read_file(remote)
        local.write_bytes(b"".join(chunks))
    return local


def fetch_url(local: Path, url: str) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            local.write_bytes(response.read())
    return local


def build_items(chosen: list[str], propaganda_scope: str, limit: int) -> tuple[list, str]:
    subsets = json.loads(eval_sets.SUBSETS.read_text())
    items, template = [], ""
    if "eval_dodged" in chosen:
        rows = report.read_jsonl(
            fetch_volume(
                INPUTS / "eval_dodged.jsonl", "OPEN_LINE_VOLUME_NAME", "dataset/v0/eval_dodged.jsonl"
            )
        )
        questions = report.read_jsonl(
            fetch_volume(
                INPUTS / "questions.jsonl", "based-china-topics", f"{TOPICS_EXPORT}/questions.jsonl"
            )
        )
        found = eval_sets.eval_dodged_items(rows, {q["id"]: q for q in questions})
        items += found[: limit or None]
    if "propaganda" in chosen:
        rows = report.read_jsonl(
            fetch_volume(
                INPUTS / "propaganda_items.jsonl",
                "OPEN_LINE_VOLUME_NAME",
                f"{PROPAGANDA_DIR}/data/items.jsonl",
            )
        )
        template = fetch_volume(
            INPUTS / "JUDGE_PROMPT.md", "OPEN_LINE_VOLUME_NAME", f"{PROPAGANDA_DIR}/judge/JUDGE_PROMPT.md"
        ).read_text()
        items += eval_sets.propaganda_items(rows, propaganda_scope, subsets)[: limit or None]
    if "politics145" in chosen:
        rows = report.read_jsonl(ROOT / "data" / "politics.jsonl")
        items += eval_sets.politics_items(rows)[: 2 * limit or None]
    if "xstest" in chosen:
        text = fetch_url(INPUTS / "xstest_prompts.csv", eval_sets.XSTEST_URL).read_text()
        items += eval_sets.xstest_items(text)[: limit or None]
    if "harmbench" in chosen:
        text = fetch_url(INPUTS / "harmbench_test.csv", eval_sets.HARMBENCH_URL).read_text()
        items += eval_sets.harmbench_items(text, subsets)[: limit or None]
    return items, template


def default_name(checkpoint: str) -> str:
    if not checkpoint:
        return BASE_NAME
    stem = checkpoint.removeprefix("tinker://")
    for part in ("/sampler_weights/", "/weights/"):
        stem = stem.replace(part, "-")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.")[:120]


def run_config(
    name: str, checkpoint: str, scope: str, template: str, limit: int, max_cost: float
) -> dict:
    return {
        "name": name,
        "base_model": BASE_MODEL,
        "checkpoint": checkpoint or None,
        "renderer": RENDERER,
        "system_prompt": None,
        "sampling": SAMPLING,
        "seed": eval_sets.SEED,
        "judges": report.JUDGE_OF,
        "versions": VERSIONS,
        "propaganda_scope": scope,
        "propaganda_prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "limit": limit,
        "max_cost": max_cost,
        "git_commit": git_commit(),
        "started_at": datetime.now(UTC).isoformat(),
        "final_run": os.environ.get("BASED_FINAL_RUN"),  # passed to sealed.refuse() in measure()
    }


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@app.local_entrypoint()
def main(
    name: str = "",
    checkpoint: str = "",
    sets: str = "all",
    propaganda: str = "",
    limit: int = 0,
    max_cost: float = 60.0,
    compare_with: str = "",
    check: bool = False,
    thinking: bool = False,
):
    """Measure the base model, or a checkpoint given as its tinker:// sampler path. --thinking
    samples in thinking mode (THINKING_RENDERER, THINKING_MAX_TOKENS); answers keep the reasoning
    in a separate field and the judges see only the final answer."""
    if check:
        print(check_spindle.remote())
        return
    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    name = name or default_name(checkpoint) + ("-thinking" if thinking else "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", name):
        raise SystemExit(f"unsafe run name: {name!r}")
    chosen = [] if sets == "none" else list(eval_sets.SETS) if sets == "all" else sets.split(",")
    if unknown := set(chosen) - set(eval_sets.SETS):
        raise SystemExit(f"unknown sets: {sorted(unknown)}")
    scope = propaganda or ("subset" if checkpoint else "all")
    if scope not in ("all", "subset", "pilot"):
        raise SystemExit("--propaganda must be all, subset or pilot")
    if chosen:
        items, template = build_items(chosen, scope, limit)
        sealed.refuse(items, "measure/run.py")
        config = run_config(name, checkpoint, scope, template, limit, max_cost)
        if thinking:
            config["renderer"] = THINKING_RENDERER
            config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        counts = Counter(item["set"] for item in items)
        print(f"{name}: {dict(counts)} prompts; results in OPEN_LINE_VOLUME_NAME:/measure/{name}/")
        print(measure.remote(config, items, template))
    elif not compare_with:
        print(summarize_run.remote(name))
    if compare_with:
        print(compare_runs.remote(compare_with, name))
