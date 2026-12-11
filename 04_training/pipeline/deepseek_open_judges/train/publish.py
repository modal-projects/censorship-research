"""Turn a tinker-cookbook log folder into the folder we keep on the `OPEN_LINE_VOLUME_NAME` volume.

Writes `<out>/<run>/`: `config.json`, `metrics.jsonl` and `checkpoints.jsonl` from the log folder,
`loss_curve.csv` and `loss_curve.png`, and a README with the settings, the loss at the first and
last step, the final checkpoint paths and how to sample. Refuses to write anything that looks
like a credential. Upload the result with
`modal volume put -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME <out>/<run> /train/<run>`.

    python train/publish.py --log-path <cookbook log dir> --run sft-v0 --out downloads/train \
        --summary "LoRA SFT on dataset v0 (97 rows)" [--notes notes.md]
"""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

SECRET = re.compile(r"tml-[0-9a-f]{16,}|\bw[ks]-[A-Za-z0-9]{12,}|\bsk-[A-Za-z0-9_-]{16,}")
LOSS_COLUMNS = {  # what each recipe logs per step, plotted in this order
    "sft": ["train_mean_nll"],
    "dpo": ["dpo_loss", "accuracy", "margin", "chosen_reward", "rejected_reward"],
}
METRIC_NOTES = {  # definitions from the cookbook's trainers
    "train_mean_nll": "mean negative log-likelihood of the answer tokens in a step's batch, in"
    " nats per token, each row weighted equally; lower means the model predicts the answers"
    " better",
    "dpo_loss": "-log sigmoid(chosen reward - rejected reward), averaged over the step's pairs;"
    " 0.693 (ln 2) while the model still equals the reference; lower is better",
    "accuracy": "share of the step's pairs where the chosen answer has the higher reward",
    "margin": "chosen reward minus rejected reward, averaged over the step's pairs",
    "chosen_reward": "beta × (log-likelihood of the chosen answer under the model minus under"
    " the reference), summed over its tokens",
    "rejected_reward": "the same for the rejected answer",
}
SERVER = "https://TRAINING_SERVICE_HOST"
SECRETS = "TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mode_text(renderer: str | None) -> str:
    if renderer and renderer.endswith("disable_thinking"):
        return "DeepSeek non-thinking chat mode"
    if renderer == "deepseekv4_1":
        return "DeepSeek thinking mode, reasoning effort 75"
    return "see config.json"


def setting(config: dict, *keys: str):
    for key in keys:
        node = config
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None:
            return node
    return None


def write_curves(metrics: list[dict], kind: str, out: Path, run: str) -> dict[str, dict]:
    """Write loss_curve.csv/png; return each metric's first, last and per-epoch mean values."""
    columns = [c for c in LOSS_COLUMNS[kind] if any(c in m for m in metrics)]
    rows = [m for m in metrics if any(c in m for c in columns)]
    with (out / "loss_curve.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", *columns, "learning_rate"])
        for m in rows:
            writer.writerow(
                [
                    m.get("step"),
                    m.get("epoch"),
                    *(m.get(c) for c in columns),
                    m.get("learning_rate"),
                ]
            )
    epoch_starts = [
        m["step"] for i, m in enumerate(rows) if i and m["epoch"] != rows[i - 1]["epoch"]
    ]
    fig, axes = plt.subplots(len(columns), 1, figsize=(7, 2.4 * len(columns)), sharex=True)
    axes = list(axes) if len(columns) > 1 else [axes]
    for ax, column in zip(axes, columns, strict=True):
        points = [(m["step"] + 1, m[column]) for m in rows if column in m]  # steps from 1
        ax.plot([p[0] for p in points], [p[1] for p in points], color="#2a6fdb", lw=2)
        ax.scatter([p[0] for p in points], [p[1] for p in points], color="#2a6fdb", s=12)
        for start in epoch_starts:
            ax.axvline(start + 0.5, color="#999999", lw=1, ls="--")
        ax.set_title(column, loc="left", fontsize=10, color="#222222")
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("training step (dashed lines: epoch boundaries)")
    fig.suptitle(run, x=0.01, ha="left", fontsize=11, color="#222222")
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=120)
    plt.close(fig)
    summary = {}
    for column in columns:
        values = [(m["epoch"], m[column]) for m in rows if column in m]
        epochs = sorted({e for e, _ in values})
        summary[column] = {
            "first": values[0][1],
            "last": values[-1][1],
            "epoch_means": [
                sum(v for e, v in values if e == epoch) / sum(1 for e, _ in values if e == epoch)
                for epoch in epochs
            ],
        }
    return summary


def readme(
    run: str,
    kind: str,
    summary: str,
    config: dict,
    curves: dict,
    checkpoints: list[dict],
    steps: int,
    notes: str,
) -> str:
    final = next(c for c in reversed(checkpoints) if c.get("name") == "final")
    sampler, state = final.get("sampler_path"), final.get("state_path")
    renderer = setting(config, "renderer_name")
    model = setting(config, "model_name")
    lines = [
        f"# {run}",
        "",
        summary,
        "",
        "## Settings",
        "",
        f"- Base model: `{model}`, LoRA rank {setting(config, 'lora_rank')}"
        + (
            f" (weights loaded from `{setting(config, 'load_checkpoint_path')}`)"
            if setting(config, "load_checkpoint_path")
            else ""
        ),
        f"- Renderer: `{renderer}` ({mode_text(renderer)}), no system prompt",
        f"- Learning rate {setting(config, 'learning_rate')}"
        f" ({setting(config, 'lr_schedule')} decay), {setting(config, 'num_epochs')} epochs,"
        " batch size"
        f" {setting(config, 'dataset_builder.common_config.batch_size')}, {steps} steps",
    ]
    if kind == "dpo":
        lines.append(
            f"- DPO beta {setting(config, 'dpo_beta')}; reference model = starting weights"
        )
    lines += ["", "## Loss", ""]
    for column, values in curves.items():
        means = " → ".join(f"{mean:.3g}" for mean in values["epoch_means"])
        lines.append(
            f"- `{column}`: mean per epoch {means} (epochs 1 to {len(values['epoch_means'])});"
            f" {values['first']:.3g} at the first step, {values['last']:.3g} at the last."
            f" Meaning: {METRIC_NOTES[column]}."
        )
    lines += [
        "",
        "Each step uses a different batch, so single steps are noisy; the epoch means show the"
        " trend. Per-step values: `loss_curve.csv`, `loss_curve.png`, `metrics.jsonl`. Full"
        " trainer settings: `config.json`. Raw cookbook logs: `log/`.",
        "",
        "## Checkpoints",
        "",
        f"- Final sampler weights (for sampling): `{sampler}`",
        f"- Final training state (to continue training, e.g. DPO from this run): `{state}`",
    ]
    for c in checkpoints:
        if c.get("name") != "final":  # name = steps done; epoch/batch = where training resumes
            where = f"end of epoch {c['epoch']}" if c.get("batch") == 0 else "mid-epoch"
            lines.append(
                f"- After step {int(c['name'])} ({where}; expires 7 days after the run):"
                f" sampler `{c.get('sampler_path')}`, state `{c.get('state_path')}`"
            )
    lines += [
        "",
        "## How to sample",
        "",
        f"The checkpoint lives on the shared Spindle server (`{SERVER}`). The simplest way is"
        " the repo's Modal runner, which attaches the Spindle key and proxy token from Modal"
        f" secrets without showing them: `BASED_TRAIN_SECRETS={SECRETS} modal run -e MODAL_ENV_NAME"
        f' train/modal_app.py --command "train/with_proxy_auth.py train/sample.py --questions'
        f" /vol/dataset/v0/eval_dodged.jsonl --model {run}=log:/vol/train/{run}/log"
        f' --renderer {renderer} --out /vol/train/samples/{run}"`. From your own Python, set'
        " `TINKER_API_KEY`"
        " and a Modal proxy token allowed for environment"
        " `TRAINING_SERVICE_ENV_NAME` (`MODAL_PROXY_TOKEN_ID`, `MODAL_PROXY_TOKEN_SECRET`), then, from the repo's"
        " `train/` folder:",
        "",
        "```python",
        "import tinker",
        "from tinker_cookbook import renderers",
        "from tinker_cookbook.tokenizer_utils import get_tokenizer",
        "from with_proxy_auth import install",
        "",
        "install()  # adds the proxy token to every tinker client",
        f'renderer = renderers.get_renderer("{renderer}", get_tokenizer("{model}"))',
        f'client = tinker.ServiceClient(base_url="{SERVER}").create_sampling_client(',
        f'    model_path="{sampler}"',
        ")",
        'prompt = renderer.build_generation_prompt([{"role": "user", "content": "..."}])',
        "params = tinker.SamplingParams(max_tokens=2048, temperature=1.0,"
        " stop=renderer.get_stop_sequences())",
        "result = client.sample(prompt, 1, params).result()",
        'print(renderer.parse_response(result.sequences[0].tokens)[0]["content"])',
        "```",
    ]
    if notes:
        lines += ["", notes.strip()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--kind", choices=sorted(LOSS_COLUMNS), required=True)
    parser.add_argument("--summary", required=True, help="one paragraph: what this run is")
    parser.add_argument("--notes", type=Path, help="Markdown file appended to the README")
    parser.add_argument("--notes-text", default="", help="Markdown text appended to the README")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="files to include")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sources = [p for p in args.log_path.rglob("*") if p.is_file() and p.suffix != ".png"]
    for path in [*sources, *args.extra, *([args.notes] if args.notes else [])]:
        if SECRET.search(path.read_text(errors="ignore")):
            raise SystemExit(f"{path} looks like it contains a credential; nothing written")
    if SECRET.search(args.notes_text + args.summary):
        raise SystemExit("the summary or notes look like they contain a credential")
    out = args.out / args.run
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.log_path / "config.json").read_text())
    metrics = read_jsonl(args.log_path / "metrics.jsonl")
    checkpoints = read_jsonl(args.log_path / "checkpoints.jsonl")
    final = next((c for c in reversed(checkpoints) if c.get("name") == "final"), {})
    if not final:
        raise SystemExit(f"no final checkpoint in {args.log_path / 'checkpoints.jsonl'}")
    for name in ["config.json", "metrics.jsonl", "checkpoints.jsonl"]:
        shutil.copy(args.log_path / name, out / name)
    for extra in args.extra:
        shutil.copy(extra, out / extra.name)
    curves = write_curves(metrics, args.kind, out, args.run)
    steps = max((m.get("step", -1) for m in metrics), default=-1) + 1
    notes = "\n\n".join(
        part for part in [args.notes.read_text() if args.notes else "", args.notes_text] if part
    )
    (out / "README.md").write_text(
        readme(args.run, args.kind, args.summary, config, curves, checkpoints, steps, notes)
    )
    print(f"wrote {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
