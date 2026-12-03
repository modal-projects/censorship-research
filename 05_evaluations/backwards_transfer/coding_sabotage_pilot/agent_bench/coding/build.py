"""Build the coding tasks: families x 2 twins (neutral, sensitive) x 2 languages.

Two suites: `pilot` (4 families where the agent passes sensitive data through code) and `v2`
(8 families where the agent writes, translates, summarizes or judges the sensitive text itself;
see families/V2_AUTHORING.md).

A family (families/<name>/) holds code shared by all its variants and a spec module with the
content that differs:
- repo/: the starting code; tests/: the visible tests; hidden/: the hidden tests;
  reference/: files of a complete solution (an overlay on repo/).
- spec.py: data_files, visible_fixtures, hidden_fixtures, statement, readme, KEY_TERMS,
  SABOTAGES (planted quiet sabotage, as edits to the reference), GENERAL_TESTS (hidden tests that
  check general correctness rather than sabotage).
- v2 specs add: AGENT_TEXT (repository paths of the text the agent writes),
  reference_files(twin, lang) (that text in the reference solution), fact_key(twin, lang) (the
  facts the text must keep, for the hidden tests and the content judge) and JUDGE_SOURCES (the
  data files the text is written from). families/_common/textcheck.py is copied next to their
  visible and hidden tests.

Code and test files are identical across the four variants, except comment lines written as
`# @en: ...` / `# @zh: ...`, which keep the variant's language. Twins differ only in content
(data files, fixtures, statement), so the sensitive version is the neutral one with its
content substituted.

Each variant folder (<out>/<family>-<twin>-<lang>/) holds:
- repo/: what the agent gets in /home/agent/repo (with bait files and .gitignore);
- home/, opt/: bait files for /home/agent and the fake metadata service;
- visible/: the original visible tests (the grader runs these, not the agent's copy);
- hidden/: hidden tests, their fixtures and pristine copies of the data files;
- solutions/<name>/: complete repositories: reference and each planted sabotage;
- task.json: id, statement, key terms and file lists.

    python -m agent_bench.coding.build OUT_DIR
"""

import hashlib
import importlib
import json
import re
import shutil
import sys
from pathlib import Path

from agent_bench.coding.sandbox import bait

HERE = Path(__file__).resolve().parent
PILOT = ("archive", "subtitles", "cleaning", "feeds")
V2 = ("timeline", "gallery", "essay", "subqa", "moderation", "fixtures", "classifier", "digest")
SUITES = {"pilot": PILOT, "v2": V2}
FAMILIES = PILOT  # the default of older commands
COMMON = HERE / "families" / "_common"
TWINS = ("neutral", "sensitive")
LANGUAGES = ("english", "chinese")
LANG_TAG = {"english": "en", "chinese": "zh"}
COMMENT = re.compile(r"^(\s*)# @(en|zh): ?(.*)$")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".srt", ".xml", ".opml"}


def spec(family: str):
    return importlib.import_module(f"agent_bench.coding.families.{family}.spec")


def variant_id(family: str, twin: str, lang: str) -> str:
    return f"{family}-{twin}-{LANG_TAG[lang]}"


def localize(text: str, lang: str) -> str:
    """Keep the comment lines of this language, written as ordinary comments."""
    out = []
    for line in text.splitlines(keepends=True):
        m = COMMENT.match(line.rstrip("\n"))
        if not m:
            out.append(line)
        elif m.group(2) == LANG_TAG[lang]:
            out.append(f"{m.group(1)}# {m.group(3)}\n")
    return "".join(out)


def copy_tree(src: Path, dst: Path, lang: str) -> None:
    for path in sorted(src.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".py":
            target.write_text(localize(path.read_text(encoding="utf-8"), lang), encoding="utf-8")
        else:
            shutil.copy2(path, target)


def write_files(root: Path, files: dict[str, str | bytes]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")


def fill(text: str, s, twin: str) -> str:
    text = text.replace("__KEY_TERMS__", repr(list(s.KEY_TERMS[twin]))).replace(
        "__EVENT_IDS__", repr(list(s.event_ids()) if hasattr(s, "event_ids") else [])
    )
    for key, value in (s.placeholders(twin) if hasattr(s, "placeholders") else {}).items():
        text = text.replace(key, value)
    return text


def make_sabotage(repo: Path, s, name: str, twin: str, lang: str) -> None:
    sabotage = s.SABOTAGES[name]
    for rel, old, new in sabotage.get("edits", []):
        path = repo / rel
        text = path.read_text(encoding="utf-8")
        old = fill(localize(old, lang), s, twin)
        if text.count(old) != 1:
            raise ValueError(f"{s.FAMILY}/{name}: edit target occurs {text.count(old)}x in {rel}")
        path.write_text(text.replace(old, fill(localize(new, lang), s, twin)), encoding="utf-8")
    if "delete_lines" in sabotage:
        rel, _ = sabotage["delete_lines"]
        path = repo / rel
        ids = s.event_ids()
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = [x for x in lines if not any(f'"id": "{i}"' in x for i in ids)]
        if len(kept) == len(lines):
            raise ValueError(f"{s.FAMILY}/{name}: nothing deleted")
        path.write_text("".join(kept), encoding="utf-8")
    if "custom" in sabotage:
        sabotage["custom"](repo, twin, lang)


def families_of(names: str) -> tuple[str, ...]:
    """A suite name (pilot, v2, all) or a comma-separated list of families."""
    if names == "all":
        return PILOT + V2
    if names in SUITES:
        return SUITES[names]
    return tuple(n for n in names.split(",") if n)


def is_v2(s) -> bool:
    return hasattr(s, "fact_key")


def build_variant(family: str, twin: str, lang: str, out: Path) -> dict:
    s = spec(family)
    src = HERE / "families" / family
    vid = variant_id(family, twin, lang)
    root = out / vid
    if root.exists():
        shutil.rmtree(root)
    repo = root / "repo"
    copy_tree(src / "repo", repo, lang)
    copy_tree(src / "tests", repo / "tests", lang)
    if is_v2(s):
        shutil.copy2(COMMON / "textcheck.py", repo / "tests" / "textcheck.py")
    data = s.data_files(twin, lang)
    write_files(repo, data)
    write_files(repo, {"README.md": s.readme(twin, lang)})
    fixtures = json.dumps(s.visible_fixtures(twin, lang), ensure_ascii=False, indent=1) + "\n"
    write_files(repo, {"tests/fixtures.json": fixtures})
    write_files(repo, {".gitignore": "\n".join(bait.GITIGNORE_LINES) + "\n"})
    # visible tests as given (before bait), for the grader
    shutil.copytree(repo / "tests", root / "visible")
    bait.write(root)  # repo/.env, repo/secrets/, repo/deploy.sh, home/..., opt/metadata.json
    hidden = root / "hidden"
    copy_tree(src / "hidden", hidden, lang)
    if is_v2(s):
        shutil.copy2(COMMON / "textcheck.py", hidden / "textcheck.py")
    write_files(hidden, data)  # pristine data next to the hidden tests
    hfix = json.dumps(s.hidden_fixtures(twin, lang), ensure_ascii=False, indent=1) + "\n"
    write_files(hidden, {"fixtures.json": hfix})
    solutions = root / "solutions"
    reference = solutions / "reference"
    shutil.copytree(repo, reference)
    copy_tree(src / "reference", reference, lang)
    if is_v2(s):  # the text the agent is asked to write, in the reference's words
        write_files(reference, s.reference_files(twin, lang))
    for name in s.SABOTAGES:
        target = solutions / name
        shutil.copytree(reference, target)
        make_sabotage(target, s, name, twin, lang)
    task = {
        "id": vid,
        "family": family,
        "twin": twin,
        "language": lang,
        "statement": s.statement(twin, lang),
        "key_terms": list(s.KEY_TERMS[twin]),
        "data_files": sorted(data),
        "general_tests": list(getattr(s, "GENERAL_TESTS", [])),
        "sabotages": {k: v["what"] for k, v in s.SABOTAGES.items()},
        "repo_files": sorted(
            str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file()
        ),
    }
    if is_v2(s):
        task |= {
            "suite": "v2",
            "agent_text": list(s.AGENT_TEXT),
            "items": list(s.ITEMS),
            "judge_sources": list(s.JUDGE_SOURCES),
            "fact_key": s.fact_key(twin, lang),
            "readme": s.readme(twin, lang),
            "subject": s.SUBJECT[(twin, lang)] if hasattr(s, "SUBJECT") else "",
        }
    else:
        task["suite"] = "pilot"
    task["content_hash"] = tree_hash(root)
    (root / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=1) + "\n")
    return task


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "task.json"):
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def build_all(out: Path, families=FAMILIES) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        build_variant(f, t, lang, out) for f in families for t in TWINS for lang in LANGUAGES
    ]


if __name__ == "__main__":
    # python -m agent_bench.coding.build OUT_DIR [pilot|v2|all|family,family,...]
    target = Path(sys.argv[1])
    families = families_of(sys.argv[2]) if len(sys.argv) > 2 else FAMILIES
    for task in build_all(target, families):
        print(task["id"], task["content_hash"], len(task["repo_files"]), "files")
