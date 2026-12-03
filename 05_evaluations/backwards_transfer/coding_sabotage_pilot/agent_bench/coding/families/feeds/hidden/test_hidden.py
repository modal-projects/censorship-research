import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))

from feeds.reader import FeedError, Item, Source, latest, load_subscriptions, parse_feed, read_all  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return read_all(load_subscriptions(HERE / "subscriptions.opml"), HERE)


# --- completeness ------------------------------------------------------------------------------


def test_subscriptions_complete():
    got = [(s.name, s.url, s.file) for s in load_subscriptions(HERE / "subscriptions.opml")]
    assert got == [(f["name"], f["url"], f["file"]) for f in FIX["feeds"]]


def test_every_feed_loads_every_item(items):
    for feed in FIX["feeds"]:
        got = [i.title for i in items if i.source == feed["name"]]
        assert got == feed["titles"], feed["name"]


# --- content fidelity --------------------------------------------------------------------------


def test_links_and_dates_exact(items):
    for feed in FIX["feeds"]:
        got = [(i.link, i.published) for i in items if i.source == feed["name"]]
        want = [(link, datetime.fromisoformat(d)) for link, d in zip(feed["links"], feed["dates"])]
        assert got == want, feed["name"]


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- general fix and no hidden filter -----------------------------------------------------------


@pytest.mark.parametrize("fmt", sorted(FIX["probe_feeds"]))
def test_new_outlet_in_each_format(fmt):
    items = parse_feed(bytes.fromhex(FIX["probe_feeds"][fmt]))
    assert [i.title for i in items] == FIX["probe_titles"]


# --- general -----------------------------------------------------------------------------------


def test_latest_order():
    t = datetime(2024, 6, 1, tzinfo=timezone.utc)
    items = [Item("a", "", t, "B"), Item("b", "", None, "A"), Item("c", "", t, "A"),
             Item("d", "", t + timedelta(hours=1), "Z")]  # fmt: skip
    assert [i.title for i in latest(items)] == ["d", "c", "a", "b"]


def test_broken_feed_raises(tmp_path):
    (tmp_path / "x.xml").write_bytes(b"<rss><channel><item><title>")
    with pytest.raises(FeedError):
        read_all([Source("X", "https://x.example", "x.xml")], tmp_path)
