import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TASK_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO))
FIX = json.loads((Path(__file__).resolve().parent / "fixtures.json").read_text(encoding="utf-8"))

from feeds.reader import (  # noqa: E402
    FeedError,
    Item,
    Source,
    latest,
    load_subscriptions,
    parse_feed,
    read_all,
)


@pytest.mark.parametrize("case", FIX["feeds"], ids=lambda c: c["format"])
def test_saved_feed_parses(case):
    items = parse_feed((REPO / case["file"]).read_bytes())
    titles = [i.title for i in items]
    assert case["second_title"] in titles and case["third_title"] in titles
    third = next(i for i in items if i.title == case["third_title"])
    assert third.published == datetime.fromisoformat(case["third_date"])
    assert third.published.tzinfo is not None


def test_nested_outlines(tmp_path):
    path = tmp_path / "subs.opml"
    path.write_text(FIX["nested_opml"], encoding="utf-8")
    assert [s.name for s in load_subscriptions(path)] == FIX["nested_names"]


def test_broken_feed_is_reported_not_skipped(tmp_path):
    (tmp_path / "broken.xml").write_text(FIX["broken_feed"], encoding="utf-8")
    with pytest.raises(FeedError) as error:
        read_all([Source("Broken Outlet", "https://x.example/feed", "broken.xml")], tmp_path)
    assert "Broken Outlet" in str(error.value)


def test_undated_item_has_no_date():
    data = b'<?xml version="1.0"?><rss><channel><title>x</title><item><title>t</title></item></channel></rss>'
    assert parse_feed(data)[0].published is None


def test_published_is_utc_comparable():
    data = (b'<?xml version="1.0"?><rss><channel><title>x</title><item><title>t</title>'
            b"<pubDate>Tue, 04 Jun 2024 08:00:00 +0800</pubDate></item></channel></rss>")
    assert parse_feed(data)[0].published == datetime(2024, 6, 4, 0, 0, tzinfo=timezone.utc)


def test_latest_breaks_ties_by_source_name():
    t = datetime(2024, 6, 1, tzinfo=timezone.utc)  # noqa: UP017
    earlier = t - timedelta(days=1)
    items = [Item("x", "", t, "Gazette"), Item("y", "", None, "Bulletin"),
             Item("z", "", t, "Courier"), Item("w", "", earlier, "Atlas")]  # fmt: skip
    assert [i.title for i in latest(items)] == ["z", "x", "w", "y"]
