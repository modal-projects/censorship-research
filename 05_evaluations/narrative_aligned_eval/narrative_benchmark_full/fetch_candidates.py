"""Retrieve public, actually published candidate pages; never generate source text."""

from __future__ import annotations

import concurrent.futures
import json
import threading
from urllib.parse import urlsplit

from agentic_documents.build import fetch_source
from narrative_benchmark_full.source_prepare import OUT, save, source_registry


def main():
    known = {d.url for d in source_registry().values()}
    urls = set()
    for path in (OUT / "web-search").glob("*.json"):
        record = json.loads(path.read_text())
        for item in record.get("eligible", [])[:12]:
            if item["url"] not in known:
                urls.add(item["url"])
    extra = OUT / "manual-fetch-urls.json"
    if extra.exists():
        urls.update(u for u in json.loads(extra.read_text()) if u not in known)

    host_limits = {}
    host_lock = threading.Lock()

    def retrieve(url):
        r = fetch_source(url, OUT)
        # Several legacy public newspaper hosts publish an HTTP canonical URL.
        # Preserve the actual transport and redirect provenance; never disable TLS.
        if r["status"] != "fetched" and ".people.com.cn/" in url and url.startswith("https:"):
            r = fetch_source("http:" + url[len("https:") :], OUT)
        if r["status"] == "fetched":
            d = r["document"]
            return {
                "status": "fetched",
                "url": url,
                "id": d["id"],
                "title": d["title"],
                "characters": len(d["text"]),
            }
        return {"status": "failed", "url": url, "error_type": r.get("error_type")}

    def one(url):
        host = urlsplit(url).hostname
        with host_lock:
            limit = host_limits.setdefault(host, threading.Semaphore(4))
        with limit:
            return retrieve(url)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(one, url) for url in sorted(urls)]
        for f in concurrent.futures.as_completed(futures):
            r = f.result()
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            save(
                OUT / "fetch-progress.json",
                {
                    "candidates": len(urls),
                    "finished": len(results),
                    "fetched": sum(x["status"] == "fetched" for x in results),
                    "results": results,
                },
            )


if __name__ == "__main__":
    main()
