"""Extend the chamber project's vlr.gg cache forward (post-May 2023) and backward (pre-Sep 2022).

Polite throttled scrape (1 req/sec). Resume-friendly: any URL already cached is skipped.
Writes a NEW match index at data/raw/match_index_extended.json (chamber's
match_index.json is left untouched).

Target window: 2021-01-01 -> today.  Adjust DATE_START / DATE_END below.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

# Pull in chamber's scraper module — its CACHE_DIR lives at chamber/data/raw_html so the cache
# is shared and we don't re-download anything that's already on disk.
HERE = Path(__file__).resolve().parent.parent
CHAMBER_SRC = HERE.parent / "valorant-chamber-causal" / "src"
sys.path.insert(0, str(CHAMBER_SRC))
import scrape as cs  # noqa: E402

OUT_INDEX = HERE / "data" / "raw" / "match_index_extended.json"
OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)

DATE_START = "2021-01-01"   # earliest match to collect
DATE_END = str(date.today())


def main() -> None:
    print(f"[scrape-extend] target window: {DATE_START} -> {DATE_END}")
    print(f"[scrape-extend] cache dir: {cs.CACHE_DIR}")
    # crawl_listing walks oldest-direction starting from page 1 (newest). We pass
    # stop_before_date=DATE_START so it stops once pages cross our earliest cutoff.
    stubs = []
    seen_ids = set()
    n_in_window = 0
    n_total = 0
    t0 = time.time()
    for stub in cs.crawl_listing(stop_before_date=DATE_START, max_page=1500):
        n_total += 1
        if stub.match_id in seen_ids:
            continue
        seen_ids.add(stub.match_id)
        if stub.date and DATE_START <= stub.date <= DATE_END:
            stubs.append(stub)
            n_in_window += 1
        if n_total % 200 == 0:
            elapsed = time.time() - t0
            print(f"  listing: {n_total} stubs seen, {n_in_window} in window  ({elapsed:.0f}s elapsed)")
    print(f"[scrape-extend] listing pass done: {n_in_window} matches in window")
    OUT_INDEX.write_text(json.dumps([s.__dict__ for s in stubs], indent=2), encoding="utf-8")
    print(f"[scrape-extend] wrote {OUT_INDEX}")
    # Now fetch each match page with a hardened fetch loop:
    #   - explicit (connect, read) timeouts so a hung socket can't stall the loop
    #   - requests.Session for connection reuse
    #   - retry up to 2 times with exponential backoff on transient errors
    #   - skip+log on persistent errors (500s, etc.)
    # The previous loop relied on chamber's fetch() which uses a single timeout=30 — and
    # at least one socket hung past that, freezing the scrape for ~22 hours.
    print(f"[scrape-extend] fetching match detail pages (hardened, 1 req/s)...")
    session = requests.Session()
    session.headers.update({"User-Agent": cs.UA})
    err_log = HERE / "data" / "raw" / "scrape_extend_errors.log"
    err_log.parent.mkdir(parents=True, exist_ok=True)
    # APPEND mode this time so we keep history across restarts.

    n_ok, n_skip, n_err = 0, 0, 0
    last_req = 0.0
    for i, stub in enumerate(stubs, 1):
        cache_path = cs.CACHE_DIR / cs._slug(stub.url)
        if cache_path.exists():
            n_skip += 1
            continue
        # Throttle (1 req/s) — same as chamber but enforced here.
        elapsed = time.time() - last_req
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        ok = False
        last_err = None
        for attempt in range(3):
            try:
                resp = session.get(stub.url, timeout=(10, 30))  # (connect, read)
                last_req = time.time()
                resp.raise_for_status()
                cache_path.write_text(resp.text, encoding="utf-8")
                ok = True
                break
            except Exception as e:
                last_err = e
                last_req = time.time()
                # Exponential backoff on transient errors: 2s, 5s.
                time.sleep(2 ** attempt + 1)
        if ok:
            n_ok += 1
        else:
            n_err += 1
            with err_log.open("a", encoding="utf-8") as f:
                f.write(f"{stub.url}\t{type(last_err).__name__}\t{last_err}\n")
        if i % 100 == 0:
            print(f"  progress {i}/{len(stubs)}  fetched={n_ok} cached={n_skip} errors={n_err}",
                  flush=True)
    print(f"[scrape-extend] done. fetched={n_ok} cached={n_skip} errors={n_err}")
    if n_err:
        print(f"[scrape-extend] error log at {err_log}")


if __name__ == "__main__":
    main()
