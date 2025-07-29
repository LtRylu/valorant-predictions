"""Parse cached vlr.gg match HTML into one-row-per-player-per-map dataset.

Output: data/clean/player_maps.parquet
  match_id, match_url, date, event, patch, map,
  team, opponent, player, agent, side_index_in_team (0..4),
  kills, deaths, assists, acs, adr, kast_pct, hs_pct,
  kills_t, kills_ct, deaths_t, deaths_ct,
  fk, fd, fk_diff, rating,
  team_score, opp_score, total_rounds, won.

Vlr's overview table layout (per row, 14 td's):
  0  mod-player        "Player TEAMTAG"
  1  mod-agents        <img alt="agent-name">
  2  mod-stat          rating  ("1.17 1.00 1.36"  =  overall / T / CT)
  3  mod-stat          ACS
  4  mod-vlr-kills     kills
  5  mod-vlr-deaths    deaths   (decorated as "/ 17 10 7 /")
  6  mod-vlr-assists   assists
  7  mod-kd-diff       K-D diff
  8  mod-stat          KAST %
  9  mod-stat          ADR
  10 mod-stat          HS%
  11 mod-fb            first kills (FB)
  12 mod-fd            first deaths
  13 mod-fk-diff       FK diff

There are TWO overview tables per .vm-stats-game: one per team (5 players each).
The match page also contains a .vm-stats-game with data-game-id="all" — totals across maps; skip.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parent.parent
CHAMBER_ROOT = ROOT.parent / "valorant-chamber-causal"
CACHE_DIR = CHAMBER_ROOT / "data" / "raw_html"
# Prefer the extended index built by scrape_extend.py; fall back to chamber's 752-match index.
EXTENDED_INDEX = ROOT / "data" / "raw" / "match_index_extended.json"
CHAMBER_INDEX = CHAMBER_ROOT / "data" / "raw" / "match_index.json"
INDEX_PATH = EXTENDED_INDEX if EXTENDED_INDEX.exists() else CHAMBER_INDEX
OUT_PATH = ROOT / "data" / "clean" / "player_maps.parquet"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

PATCH_RE = re.compile(r"Patch\s+(\d+\.\d+)", re.IGNORECASE)


@dataclass
class PlayerMap:
    match_id: str
    match_url: str
    date: str
    event: str
    patch: str
    map: str
    map_idx_in_match: int  # 0-based position in DOM order (= chronological order)
    team: str
    opponent: str
    player: str
    agent: str
    rating: float
    acs: float
    kills: int
    deaths: int
    assists: int
    kast_pct: float
    adr: float
    hs_pct: float
    kills_t: int
    kills_ct: int
    deaths_t: int
    deaths_ct: int
    fk: int
    fd: int
    fk_diff: int
    team_score: int
    opp_score: int
    total_rounds: int
    won: int


def _slug(url: str) -> str:
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    tail = re.sub(r"[^a-zA-Z0-9]+", "_", url.rsplit("/", 1)[-1])[:60]
    return f"{h}_{tail}.html"


def _first_number(text: str) -> Optional[float]:
    """vlr stat cells look like '1.17 1.00 1.36' or '29 14 15' — return the FIRST (overall)."""
    if not text:
        return None
    text = text.replace("/", " ").replace("%", " ")
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(m.group(0)) if m else None


def _nums_in_order(text: str) -> list[float]:
    text = (text or "").replace("/", " ").replace("%", " ")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _parse_player_row(tr: Tag) -> Optional[dict]:
    tds = tr.find_all("td", recursive=False)
    if len(tds) < 14:
        return None

    # Player name + team tag.  td[0] structure: <a><div class="text-of">Daiyana</div><div class="ge-text-light">9ZG.GC</div></a>
    name_div = tds[0].select_one(".text-of")
    player = name_div.get_text(" ", strip=True) if name_div else tds[0].get_text(" ", strip=True).split()[0]
    if not player:
        return None

    agent_img = tds[1].select_one("img")
    agent = (agent_img.get("alt") or "").strip().lower() if agent_img else ""

    rating = _first_number(tds[2].get_text(" ", strip=True))
    acs = _first_number(tds[3].get_text(" ", strip=True))
    k_nums = _nums_in_order(tds[4].get_text(" ", strip=True))
    d_nums = _nums_in_order(tds[5].get_text(" ", strip=True))
    a_nums = _nums_in_order(tds[6].get_text(" ", strip=True))
    kast = _first_number(tds[8].get_text(" ", strip=True))
    adr = _first_number(tds[9].get_text(" ", strip=True))
    hs = _first_number(tds[10].get_text(" ", strip=True))
    fk = _first_number(tds[11].get_text(" ", strip=True))
    fd = _first_number(tds[12].get_text(" ", strip=True))
    fk_diff = _first_number(tds[13].get_text(" ", strip=True))

    if not k_nums or not d_nums:
        return None

    # Format: [overall, attack(T), defense(CT)] — take all three if present.
    kills = int(k_nums[0])
    deaths = int(d_nums[0])
    assists = int(a_nums[0]) if a_nums else 0
    kills_t = int(k_nums[1]) if len(k_nums) > 1 else -1
    kills_ct = int(k_nums[2]) if len(k_nums) > 2 else -1
    deaths_t = int(d_nums[1]) if len(d_nums) > 1 else -1
    deaths_ct = int(d_nums[2]) if len(d_nums) > 2 else -1

    return dict(
        player=player,
        agent=agent,
        rating=rating if rating is not None else float("nan"),
        acs=acs if acs is not None else float("nan"),
        kills=kills, deaths=deaths, assists=assists,
        kast_pct=kast if kast is not None else float("nan"),
        adr=adr if adr is not None else float("nan"),
        hs_pct=hs if hs is not None else float("nan"),
        kills_t=kills_t, kills_ct=kills_ct,
        deaths_t=deaths_t, deaths_ct=deaths_ct,
        fk=int(fk) if fk is not None else 0,
        fd=int(fd) if fd is not None else 0,
        fk_diff=int(fk_diff) if fk_diff is not None else 0,
    )


def _safe_int(s: str) -> int:
    try:
        return int(re.sub(r"[^0-9-]", "", s) or 0)
    except ValueError:
        return 0


def parse_match(match_id: str, match_url: str, date_str: str, event: str, html: str) -> list[PlayerMap]:
    soup = BeautifulSoup(html, "lxml")
    header = soup.select_one(".match-header")
    patch = ""
    if header:
        m = PATCH_RE.search(header.get_text(" ", strip=True))
        if m:
            patch = m.group(1)

    rows: list[PlayerMap] = []
    map_idx = -1
    for g in soup.select(".vm-stats-game"):
        gid = g.get("data-game-id", "")
        if not gid or gid == "all":
            continue
        map_idx += 1  # 0-based index in chronological order within the match
        map_div = g.select_one(".map")
        if not map_div:
            continue
        raw = map_div.get_text(" ", strip=True)
        if not raw or raw.startswith("N/A"):
            continue
        tokens = raw.split()
        if not tokens:
            continue
        map_name = tokens[0]
        if map_name.upper() in {"TBD", "N/A"}:
            continue

        teams = g.select(".vm-stats-game-header .team")
        if len(teams) < 2:
            continue
        a_name_el = teams[0].select_one(".team-name")
        b_name_el = teams[1].select_one(".team-name")
        team_a_name = a_name_el.get_text(" ", strip=True) if a_name_el else "TeamA"
        team_b_name = b_name_el.get_text(" ", strip=True) if b_name_el else "TeamB"
        a_score = _safe_int((teams[0].select_one(".score") or teams[0]).get_text(strip=True))
        b_score = _safe_int((teams[1].select_one(".score") or teams[1]).get_text(strip=True))
        total = a_score + b_score
        if total == 0:
            continue
        # Filter walkovers / no-shows: vlr sometimes records 0-0 forfeits as a game block.
        if total < 13:
            # Real maps go to at least 13 rounds for the winner (best of 24 / OT).
            continue

        overview_tables = g.select("table.wf-table-inset.mod-overview")
        if len(overview_tables) < 2:
            continue
        for team_idx, tbl in enumerate(overview_tables[:2]):
            team_name = team_a_name if team_idx == 0 else team_b_name
            opp_name = team_b_name if team_idx == 0 else team_a_name
            team_score = a_score if team_idx == 0 else b_score
            opp_score = b_score if team_idx == 0 else a_score
            for tr in tbl.select("tbody tr"):
                parsed = _parse_player_row(tr)
                if not parsed:
                    continue
                rows.append(PlayerMap(
                    match_id=match_id,
                    match_url=match_url,
                    date=date_str,
                    event=event,
                    patch=patch,
                    map=map_name,
                    map_idx_in_match=map_idx,
                    team=team_name,
                    opponent=opp_name,
                    team_score=team_score,
                    opp_score=opp_score,
                    total_rounds=total,
                    won=int(team_score > opp_score),
                    **parsed,
                ))
    return rows


def _parse_one(stub: dict) -> tuple[list, str]:
    """Worker function for multiprocessing. Returns (rows, status)."""
    cache_path = CACHE_DIR / _slug(stub["url"])
    if not cache_path.exists():
        return [], "missing"
    try:
        html = cache_path.read_text(encoding="utf-8", errors="replace")
        rows = parse_match(stub["match_id"], stub["url"], stub["date"], stub["event"], html)
        return [asdict(r) for r in rows], "ok"
    except Exception as e:
        return [], f"err:{type(e).__name__}"


def main() -> None:
    if not INDEX_PATH.exists():
        raise SystemExit(f"No match index at {INDEX_PATH}. Run chamber project's scrape first.")
    stubs = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    print(f"[parse] {len(stubs)} matches in index ({INDEX_PATH.name})", flush=True)

    # Parallel parse using a process pool. Each worker reparses one HTML.
    from multiprocessing import Pool, cpu_count
    n_workers = max(2, cpu_count() - 1)
    print(f"[parse] using {n_workers} worker processes", flush=True)

    all_rows: list[dict] = []
    n_ok = n_missing = n_err = 0
    chunk_size = max(50, len(stubs) // (n_workers * 20))
    with Pool(n_workers) as pool:
        for i, (rows, status) in enumerate(pool.imap_unordered(_parse_one, stubs, chunksize=chunk_size), 1):
            if status == "ok":
                n_ok += 1
                all_rows.extend(rows)
            elif status == "missing":
                n_missing += 1
            else:
                n_err += 1
            if i % 2000 == 0:
                print(f"  parsed {i}/{len(stubs)}  ok={n_ok} missing={n_missing} err={n_err}  rows so far: {len(all_rows)}", flush=True)
    print(f"[parse] parsed {n_ok} matches, {n_err} errors, {n_missing} missing -> {len(all_rows)} player-map rows", flush=True)
    if not all_rows:
        raise SystemExit("No rows produced.")
    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    df.to_parquet(OUT_PATH, index=False)
    print(f"[parse] wrote {len(df)} rows -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
