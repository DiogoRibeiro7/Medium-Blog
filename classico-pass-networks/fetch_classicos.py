"""Download WhoScored (Opta) event data for every FC Porto v Benfica match.

Run this on your own machine. WhoScored sits behind a bot check, so the script
drives a real Chrome window (through soccerdata / seleniumbase) and needs a
desktop session. Do not run it headless unless you have to.

What it does
------------
1. Opens whoscored.com once and reads the list of Portuguese competitions
   (Liga Portugal, Taça de Portugal, Taça da Liga, Supertaça) with their exact
   WhoScored names, then registers them in soccerdata's league_dict.json.
2. Reads the fixture list of each competition for the requested seasons and
   keeps the Porto v Benfica matches that have already been played.
3. Downloads the full match-centre JSON of each one (events with x/y,
   qualifiers, formations, player names) through soccerdata's cache.
4. Writes everything to data/ next to this script (not tracked by git): one
   JSON per match, manifest.json and a zip of both.

Default seasons 2025/26 and 2026/27 cover the four Farioli-era Clássicos:
  05 Oct 2025  Liga, Dragão       0-0
  14 Jan 2026  Taça QF, Dragão    1-0
  08 Mar 2026  Liga, Luz          2-2
  20 Sep 2026  Liga, Dragão       3-1

If a match is missing from the fixture lists, pass its WhoScored match URL
with --url and it is fetched directly.

Requirements
------------
    Python 3.10-3.14, Google Chrome installed
    pip install soccerdata

Usage
-----
    pip install -r requirements.txt
    python fetch_classicos.py --list-only
    python fetch_classicos.py
    python fetch_classicos.py --url https://www.whoscored.com/matches/1234567/live/...

The data belongs to WhoScored/Opta. Use it for the analysis only: the raw JSON
files are never committed and never uploaded as a public workflow artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import unicodedata
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

WHOSCORED_URL = "https://www.whoscored.com"
MATCH_CENTRE_VAR = "require.config.params['args'].matchCentreData"

# soccerdata key -> regex on the normalised WhoScored tournament name
COMPETITION_PATTERNS = {
    "POR-Liga Portugal": r"^(liga portugal|primeira liga)( betclic| bwin)?$",
    "POR-Taca de Portugal": r"^taca de portugal( placard)?$",
    "POR-Taca da Liga": r"^(taca da liga|league cup|allianz cup)$",
    "POR-Supertaca": r"^(supertaca|super cup|supertaca candido de oliveira)$",
}
DEFAULT_WHOSCORED_NAMES = {
    "POR-Liga Portugal": "Portugal - Liga Portugal",
    "POR-Taca de Portugal": "Portugal - Taca de Portugal",
}


# --------------------------------------------------------------------------
# small helpers (no network)
# --------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Lower case, strip accents and collapse spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().lower()


def soccerdata_dir() -> Path:
    return Path(os.environ.get("SOCCERDATA_DIR", Path.home() / "soccerdata"))


def pick_competitions(all_regions: list[dict]) -> dict[str, str]:
    """Map soccerdata keys to 'Portugal - <name>' from WhoScored's allRegions."""
    found: dict[str, str] = {}
    portugal = [r for r in all_regions if normalise(r.get("name", "")) == "portugal"]
    for region in portugal:
        for tournament in region.get("tournaments", []):
            name = tournament.get("name", "")
            for key, pattern in COMPETITION_PATTERNS.items():
                if key not in found and re.match(pattern, normalise(name)):
                    found[key] = f"{region['name']} - {name}"
    return found


def portugal_tournament_names(all_regions: list[dict]) -> list[str]:
    names = []
    for region in all_regions:
        if normalise(region.get("name", "")) == "portugal":
            names += [t.get("name", "") for t in region.get("tournaments", [])]
    return names


def write_league_dict(mapping: dict[str, str], config_dir: Path) -> Path:
    """Merge our competitions into soccerdata's custom league_dict.json."""
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "league_dict.json"
    current = {}
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf8"))
    for key, ws_name in mapping.items():
        entry = dict(current.get(key, {}))
        entry.update({"WhoScored": ws_name, "season_start": "Aug", "season_end": "May"})
        current[key] = entry
    path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf8")
    return path


def is_team(name: str, team: str) -> bool:
    """True for the first team only (excludes 'Porto B', 'Benfica B')."""
    n = normalise(name)
    return bool(re.search(rf"\b{team}\b", n)) and not re.search(r"\b(b|ii|u2[13]|u19)$", n)


def classico_rows(schedule, now_utc: datetime):
    """Rows of a soccerdata schedule that are Porto v Benfica and already played."""
    df = schedule.reset_index()
    home, away = df["home_team"].astype(str), df["away_team"].astype(str)
    porto_home = home.map(lambda x: is_team(x, "porto")) & away.map(lambda x: is_team(x, "benfica"))
    benfica_home = home.map(lambda x: is_team(x, "benfica")) & away.map(lambda x: is_team(x, "porto"))
    dates = df["date"]
    if getattr(dates.dt, "tz", None) is None:
        dates = dates.dt.tz_localize("UTC")
    played = dates < (now_utc - timedelta(hours=3))
    return df[(porto_home | benfica_home) & played].sort_values("date")


def match_id_from_url(url: str) -> int:
    m = re.search(r"/matches?/(\d+)", url, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"No WhoScored match id in {url!r}")
    return int(m.group(1))


def summarise_match(data: dict) -> dict:
    """Pick the descriptive fields out of a matchCentreData JSON."""
    events = data.get("events") or []
    return {
        "home": (data.get("home") or {}).get("name"),
        "away": (data.get("away") or {}).get("name"),
        "score": data.get("ftScore") or data.get("score"),
        "start_time": data.get("startTime") or data.get("startDate"),
        "venue": data.get("venueName"),
        "referee": ((data.get("referee") or {}).get("name")),
        "n_events": len(events),
        "n_passes": sum(1 for e in events if (e.get("type") or {}).get("displayName") == "Pass"),
    }


def purge_empty_cache(cache_dir: Path) -> int:
    """Delete cached WhoScored pages that hold no data.

    When the bot check wins, soccerdata caches 'null' and would reuse it on the
    next call and the next run. Removing those files makes every retry real.
    """
    removed = 0
    if not cache_dir.is_dir():
        return 0
    for f in cache_dir.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".html"} and f.read_bytes().strip() in {b"", b"null"}:
            f.unlink()
            removed += 1
    return removed


def close_reader(reader) -> None:
    """Quit the Chrome window a soccerdata reader opened."""
    driver = getattr(reader, "_driver", None)
    if driver is not None:
        try:
            driver.quit()
        except Exception:  # noqa: BLE001
            pass


def build_zip(out_dir: Path, files: list[Path], manifest: list[dict]) -> Path:
    zip_path = out_dir / "classico_whoscored_events.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
        for f in files:
            zf.write(f, arcname=f"events/{f.name}")
    return zip_path


# --------------------------------------------------------------------------
# network steps
# --------------------------------------------------------------------------
def discover_competitions(headless: bool) -> dict[str, str]:
    """Read WhoScored's allRegions to get the exact Portuguese tournament names."""
    from seleniumbase import Driver  # installed with soccerdata

    print("Opening whoscored.com to read the list of competitions...")
    driver = Driver(uc=True, headless=headless)
    regions = None
    try:
        driver.uc_open_with_reconnect(WHOSCORED_URL, 4)
        for _ in range(4):
            try:
                regions = driver.execute_script("return typeof allRegions !== 'undefined' ? allRegions : null;")
            except Exception:  # noqa: BLE001
                regions = None
            if regions:
                break
            try:
                driver.uc_gui_click_captcha()
            except Exception:  # noqa: BLE001
                pass
            driver.sleep(6)
    finally:
        driver.quit()

    if not regions:
        print("  Could not read the competition list; falling back to default names.")
        return dict(DEFAULT_WHOSCORED_NAMES)
    print("  Portuguese competitions on WhoScored:", ", ".join(portugal_tournament_names(regions)))
    found = pick_competitions(regions)
    if "POR-Liga Portugal" not in found:
        found["POR-Liga Portugal"] = DEFAULT_WHOSCORED_NAMES["POR-Liga Portugal"]
    for key, name in found.items():
        print(f"  {key:22s} -> {name}")
    return found


def _collect(ws, key, schedule, now_utc, args, events_dir, files, manifest) -> None:
    """Find the Clássicos in one competition's schedule and copy their event files."""
    if schedule is None or len(schedule) == 0 or "home_team" not in schedule.reset_index().columns:
        print("  no fixtures returned")
        return
    rows = classico_rows(schedule, now_utc)
    if rows.empty:
        print("  no Porto v Benfica match played in these seasons")
        return
    for _, r in rows.iterrows():
        print(f"  found {r['date']:%Y-%m-%d}  {r['home_team']} v {r['away_team']}  (game_id {r['game_id']})")
    if args.list_only:
        return

    ids = [int(g) for g in rows["game_id"]]
    ws.read_events(match_id=ids, force_cache=True, output_fmt=None, on_error="skip")
    for _, r in rows.iterrows():
        src = ws.data_dir / f"events/{r['league']}_{r['season']}/{int(r['game_id'])}.json"
        if not src.is_file():
            print(f"  WARNING: no event file for game {r['game_id']}")
            continue
        data = json.loads(src.read_text(encoding="utf8"))
        if not data or not data.get("events"):
            print(f"  WARNING: empty match centre for game {r['game_id']}")
            continue
        dst = events_dir / f"{int(r['game_id'])}.json"
        shutil.copyfile(src, dst)
        files.append(dst)
        manifest.append(
            {
                "game_id": int(r["game_id"]),
                "competition": key,
                "season": r["season"],
                "date_utc": r["date"].isoformat(),
                "url": f"{WHOSCORED_URL}/Matches/{int(r['game_id'])}/Live",
                **summarise_match(data),
            }
        )


def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    events_dir = out_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    competitions = discover_competitions(args.headless)
    cfg = write_league_dict(competitions, soccerdata_dir() / "config")
    print(f"Registered competitions in {cfg}")

    import soccerdata as sd  # imported after league_dict.json is written

    now_utc = datetime.now(UTC)
    manifest: list[dict] = []
    files: list[Path] = []

    cache_dir = soccerdata_dir() / "data" / "WhoScored"
    for key in competitions:
        print(f"\n== {key}: seasons {', '.join(args.seasons)}")
        purge_empty_cache(cache_dir)
        ws = None
        try:
            ws = sd.WhoScored(leagues=key, seasons=args.seasons, headless=args.headless)
            schedule = ws.read_schedule()
            _collect(ws, key, schedule, now_utc, args, events_dir, files, manifest)
        except Exception as e:  # noqa: BLE001
            print(f"  skipped {key}: {e}")
            if purge_empty_cache(cache_dir):
                print("  (WhoScored returned no data, probably its bot check; empty cache files removed)")
        finally:
            close_reader(ws)

    # matches given by URL (e.g. a cup tie missing from the fixture list)
    known = {m["game_id"] for m in manifest}
    for url in args.url or []:
        mid = match_id_from_url(url)
        if mid in known or args.list_only:
            continue
        print(f"\n== fetching match {mid} from URL")
        dst = events_dir / f"{mid}.json"
        ws, data = None, None
        try:
            ws = sd.WhoScored(leagues="POR-Liga Portugal", seasons=args.seasons, headless=args.headless)
            reader = ws.get(f"{WHOSCORED_URL}/Matches/{mid}/Live", dst, var=MATCH_CENTRE_VAR, no_cache=True)
            data = json.load(reader)
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {e}")
        finally:
            close_reader(ws)
        if not data or not data.get("events"):
            print(f"  WARNING: empty match centre for {url}")
            continue
        files.append(dst)
        manifest.append({"game_id": mid, "competition": "from --url", "season": None, "date_utc": None, "url": url, **summarise_match(data)})

    if args.list_only:
        print("\n--list-only: nothing downloaded.")
        return 0
    if not manifest:
        print("\nNo match data downloaded. Re-run, or pass the WhoScored URLs with --url.")
        return 1

    fetched = {"fetched_at_utc": now_utc.isoformat(), "soccerdata": getattr(sd, "__version__", "?")}
    manifest = [{**m, **fetched} for m in sorted(manifest, key=lambda m: str(m["date_utc"]))]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf8")
    zip_path = build_zip(out_dir, files, manifest)

    print("\nDownloaded:")
    for m in manifest:
        print(
            f"  {str(m['date_utc'])[:10]}  {m['home']} {m['score']} {m['away']}  [{m['competition']}]  {m['n_events']} events, {m['n_passes']} passes"
        )
    print(f"\nWritten: {zip_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seasons", nargs="+", default=["2526", "2627"], help="soccerdata season codes (default: 2526 2627)")
    p.add_argument("--url", nargs="*", help="WhoScored match URLs to fetch directly")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"), help="output folder (default: data/ next to this script)")
    p.add_argument("--list-only", action="store_true", help="only list the matches found")
    p.add_argument("--headless", action="store_true", help="run Chrome headless (often blocked)")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
