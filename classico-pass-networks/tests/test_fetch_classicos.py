"""Offline tests of fetch_classicos.py on synthetic inputs; no browser, no network.

python -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import types
import unittest
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_classicos as fc

REGIONS = [
    {"id": 252, "name": "England", "tournaments": [{"id": 2, "name": "Premier League"}]},
    {
        "id": 177,
        "name": "Portugal",
        "tournaments": [
            {"id": 21, "name": "Liga Portugal"},
            {"id": 99, "name": "Liga Portugal 2"},
            {"id": 77, "name": "Taça de Portugal"},
            {"id": 78, "name": "Taça da Liga"},
            {"id": 79, "name": "Supertaça"},
        ],
    },
]

MATCH = {
    "home": {"name": "Porto"},
    "away": {"name": "Benfica"},
    "ftScore": "3 : 1",
    "startTime": "2026-09-20T20:30:00",
    "venueName": "Estádio do Dragão",
    "referee": {"name": "Miguel Nogueira"},
    "events": [
        {"type": {"displayName": "Pass"}},
        {"type": {"displayName": "Pass"}},
        {"type": {"displayName": "Shot"}},
    ],
}

NOW = datetime(2026, 12, 3, 12, tzinfo=UTC)


def schedule() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "league": "POR-Liga Portugal",
            "season": ["2526", "2526", "2526", "2627", "2627", "2627"],
            "game": list("abcdef"),
            "game_id": [1, 2, 3, 4, 5, 6],
            "home_team": ["Porto", "Benfica", "Sporting", "Porto", "Benfica", "Porto B"],
            "away_team": ["Benfica", "Porto", "Porto", "Benfica", "Porto", "Benfica B"],
            "date": pd.to_datetime(
                [
                    "2025-10-05 16:15",
                    "2026-03-08 18:00",
                    "2025-12-01 20:00",
                    "2026-09-20 19:30",
                    "2027-02-28 20:00",
                    "2026-10-01 18:00",
                ]
            ),
        }
    ).set_index(["league", "season", "game"])


class TestCompetitions(unittest.TestCase):
    def test_picks_portuguese_competitions_by_exact_name(self):
        found = fc.pick_competitions(REGIONS)
        self.assertEqual(found["POR-Liga Portugal"], "Portugal - Liga Portugal")
        self.assertEqual(found["POR-Taca de Portugal"], "Portugal - Taça de Portugal")
        self.assertEqual(found["POR-Taca da Liga"], "Portugal - Taça da Liga")
        self.assertEqual(found["POR-Supertaca"], "Portugal - Supertaça")
        self.assertNotIn("Liga Portugal 2", " ".join(found.values()))

    def test_league_dict_keeps_existing_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            (cfg / "league_dict.json").write_text(json.dumps({"MINE-X": {"FBref": "X"}, "POR-Liga Portugal": {"FBref": "Primeira Liga"}}))
            d = json.loads(fc.write_league_dict(fc.pick_competitions(REGIONS), cfg).read_text())
            self.assertEqual(d["MINE-X"], {"FBref": "X"})
            self.assertEqual(d["POR-Liga Portugal"]["FBref"], "Primeira Liga")
            self.assertEqual(d["POR-Liga Portugal"]["WhoScored"], "Portugal - Liga Portugal")


class TestMatches(unittest.TestCase):
    def test_first_teams_only(self):
        self.assertTrue(fc.is_team("Porto", "porto"))
        self.assertTrue(fc.is_team("FC Porto", "porto"))
        self.assertFalse(fc.is_team("Porto B", "porto"))
        self.assertFalse(fc.is_team("Portimonense", "porto"))
        self.assertTrue(fc.is_team("Benfica", "benfica"))
        self.assertFalse(fc.is_team("Benfica B", "benfica"))

    def test_played_classicos_in_date_order(self):
        rows = fc.classico_rows(schedule(), NOW)
        self.assertEqual(list(rows["game_id"]), [1, 2, 4])

    def test_match_id_from_url(self):
        url = "https://www.whoscored.com/matches/1903331/live/portugal-liga-portugal-2026-2027-porto-benfica"
        self.assertEqual(fc.match_id_from_url(url), 1903331)
        self.assertEqual(fc.match_id_from_url("https://www.whoscored.com/Matches/123/Live"), 123)
        with self.assertRaises(ValueError):
            fc.match_id_from_url("https://www.whoscored.com/Teams/297")

    def test_summary_counts_passes(self):
        s = fc.summarise_match(MATCH)
        self.assertEqual((s["home"], s["away"], s["score"]), ("Porto", "Benfica", "3 : 1"))
        self.assertEqual((s["n_events"], s["n_passes"]), (3, 2))


class TestCache(unittest.TestCase):
    def test_purges_only_empty_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "events").mkdir()
            (root / "tiers.json").write_text("null")
            (root / "matches.html").write_text("")
            (root / "events" / "1.json").write_text(json.dumps(MATCH))
            self.assertEqual(fc.purge_empty_cache(root), 2)
            self.assertEqual([f.name for f in root.rglob("*") if f.is_file()], ["1.json"])
            self.assertEqual(fc.purge_empty_cache(root / "missing"), 0)


class TestCollect(unittest.TestCase):
    def test_copies_non_empty_matches_and_zips_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            for gid, season in [(1, "2526"), (2, "2526"), (4, "2627")]:
                folder = cache / f"events/POR-Liga Portugal_{season}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{gid}.json").write_text(json.dumps(None if gid == 2 else MATCH))
            calls = []
            ws = types.SimpleNamespace(data_dir=cache, read_events=lambda **k: calls.append(k))
            out = Path(tmp) / "out" / "events"
            out.mkdir(parents=True)
            files, manifest = [], []
            args = types.SimpleNamespace(list_only=False)
            fc._collect(ws, "POR-Liga Portugal", schedule(), NOW, args, out, files, manifest)

            self.assertEqual(calls[0]["match_id"], [1, 2, 4])
            self.assertEqual([m["game_id"] for m in manifest], [1, 4])
            names = zipfile.ZipFile(fc.build_zip(out.parent, files, manifest)).namelist()
            self.assertEqual(sorted(names), ["events/1.json", "events/4.json", "manifest.json"])


if __name__ == "__main__":
    unittest.main()
