#!/usr/bin/env python
"""Backtest win-probability sources against finished games.

Compares, on the same games:

* **Yahoo** -- the spread-implied favorite win probability from the cached
  ``PickEmCache<year>/confidence_picks_week<N>.html`` pages (a stand-in for the
  betting market, since the Odds API's history is a paid add-on).
* **ESPN BPI** -- the Matchup Predictor's pre-game home win probability from ESPN's
  public core API (``--espn-source predictor``) or the first play of the game's
  win-probability stream (``wp0``). Both are values *at kickoff* -- ESPN doesn't
  expose its earlier midweek runs, so this favors ESPN's freshest information.
* **Blend** -- the 50/50 average, plus the best Brier-minimizing weight.

Scores each source with Brier score, log loss, accuracy and calibration against the
real winners. ESPN responses are cached on disk, so re-runs are fast and offline.

    python scripts/backtest_odds_sources.py                  # every cached season
    python scripts/backtest_odds_sources.py --years 2025 --csv games.csv
"""

import argparse
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confpickem.analyze_player_skills import parse_week_data  # noqa: E402
from confpickem.season_sim import (  # noqa: E402
    MAX_UNRESOLVED,
    _quiet_parse,
    _week_files,
    available_cache_years,
    spread_to_win_prob,
)

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"

# Team-code spellings that differ between Yahoo and ESPN (compared upper-case).
ALIASES = {"WSH": "WAS", "JAC": "JAX", "ARZ": "ARI", "LA": "LAR", "OAK": "LV", "SD": "LAC"}


def norm(team: str) -> str:
    t = str(team).strip().upper()
    return ALIASES.get(t, t)


# ---------------------------------------------------------------------------
# Scoring (pure functions -- covered by tests/test_backtest_odds_sources.py)
# ---------------------------------------------------------------------------


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    """Share of games the source's favored side won (ties at exactly 50% excluded)."""
    decided = p != 0.5
    return float(np.mean((p[decided] > 0.5) == (y[decided] == 1))) if decided.any() else float("nan")


def calibration(p: np.ndarray, y: np.ndarray, edges=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)) -> pd.DataFrame:
    """Reliability table from each game's *favored side's* point of view."""
    q = np.where(p >= 0.5, p, 1 - p)
    won = np.where(p >= 0.5, y, 1 - y)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (q >= lo) & (q < hi)
        if m.any():
            rows.append({"bin": f"{lo:.0%}-{min(hi, 1.0):.0%}", "n": int(m.sum()),
                         "predicted": float(q[m].mean()), "actual": float(won[m].mean())})
    return pd.DataFrame(rows)


def paired_brier_gap(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray,
                     n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Brier(a) - Brier(b) with a paired-bootstrap 95% interval (negative: a better)."""
    d = (p_a - y) ** 2 - (p_b - y) ** 2
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {"gap": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5))}


def best_blend_weight(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray,
                      grid=np.linspace(0, 1, 11)) -> pd.DataFrame:
    """Brier score of ``w * a + (1 - w) * b`` across ``grid``."""
    return pd.DataFrame({"w_a": grid,
                         "brier": [brier(w * p_a + (1 - w) * p_b, y) for w in grid]})


def score_sources(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    y = df["fav_won"].to_numpy(dtype=float)
    rows = []
    for c in cols:
        p = df[c].to_numpy(dtype=float)
        rows.append({"source": c, "n": len(p), "brier": brier(p, y),
                     "log_loss": log_loss(p, y), "accuracy": accuracy(p, y)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Data: cached Yahoo pages + ESPN
# ---------------------------------------------------------------------------


def load_yahoo_games(root: str, years: Optional[List[int]]) -> pd.DataFrame:
    """One row per decided game: year, week, favorite, underdog, yahoo_p (favorite's
    spread-implied win prob), fav_won."""
    rows = []
    for year in years or available_cache_years(root):
        for week, path in _week_files(Path(root) / f"PickEmCache{year}"):
            games, _ = _quiet_parse(parse_week_data, path)
            if not games or sum(1 for g in games if not g.get("winner")) > MAX_UNRESOLVED:
                continue  # page cached before its games were played
            for g in games:
                if not g.get("winner") or g.get("spread") is None:
                    continue
                rows.append({
                    "year": year, "week": week,
                    "favorite": g["favorite"], "underdog": g["underdog"],
                    "yahoo_p": float(spread_to_win_prob([g["spread"]])[0]),
                    "fav_won": int(norm(g["winner"]) == norm(g["favorite"])),
                })
    return pd.DataFrame(rows)


class EspnHistory:
    """Cached ESPN lookups (one JSON file per URL+params, so reruns are offline)."""

    def __init__(self, cache_dir: Path, session: Optional[requests.Session] = None):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()

    def _get(self, url: str, params: Optional[dict] = None) -> Optional[dict]:
        key = re.sub(r"[^A-Za-z0-9]+", "_", url.split("//")[1] + json.dumps(params or {}, sort_keys=True))
        path = self.dir / f"{key[-180:]}.json"
        if path.exists():
            return json.loads(path.read_text())
        try:
            r = self.session.get(url, params=params, timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # missing predictor / network blip -> leave a gap, not a crash
            print(f"  ! {url} {params or ''}: {e}", file=sys.stderr)
            return None
        path.write_text(json.dumps(data))
        return data

    def week_events(self, year: int, week: int) -> List[dict]:
        data = self._get(SCOREBOARD, {"dates": year, "seasontype": 2, "week": week}) or {}
        out = []
        for e in data.get("events", []):
            comp = e["competitions"][0]
            teams = {c["homeAway"]: norm(c["team"]["abbreviation"]) for c in comp["competitors"]}
            out.append({"id": e["id"], "home": teams["home"], "away": teams["away"]})
        return out

    def predictor_home_prob(self, event_id: str) -> Optional[float]:
        data = self._get(f"{CORE}/events/{event_id}/competitions/{event_id}/predictor")
        try:
            stats = {s["name"]: s["value"] for s in data["homeTeam"]["statistics"]}
            return float(stats["gameProjection"]) / 100.0
        except (TypeError, KeyError):
            return None

    def first_play_home_prob(self, event_id: str) -> Optional[float]:
        data = self._get(SUMMARY, {"event": event_id})
        try:
            return float(data["winprobability"][0]["homeWinPercentage"])
        except (TypeError, KeyError, IndexError):
            return None


def attach_espn(games: pd.DataFrame, espn: EspnHistory, workers: int = 8) -> pd.DataFrame:
    """Add espn_pred_p / espn_wp0_p (the *favorite's* chance, Yahoo's frame)."""
    schedule = {}
    for (year, week) in sorted(set(zip(games["year"], games["week"]))):
        for e in espn.week_events(year, week):
            schedule[(year, week, frozenset((e["home"], e["away"])))] = e

    def lookup(row):
        e = schedule.get((row.year, row.week, frozenset((norm(row.favorite), norm(row.underdog)))))
        if e is None:
            return (None, None)
        out = []
        for fn in (espn.predictor_home_prob, espn.first_play_home_prob):
            home_p = fn(e["id"])
            if home_p is None:
                out.append(None)
            else:
                out.append(home_p if e["home"] == norm(row.favorite) else 1.0 - home_p)
        return tuple(out)

    with cf.ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(lookup, games.itertuples()))
    out = games.copy()
    out["espn_pred_p"] = [f[0] for f in found]
    out["espn_wp0_p"] = [f[1] for f in found]
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def report(df: pd.DataFrame, espn_col: str, boot: int) -> str:
    d = df.dropna(subset=["yahoo_p", espn_col]).copy()
    d["blend_p"] = (d["yahoo_p"] + d[espn_col]) / 2.0
    y = d["fav_won"].to_numpy(dtype=float)
    pe, py = d[espn_col].to_numpy(float), d["yahoo_p"].to_numpy(float)
    lines = [f"Games scored: {len(d)}  (of {len(df)} with a result; "
             f"{len(df) - len(d)} lacked an ESPN number)",
             f"Seasons: {', '.join(str(y_) for y_ in sorted(d['year'].unique()))}",
             f"ESPN source: {espn_col}", ""]

    scores = score_sources(d, ["yahoo_p", espn_col, "blend_p"])
    lines += ["OVERALL (lower Brier / log loss is better)",
              scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"), ""]

    gap = paired_brier_gap(pe, py, y, n_boot=boot)
    verdict = ("ESPN better" if gap["hi"] < 0 else "Yahoo better" if gap["lo"] > 0
               else "no clear difference")
    lines += [f"Brier(ESPN) - Brier(Yahoo) = {gap['gap']:+.4f}  "
              f"95% CI [{gap['lo']:+.4f}, {gap['hi']:+.4f}]  -> {verdict}", ""]

    lines += ["BLEND WEIGHT (w = share on ESPN; in-sample, treat as a rough guide)",
              best_blend_weight(pe, py, y).to_string(index=False, float_format=lambda v: f"{v:.4f}"),
              ""]

    by_year = d.groupby("year").apply(
        lambda g: pd.Series({
            "n": len(g),
            "yahoo_brier": brier(g["yahoo_p"].to_numpy(float), g["fav_won"].to_numpy(float)),
            "espn_brier": brier(g[espn_col].to_numpy(float), g["fav_won"].to_numpy(float)),
            "blend_brier": brier(g["blend_p"].to_numpy(float), g["fav_won"].to_numpy(float)),
        }), include_groups=False)
    lines += ["BY SEASON", by_year.to_string(float_format=lambda v: f"{v:.4f}"), ""]

    for name, p in (("Yahoo", py), ("ESPN", pe)):
        lines += [f"CALIBRATION -- {name} (favored side)",
                  calibration(p, y).to_string(index=False, float_format=lambda v: f"{v:.3f}"), ""]

    big = d[(d[espn_col] - d["yahoo_p"]).abs() > 0.15]
    if len(big) >= 5:
        yb, eb = big["yahoo_p"].to_numpy(float), big[espn_col].to_numpy(float)
        yy = big["fav_won"].to_numpy(float)
        lines += [f"BIG DISAGREEMENTS (|ESPN - Yahoo| > 15 pp): {len(big)} games",
                  f"  Brier  Yahoo {brier(yb, yy):.4f}   ESPN {brier(eb, yy):.4f}   "
                  f"blend {brier((yb + eb) / 2, yy):.4f}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="directory holding PickEmCache<year>/ (default: .)")
    ap.add_argument("--years", type=int, nargs="*", help="seasons to include (default: all cached)")
    ap.add_argument("--espn-source", choices=["predictor", "wp0"], default="predictor")
    ap.add_argument("--cache-dir", default=".cache/espn_backtest")
    ap.add_argument("--csv", help="write the per-game table here")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args(argv)

    games = load_yahoo_games(args.root, args.years)
    if games.empty:
        print("No decided games found in PickEmCache<year>/ -- nothing to score.")
        return 1
    print(f"Loaded {len(games)} decided games; fetching ESPN (cached in {args.cache_dir})...",
          file=sys.stderr)
    games = attach_espn(games, EspnHistory(Path(args.cache_dir)))
    if args.csv:
        games.to_csv(args.csv, index=False)
    col = "espn_pred_p" if args.espn_source == "predictor" else "espn_wp0_p"
    print(report(games, col, args.bootstrap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
