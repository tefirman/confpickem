# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install -e ".[dev]"        # Install package + dev tools (pytest, black, flake8, mypy)

pytest                         # Run full suite (auto-runs with --cov per pyproject.toml addopts)
pytest tests/test_confidence_pickem_sim.py            # Single test file
pytest tests/test_cli.py::test_optimize_beginning_mode -x   # Single test, stop on first failure
pytest --no-cov                # Skip coverage when iterating quickly

black .                        # Format (line-length 100)
flake8 .                       # Lint (max-line-length 100, ignores E203/W503)
mypy src/confpickem            # Type check
```

CI (`.github/workflows/test.yml`) runs `pytest` across Python 3.10–3.13 on every push/PR to `main`. `conftest.py` prepends `src/` to `sys.path`, so tests import `confpickem` without an editable install.

The console entry points (defined in `[project.scripts]`) all resolve to `main()` in `src/confpickem/cli/`:
- `confpickem` / `confpickem-optimize` → `cli/optimize.py`
- `confpickem-win-probability` → `cli/win_probability.py`
- `confpickem-player-skills` → `cli/player_skills.py`
- `confpickem-season` → `cli/season.py`
- `confpickem-live` → `cli/live.py` (loops `live_tracker.take_snapshot` → `NFL_Week<N>_live.jsonl`)
- `confpickem-app` → `cli/app.py`, launches the Streamlit viewer `live_app.py` over that JSONL (needs the `[app]` extra)

See `CLI_README.md` for full flag documentation. (`README_OPTIMIZATION.md` is stale — it references a deleted `optimize_week1_picks.py`.)

## Architecture

Pipeline: **scrape Yahoo → convert to simulator format → Monte Carlo simulate → optimize confidence assignments**.

### Core modules (`src/confpickem/`)

- **`yahoo_pickem_scraper.py`** — `YahooPickEm(week, league_id, cookies_file)` scrapes three Yahoo pages and exposes them as attributes: `.games` (DataFrame: favorite/underdog, spread, `win_prob`, crowd `*_pick_pct`, crowd `*_confidence`, `home_favorite`, `kickoff_time`), `.players` (DataFrame: per-player `game_N_pick` / `game_N_confidence` columns), `.results` (list of dicts with `winner`). `PageCache` writes HTML + `_meta.json` into `.cache/` with a 1-day expiration.

- **`yahoo_pickem_integration.py`** — bridges scraper → simulator. `convert_yahoo_to_simulator_format(yahoo_data, ignore_results=False)` normalizes everything to **home-team perspective** (Yahoo data is favorite/underdog-relative) and produces the games DataFrame the simulator expects. `run_simulation(yahoo)` is the one-call path used by the Python API examples.

- **`confidence_pickem_sim.py`** — the engine. `Game` and `Player` are dataclasses; `Player` carries three 0–1 behavioral knobs: `skill_level`, `crowd_following`, `confidence_following`. `ConfidencePickEmSimulator`:
  - `add_games_from_dataframe()`, then `simulate_picks(fixed_picks, player_data)` — fully vectorized (NumPy matrices of shape `(num_sims, num_players, num_games)`). `fixed_picks` is `{player_name: {TEAM: confidence_int}}`; `player_data` (from `yahoo.players`) lets midweek runs exclude confidence values already spent on completed games.
  - `simulate_outcomes()` → boolean win matrix; `analyze_results(picks_df, outcomes)` → expected points, win %, game importance.
  - `optimize_picks_analytic(player_name, ...)` — **the CLI default**. Computes P(win) in closed form (Poisson-binomial over a seeded field built by `_build_analytic_field`) and hill-climbs that noise-free objective; runs in seconds. Tuned via `--an-iterations` / `--an-restarts` / `--an-outcomes`. See `docs/optimization-methodology.md`.
  - `compare_slates(player_name, slates, ...)` — scores several full pick sets on the same seeded outcome draws (win probability + `win_std`); backs `--compare-slate`.
  - `standings_analytic(player_data, ...)` — whole-league win % / expected points once everything's locked; backs `--mode locked`.
  - `optimize_picks(player_name, ...)` — **greedy** (`--greedy`): assign highest confidence to the pick that most raises win probability, descending.
  - `optimize_picks_hill_climb(player_name, hc_iterations, hc_restarts, hc_top_n, ...)` — random-restart hill climbing; explores more of the space and reports per-team robustness across the top-N solutions. Writes progress to `hill_climb_checkpoint.txt` between restarts.

- **`live_odds_scraper.py`** — `LiveOddsScraper(odds_api_key)`. Pulls schedule/scores from ESPN's public API and betting lines from **The Odds API** (`ODDS_API_KEY` env var or `--odds-api-key`). `update_odds_with_live_data()` overwrites Yahoo's implied `win_prob` with live-derived probabilities; **falls back to Yahoo data per-game** when the API is unavailable (look for `live_odds_source == 'Yahoo_Fallback'`). `get_espn_predictor(week)` / `apply_espn_predictor(...)` add ESPN's BPI Matchup Predictor (free, no key, refreshed ~daily, absent for finished games) as an `espn_win_prob` column; `--odds-source {vegas,espn,blend}` picks which feeds `win_prob` and `--compare-espn` prints Vegas vs ESPN side by side without changing it.

- **`season_sim.py`** — season-long Monte Carlo (weekly $500 + season $2250/$1000/$500/$250 by total points). `SeasonSimulator.from_standings(yahoo.standings, skills, templates, completed_weeks)` simulates the remaining weeks: slates are *sampled* from finished weeks in `PickEmCache<year>/` (`load_week_templates`), outcomes are shared across players, picks use the same knob model as `simulate_picks` but with noise widened by `SEASON_NOISE_SCALE` plus a persistent per-player edge (`estimate_ability`) and a state-based skipped-week model (`participation_rates`/`infer_active`) — all calibrated against past seasons, see `docs/season-sim-calibration.md` and `scripts/calibrate_season_sim.py`. `compare_slates(..., season_standings=yahoo.standings, completed_weeks=W-1)` uses `slate_season_equity` to add `weekly_dollars`/`season_dollars`/`expected_dollars` (+ paired `season_dollars_se`; gaps under ~2× it are noise). `season_context(player, picks, standings, ...)` returns the Season Outlook (outlook row + league top N) and the week's leverage (`dollars_per_point`, `season_swing`), rendered by `html_report._build_season_section` and `cli/optimize.season_context_lines`. The optimizer itself still maximizes win probability.
- **`html_report.py`** — `generate_html_report(...)` renders the same picks / win-probability / game-importance / standings data `cli/optimize.py` already computes into a single self-contained, styled HTML string. Pure rendering — takes no simulator objects, only the plain dicts/DataFrames the CLI already has in scope. Written alongside the `.txt` report when `--html` is passed.
- **`scripts/backtest_odds_sources.py`** — scores win-probability sources (Yahoo's spread-implied vs ESPN BPI's pre-game number, plus a 50/50 blend) against real results over every cached season in `PickEmCache<year>/`: Brier, log loss, accuracy, calibration, paired-bootstrap gap, blend-weight sweep. ESPN responses cache under `.cache/espn_backtest/`, so reruns are offline. Values are kickoff-time, not midweek.
- **`analyze_player_skills.py`** — parses cached HTML in `PickEmCache<year>/` (per season) into raw per-player hit/miss stats → `player_skills_<year>.json`.
- **`apply_realistic_skills.py`** — combines every `player_skills_<year>.json` in the repo root (exact four-digit years only), converts raw stats to the three 0–1 knobs, fuzzy-matches historical names to the current roster, assigns distribution-sampled skills to unmatched players → `current_player_skills.json`, which `optimize.py` loads automatically if present (else default skills).

### Modes

- `beginning` — all games pending; may synthesize opponents (`--num-opponents`). `--fast` (2000 sims, reduced confidence search) applies only with `--greedy`.
- `midweek` — some games finished or kicked off; locks those to the entry's submitted picks and optimizes the rest over unspent confidence. Requires real `yahoo.players` data. `--fast` and `--num-opponents` are rejected here.
- `locked` — from the first Sunday kickoff Yahoo locks every entry, so there's nothing to optimize: reports league-wide live standings and the remaining games' swing on first place. No prompts (`--player` highlights your row); a game with no team or no confidence scores 0 points for that entrant (matches Yahoo).

`beginning`/`midweek` prompt on stdin for the player, then fixed picks (`TEAM CONF`, or a bare `TEAM` to pin the pick but let the optimizer choose its confidence), so scripted runs pipe both lines in. Project skills in `.claude/skills/`:
- `/picks` — weekly optimizer scenario runs (neutral + all-in on the opener), scored head-to-head.
- `/refresh-skills` — after a week is final: cache it into `PickEmCache<season>/`, re-analyze, recombine every season into `current_player_skills.json`, snapshot, and diff.
- `/release` — version bump + GitHub release (→ PyPI). User-invoked only.
- `/archive-reports` — move finished weeks' `NFL_Week*` reports into `PreviousWeeks/`.

## Repo-specific conventions

- Some cached pages are stale (saved before their games were played: 2024 wk1/wk18, 2025 wk18). `load_week_templates` / `load_season_history` skip any week with more than one winnerless game, so those seasons run 2024 wk2–17 and 2025 wk1–17.

- **Runtime data lives in the repo root and is gitignored**: `cookies.txt` (Mozilla cookie-jar format, Yahoo session, expires in days), `current_player_skills*.json`, `player_skills_*.json`, `PickEmCache*/`, `PreviousWeeks/`, `.cache/`, `hill_climb_checkpoint.txt`, and generated `NFL_Week*_*.txt`/`.html` reports (the latter written next to the `.txt` report when `optimize.py` is run with `--html`). Default league ID is `11465`.
- Packaging uses **hatchling** (not setuptools, despite a leftover `[tool.setuptools]` block). Bump `version` in `pyproject.toml` and `__version__` in `src/confpickem/__init__.py` together. A GitHub **release** triggers `publish.yml` → PyPI.
- `--live-odds` and `--no-cache` both wipe `.cache/` before loading so odds aren't served stale.
- Tests run offline — network-touching code (Yahoo, ESPN, Odds API) is mocked; keep it that way.
