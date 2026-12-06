#!/usr/bin/env python
"""
Unified NFL Confidence Pick'Em Optimization CLI

Consolidates all optimization functionality into a single interface:
- Beginning-of-week vs mid-week optimization vs a fully-locked live-standings view
- Analytical Poisson-binomial P(win) optimizer by default (--greedy / --hill-climb opt out)
- Live Vegas odds integration
- Player skill integration

Usage:
  # Beginning of week (all games pending)
  optimize.py --week 10 --mode beginning

  # Mid-week (some games completed / kicked off)
  optimize.py --week 10 --mode midweek

  # Everything's locked -- just show live standings, no optimization
  optimize.py --week 10 --mode locked

  # With live Vegas odds
  optimize.py --week 10 --mode midweek --live-odds --odds-api-key YOUR_KEY

  # Old greedy optimizer (with --fast for a quicker, rougher pass)
  optimize.py --week 10 --mode beginning --greedy --fast
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import json
from datetime import datetime
import shutil

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.confpickem.yahoo_pickem_scraper import YahooPickEm
from src.confpickem.live_odds_scraper import update_odds_with_live_data
from src.confpickem.confidence_pickem_sim import ConfidencePickEmSimulator, Player
from src.confpickem.html_report import generate_html_report, generate_locked_board_html_report


def espn_comparison_lines(games, indent: str = "") -> list:
    """Vegas-vs-ESPN BPI win probabilities per game, from the favorite's side.

    `games` is the frame from update_odds_with_live_data with an espn_win_prob column.
    The "Vegas/Yahoo" column is whatever win_prob held before ESPN touched it, so it is
    only recoverable when odds_source was 'vegas' (comparison-only); otherwise the
    column is win_prob as used and the source tag says which feed it came from.
    """
    lines = [
        f"{indent}{'Favorite':<10}{'Underdog':<10}{'In use':>8}{'ESPN':>8}{'Diff':>8}  Source",
        f"{indent}{'-' * 60}",
    ]
    for _, g in games.iterrows():
        espn = g.get("espn_win_prob")
        if pd.isna(espn):
            lines.append(
                f"{indent}{g['favorite']:<10}{g['underdog']:<10}{g['win_prob']:>8.1%}"
                f"{'n/a':>8}{'':>8}  {g.get('live_odds_source', '')}"
            )
            continue
        lines.append(
            f"{indent}{g['favorite']:<10}{g['underdog']:<10}{g['win_prob']:>8.1%}"
            f"{espn:>8.1%}{(espn - g['win_prob']) * 100:>+7.1f}p  {g.get('live_odds_source', '')}"
        )
    both = games.dropna(subset=["espn_win_prob"])
    if len(both):
        mad = ((both["espn_win_prob"] - both["win_prob"]).abs().mean()) * 100
        lines.append(f"{indent}Mean |ESPN - in use|: {mad:.1f} pp over {len(both)} games")
    return lines


def print_espn_comparison(games) -> None:
    print("\n📊 ESPN BPI vs. win probability in use (favorite's side):")
    for line in espn_comparison_lines(games, indent="   "):
        print(line)


def comparison_lines(comparison_df, indent: str = "") -> list:
    """Render the ``--compare-slate`` table; adds the dollar columns when the
    comparison carries them (``compare_slates(season_standings=...)``)."""
    has_dollars = "expected_dollars" in comparison_df.columns
    head = f"{indent}{'Rank':<6} {'Label':<20} {'Win %':<10} {'Win Std'}"
    if has_dollars:
        head += (
            f"    {'Weekly $':>9} {'Season $':>9} {'Total $':>9} {'Top-4 %':>8} {'Season $ SE':>12}"
        )
    lines = [head, f"{indent}{'-' * (len(head) - len(indent))}"]
    for _, row in comparison_df.iterrows():
        line = (
            f"{indent}{int(row['rank']):<6} {row['label']:<20} "
            f"{row['win_probability']:>6.1%}     {row['win_std']:.4f}"
        )
        if has_dollars:
            line += (
                f"    {row['weekly_dollars']:>9.2f} {row['season_dollars']:>9.2f} "
                f"{row['expected_dollars']:>9.2f} {row['p_season_top4']:>8.1%} "
                f"{row['season_dollars_se']:>12.2f}"
            )
        lines.append(line)
    if has_dollars:
        lines.append(
            f"{indent}Weekly $ = $500 x Win %; Season $ = season-prize equity from a season-long "
            f"sim."
        )
        lines.append(
            f"{indent}Season $ SE = paired std. error vs. the top Win % slate -- gaps in "
            f"Season $ smaller than ~2x this are noise."
        )
    return lines


def adaptive_opener_lines(res, top: int = 8, indent: str = "") -> list:
    """Console / .txt summary of ``ConfidencePickEmSimulator.optimize_opener_adaptive``."""
    jt, jc, _ = res.attrs["joint"]
    best = res.iloc[0]
    row = res[(res["team"] == jt) & (res["conf"] == jc)]
    lines = [
        f"{indent}Opener: {res.attrs['game']} (home win prob {res.attrs['home_win_prob']:.1%})",
        f"{indent}Scored out-of-sample, assuming the rest of the slate is chosen after the "
        f"opener's result.",
        f"{indent}{'Team':<6} {'Conf':>4} {'Adaptive':>9} {'Commit':>8} {'Gain':>7} {'SE':>6}"
        f" {'If win':>8} {'If lose':>8}",
    ]
    for _, r in res.head(top).iterrows():
        lines.append(
            f"{indent}{r['team']:<6} {int(r['conf']):>4} {r['adaptive']:>9.2%} "
            f"{r['commit']:>8.2%} {r['gain'] * 100:>+6.2f}p {r['gain_se'] * 100:>5.2f}p"
            f" {r['p_if_win']:>8.2%} {r['p_if_lose']:>8.2%}"
        )
    lines.append(
        f"{indent}Best opener pick: {best['team']} {int(best['conf'])} "
        f"({best['adaptive']:.2%}); joint-slate pick: {jt} {jc}"
        + (f" ({row.iloc[0]['adaptive']:.2%})" if not row.empty else "")
    )
    lines.append(
        f"{indent}Gain/SE = adaptive minus commit, in percentage points (SE is holdout-only; "
        f"gains of a few hundredths are noise)."
    )
    return lines


def season_context_lines(ctx, indent: str = "") -> list:
    """Console / .txt summary of ``ConfidencePickEmSimulator.season_context``."""
    you = ctx["you"]
    return [
        f"\n{indent}🏆 SEASON OUTLOOK (before this week; weeks 1-{ctx['completed_weeks']} final, "
        f"{ctx['num_sims']:,} sims):",
        f"{indent}   P(1st) {you['p_place_1']:.1%}  P(2nd) {you['p_place_2']:.1%}  "
        f"P(3rd) {you['p_place_3']:.1%}  P(4th) {you['p_place_4']:.1%}  "
        f"P(top 4) {you['p_top4']:.1%}",
        f"{indent}   Expected ${you['exp_dollars']:,.0f} = ${you['exp_weekly_dollars']:,.0f} weekly "
        f"+ ${you['exp_season_dollars']:,.0f} season",
        f"{indent}   This week's leverage: ${ctx['dollars_per_point']:.2f} of season equity per "
        f"point (+/-${ctx['dollars_per_point_se']:.2f}); a 1-SD week (+/-{ctx['week_score_sd']:.0f} "
        f"pts) moves it +/-${abs(ctx['season_swing']):,.0f} -> {ctx['leverage'].upper()} vs. "
        f"the ${ctx['weekly_prize']:,.0f} weekly prize",
    ]


def parse_compare_slate(raw: str) -> tuple:
    """Parse one ``--compare-slate`` value into ``(label, {TEAM: confidence})``.

    Expected format: ``'label:TEAM CONF,TEAM CONF,...'``, e.g.
    ``'manual:KC 16, SF 15, MIN 14'``. Raises ``ValueError`` with a
    human-readable message on malformed input.
    """
    if ":" not in raw:
        raise ValueError(
            f"--compare-slate {raw!r} is missing a label -- expected "
            f"'label:TEAM CONF,TEAM CONF,...'"
        )
    label, picks_str = raw.split(":", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"--compare-slate {raw!r} has an empty label")

    picks = {}
    for pick in picks_str.split(","):
        parts = pick.strip().split()
        if len(parts) != 2:
            raise ValueError(
                f"--compare-slate {raw!r}: could not parse pick {pick.strip()!r} "
                f"(expected 'TEAM CONF')"
            )
        team, conf_str = parts
        try:
            picks[team] = int(conf_str)
        except ValueError:
            raise ValueError(
                f"--compare-slate {raw!r}: confidence {conf_str!r} for {team!r} "
                f"is not an integer"
            )
    return label, picks


def _run_locked_mode(args, yahoo, simulator):
    """--mode locked: every entry is locked, nothing to optimize -- just score
    the board with `standings_analytic` and write the standings + game
    importance report. Missing picks (an entrant who forgot a team or its
    confidence) score 0 points on that game rather than raising, since real
    pools always have stragglers.
    """
    print(f"\n📊 Scoring the board ({len(simulator.games)} games)...")

    filled_players = []
    for _, row in yahoo.players.iterrows():
        name = row['player_name']
        for i, game in enumerate(simulator.games):
            got = simulator._player_game_pick(row, i, game)
            if got is None:
                filled_players.append(name)
                break

    all_names = yahoo.players['player_name'].tolist()
    player_name = None
    if args.player:
        matches = [p for p in all_names if args.player.lower() in p.lower()]
        if len(matches) == 1:
            player_name = matches[0]
        elif len(matches) > 1:
            print(f"❌ Error: --player '{args.player}' matches multiple entrants: {matches}")
            return 1
        else:
            print(f"❌ Error: --player '{args.player}' not found among: {all_names}")
            return 1

    try:
        standings, importance = simulator.standings_analytic(
            yahoo.players, fill_missing=True, player_name=player_name)
    except ValueError as e:
        print(f"❌ Error: {e}")
        return 1

    print(f"\n🏆 LIVE STANDINGS (win_pct sums to {standings.win_pct.sum():.4f}):")
    print(f"   {'Rank':<6} {'Player':<25} {'Win %':<10} {'Locked':<8} {'Exp Points'}")
    print(f"   {'-'*6} {'-'*25} {'-'*10} {'-'*8} {'-'*10}")
    for i, row in enumerate(standings.itertuples(index=False), 1):
        marker = "👉 " if row.player == player_name else "   "
        print(
            f"{marker}{i:<4} {row.player:<25} {row.win_pct:>6.1%}     "
            f"{row.locked_points:>4.0f}     {row.expected_points:>6.1f} pts"
        )

    if player_name:
        your_rank = next(i for i, p in enumerate(standings['player'], 1) if p == player_name)
        print(f"\n📊 Your Position: #{your_rank} of {len(standings)} ({player_name})")

    has_pick_columns = 'win_probability' in importance.columns
    if has_pick_columns:
        print(f"\n🔥 GAME IMPORTANCE ANALYSIS ({player_name}):")
        print("   (Impact on your win probability)")
    else:
        print(f"\n🔥 GAMES THAT STILL SWING FIRST PLACE:")

    for i, (_, row) in enumerate(importance.head(10).iterrows()):
        if has_pick_columns:
            game_desc, pick, conf = row['game'], row['pick'], int(row['points_bid'])
            impact, correct_prob, incorrect_prob = (
                row['total_impact'], row['win_probability'], row['loss_probability'])
            print(
                f"   {i+1:2d}. {game_desc:<20} → {pick:3} ({conf:2d} pts) {impact:+5.1%} "
                f"(Correct: {correct_prob:4.1%}, Wrong: {incorrect_prob:4.1%})"
            )
        else:
            print(
                f"   {row['game']:<20} vegas home: {row['vegas_home_win_pct']:>5.1%}   "
                f"top swing: {row['top_swing']:>5.1%}"
            )

    if filled_players:
        print(
            f"\n⚠️  {len(filled_players)} entrant(s) missing one or more picks "
            f"are scored 0 points on those games (no team or no confidence): "
            f"{', '.join(filled_players)}"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"NFL_Week{args.week}_Locked_{timestamp}.txt"

    with open(filename, "w") as f:
        f.write(f"NFL Week {args.week} Live Standings\n")
        if player_name:
            f.write(f"Player: {player_name}\n")
        f.write(f"Generated: {datetime.now()}\n")
        f.write(f"Mode: LOCKED (every entry locked, no optimization)\n")
        if filled_players:
            f.write(
                f"Missing picks scored as 0 points (no team picked or no "
                f"confidence assigned) for: {', '.join(filled_players)}\n"
            )
        f.write("\n")

        f.write(f"LIVE STANDINGS (win_pct sums to {standings.win_pct.sum():.4f}):\n")
        for i, row in enumerate(standings.itertuples(index=False), 1):
            marker = "-> " if row.player == player_name else "   "
            f.write(
                f"{marker}{i:3d}. {row.player:<25} {row.win_pct:>6.1%}   "
                f"locked: {row.locked_points:>4.0f}   exp: {row.expected_points:>6.1f} pts\n"
            )

        if has_pick_columns:
            f.write(f"\nGAME IMPORTANCE ANALYSIS ({player_name}):\n")
            f.write("(Impact on your win probability)\n\n")
            for i, (_, row) in enumerate(importance.iterrows()):
                f.write(
                    f"{i+1:2d}. {row['game']:<20} -> {row['pick']:3} "
                    f"({int(row['points_bid']):2d} pts) {row['total_impact']:+5.1%} "
                    f"(Correct: {row['win_probability']:4.1%}, "
                    f"Wrong: {row['loss_probability']:4.1%})\n"
                )
        else:
            f.write(f"\nGAMES THAT STILL SWING FIRST PLACE:\n")
            for _, row in importance.iterrows():
                f.write(
                    f"{row['game']:<20} vegas home: {row['vegas_home_win_pct']:>5.1%}   "
                    f"top swing: {row['top_swing']:>5.1%}\n"
                )

    print(f"\n💾 Results saved: {filename}")

    if args.html:
        html_filename = filename.rsplit(".", 1)[0] + ".html"
        html_report = generate_locked_board_html_report(
            week=args.week,
            league_id=args.league_id,
            standings=standings,
            importance=importance,
            player_name=player_name,
            filled_players=filled_players,
        )
        with open(html_filename, "w") as f:
            f.write(html_report)
        print(f"🌐 HTML report saved: {html_filename}")

    print(f"\n✅ Board scored!")
    return 0


def main():
    """Unified optimization CLI"""
    parser = argparse.ArgumentParser(
        description="NFL Confidence Pick'Em Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Beginning of week (analytical optimizer, the default)
  %(prog)s --week 10 --mode beginning

  # Mid-week -- locks games already finished or kicked off
  %(prog)s --week 10 --mode midweek

  # Everything's locked -- just show live standings, no optimization
  %(prog)s --week 10 --mode locked

  # With live Vegas odds
  %(prog)s --week 10 --mode midweek --live-odds

  # Old greedy optimizer, quick pass
  %(prog)s --week 10 --mode beginning --greedy --fast

  # Compare a manual slate against the optimizer's own picks
  %(prog)s --week 10 --mode midweek --compare-slate "manual:KC 16, SF 15, MIN 14"
        """,
    )

    # Required arguments
    parser.add_argument("--week", "-w", type=int, default=3, help="NFL week number (default: 3)")
    parser.add_argument(
        "--league-id", "-l", type=int, default=11465, help="Yahoo league ID (default: 11465)"
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        "-m",
        choices=["beginning", "midweek", "locked"],
        required=True,
        help='Optimization mode: "beginning" (all games pending), "midweek" '
        '(some games completed), or "locked" (every entry is locked -- no '
        'optimization, just live standings + game importance)',
    )

    # Optional features
    parser.add_argument(
        "--live-odds",
        action="store_true",
        help="Use live Vegas odds (requires --odds-api-key or ODDS_API_KEY env var)",
    )
    parser.add_argument("--odds-api-key", "-k", type=str, help="The Odds API key for live odds")
    parser.add_argument(
        "--odds-source",
        choices=["vegas", "espn", "blend"],
        default="vegas",
        help="Where win probabilities come from: 'vegas' (default, needs --live-odds), "
        "'espn' (ESPN BPI Matchup Predictor, no API key; implies --live-odds), or "
        "'blend' (average of both)",
    )
    parser.add_argument(
        "--compare-espn",
        action="store_true",
        help="Print Vegas vs ESPN BPI win probabilities side by side without changing "
        "the probabilities used (implies --live-odds)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quicker, rougher pass for the --greedy optimizer "
        "(beginning mode only; the default analytical "
        "optimizer is already fast so --fast is a no-op there)",
    )
    parser.add_argument(
        "--num-sims", "-n", type=int, help="Number of simulations (overrides defaults)"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Clear cache before loading data (forces fresh fetch)",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Also write an interactive HTML report alongside the .txt report",
    )
    parser.add_argument(
        "--player",
        "-p",
        type=str,
        help="Your entry name (or a substring of it) -- highlights your row "
        "in the standings. Locked mode only; beginning/midweek prompt for "
        "this interactively instead.",
    )

    # Synthetic opponents (for private games outside your Yahoo league)
    parser.add_argument(
        "--num-opponents",
        "-o",
        type=int,
        help="Use N synthetic average opponents instead of real league players. "
        "Useful for optimizing against a small private group.",
    )

    # Optimization algorithm selection. Default is the analytical
    # Poisson-binomial P(win) optimizer (noise-free, best backtest results --
    # see docs/optimization-methodology.md). --greedy / --hill-climb opt out.
    algo_group = parser.add_mutually_exclusive_group()
    algo_group.add_argument(
        "--greedy",
        action="store_true",
        help="Use the greedy sequential optimizer instead of the "
        "default analytical one (faster, weaker in backtest)",
    )
    algo_group.add_argument(
        "--hill-climb",
        action="store_true",
        help="Use the simulation hill-climb optimizer instead of "
        "the default analytical one (slow; reports per-team "
        "robustness across the top-N solutions)",
    )
    parser.add_argument(
        "--analytic", action="store_true", help=argparse.SUPPRESS
    )  # deprecated: analytic is the default
    parser.add_argument(
        "--hc-iterations",
        type=int,
        default=1000,
        help="Hill climbing iterations per restart (default: 1000)",
    )
    parser.add_argument(
        "--hc-restarts", type=int, default=10, help="Hill climbing random restarts (default: 10)"
    )
    parser.add_argument(
        "--hc-top-n",
        type=int,
        default=1000,
        help="Number of top combinations to analyze for summary stats (default: 1000)",
    )
    parser.add_argument(
        "--an-iterations",
        type=int,
        default=400,
        help="Analytic optimizer hill-climb steps per restart (default: 400)",
    )
    parser.add_argument(
        "--an-restarts", type=int, default=10, help="Analytic optimizer random restarts (default: 10)"
    )
    parser.add_argument(
        "--an-outcomes",
        type=int,
        default=6000,
        help="Outcome-vector draws for the analytic P(win) estimate (default: 6000)",
    )
    parser.add_argument(
        "--compare-slate",
        action="append",
        metavar="LABEL:PICKS",
        help="Score a full pick set head-to-head against the optimizer's own "
        "picks on the same analytical field, e.g. "
        '\'manual:KC 16, SF 15, MIN 14\'. Repeatable -- pass multiple times '
        "to compare several slates at once. Reports win_probability and "
        "win_std (how much the slate's fate swings week to week).",
    )

    parser.add_argument(
        "--adaptive-opener",
        action="store_true",
        help="Also value each pick on the next early-locking game (TNF, international, "
        "Thanksgiving) assuming you choose the rest of the slate after its result, "
        "and report it next to the joint-slate pick. Slower (1-4 min). "
        "Beginning/midweek only.",
    )

    parser.add_argument(
        "--compare-objective",
        choices=["win_probability", "expected_dollars"],
        default="win_probability",
        help="How --compare-slate ranks slates. 'expected_dollars' = $500 x win "
        "probability + the slate's effect on season-prize equity ($2250/$1000/"
        "$500/$250) from a season-long simulation. Dollar columns are always "
        "shown when Yahoo standings and PickEmCache<year>/ history are available.",
    )

    args = parser.parse_args()
    if args.odds_source != "vegas" or args.compare_espn:
        args.live_odds = True

    # --analytic is now the default; accept it for back-compat but note it.
    if args.analytic and not (args.greedy or args.hill_climb):
        print("ℹ️  --analytic is now the default; the flag is no longer needed.")

    # Resolve which optimizer to run.
    algo = "greedy" if args.greedy else "hill_climb" if args.hill_climb else "analytic"

    # Validate arguments
    if args.fast and args.mode != "beginning":
        print("❌ Error: --fast mode is only available for beginning-of-week optimization")
        return 1

    # --fast only tunes the greedy simulation path.
    if args.fast and algo != "greedy":
        print(
            "❌ Error: --fast mode only applies to --greedy "
            "(the default analytical optimizer is already fast)."
        )
        return 1

    if args.num_opponents is not None and args.mode != "beginning":
        print("❌ Error: --num-opponents is only available for beginning-of-week optimization")
        print("   (Midweek/locked modes require real player data to track completed games)")
        return 1

    if args.num_opponents is not None and args.num_opponents < 1:
        print("❌ Error: --num-opponents must be at least 1")
        return 1

    if args.adaptive_opener and args.mode == "locked":
        print("❌ Error: --adaptive-opener doesn't apply to --mode locked (nothing to optimize)")
        return 1

    if args.mode == "locked" and (args.greedy or args.hill_climb):
        print("❌ Error: --greedy/--hill-climb don't apply to --mode locked (nothing to optimize)")
        return 1

    if args.player is not None and args.mode != "locked":
        print("❌ Error: --player is only available for --mode locked")
        print("   (beginning/midweek prompt for your player interactively)")
        return 1

    if args.compare_slate and args.mode == "locked":
        print("❌ Error: --compare-slate doesn't apply to --mode locked (nothing to optimize)")
        return 1

    parsed_compare_slates = []
    if args.compare_slate:
        try:
            for raw in args.compare_slate:
                label, picks = parse_compare_slate(raw)
                parsed_compare_slates.append((label, picks))
        except ValueError as e:
            print(f"❌ Error: {e}")
            return 1
        labels = [label for label, _ in parsed_compare_slates]
        if len(labels) != len(set(labels)):
            print("❌ Error: --compare-slate labels must be unique")
            return 1

    # Determine simulation count
    if args.num_sims:
        num_sims = args.num_sims
    elif args.fast:
        num_sims = 2000  # Fast mode uses limited confidence testing
    else:
        num_sims = 2000  # Default

    # Determine confidence range (for optimize_picks)
    confidence_range = 4  # Original scripts all used 4

    # Print banner
    mode_str = {"midweek": "MID-WEEK", "locked": "LOCKED", "beginning": "BEGINNING-OF-WEEK"}[
        args.mode
    ]
    odds_str = " + LIVE ODDS" if args.live_odds else ""
    fast_str = " (FAST MODE)" if args.fast else ""
    algo_str = (
        ""
        if args.mode == "locked"
        else {"analytic": " | ANALYTIC", "hill_climb": " | HILL CLIMB", "greedy": " | GREEDY"}[
            algo
        ]
    )
    algo_label = {
        "analytic": "Analytical P(win)",
        "hill_climb": "Hill Climbing",
        "greedy": "Greedy Sequential",
    }[algo]

    print(f"🎯 NFL PICK OPTIMIZATION - {mode_str}{odds_str}{fast_str}{algo_str}")
    print(f"📅 Week {args.week} | League {args.league_id}")
    print("=" * 60)

    if not Path("cookies.txt").exists():
        print("❌ Missing cookies.txt file")
        print("   Please create cookies.txt with your Yahoo session cookies")
        return 1

    try:
        # Clear cache if requested or if using live odds
        if args.no_cache or args.live_odds:
            cache_dir = Path(".cache")
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                print("🗑️  Cache cleared for fresh data")

        # Load Yahoo data
        print(f"\n📊 Loading Yahoo data for week {args.week}...")
        yahoo = YahooPickEm(week=args.week, league_id=args.league_id, cookies_file="cookies.txt")
        print(f"✅ Loaded {len(yahoo.players)} players, {len(yahoo.games)} games")

        # Check for valid data
        if len(yahoo.games) == 0:
            print("❌ No games found! This usually means:")
            print("   🍪 Your cookies.txt file may be expired")
            print("   🔗 League ID might be incorrect")
            print("   📅 Week number might be wrong")
            return 1

        # Enhanced games with live odds if requested
        enhanced_games = yahoo.games
        live_updates = 0

        if args.live_odds:
            print(f"\n🔄 Fetching live odds (source: {args.odds_source})...")
            enhanced_games = update_odds_with_live_data(
                yahoo.games,
                week=args.week,
                odds_api_key=args.odds_api_key,
                odds_source=args.odds_source,
                compare_espn=args.compare_espn,
            )

            # Count updates
            live_updates = sum(
                1
                for _, game in enhanced_games.iterrows()
                if game.get("live_odds_source", "Yahoo_Fallback") != "Yahoo_Fallback"
            )
            print(f"💡 Updated {live_updates}/{len(enhanced_games)} games with live odds")
            if "espn_win_prob" in enhanced_games.columns:
                print_espn_comparison(enhanced_games)

        # Show game status
        completed_games = [r for r in yahoo.results if r["winner"]]
        remaining_games_count = len(yahoo.games) - len(completed_games)

        print(f"\n🎮 GAME STATUS:")
        print(f"   ✅ {len(completed_games)} completed")
        print(f"   ⏳ {remaining_games_count} remaining")

        if args.mode in ("midweek", "locked") and len(completed_games) > 0:
            print(f"\n🏆 COMPLETED GAMES:")
            for game in completed_games[:5]:  # Show first 5
                winner = game.get("winner", "Unknown")
                print(f"     ✅ {winner} won")
            if len(completed_games) > 5:
                print(f"     ... and {len(completed_games) - 5} more")

        # Setup simulator
        print(f"\n🎲 Setting up {'board' if args.mode == 'locked' else 'optimizer'}...")
        simulator = ConfidencePickEmSimulator(num_sims=num_sims)

        # Convert games to simulator format
        games_data = []

        # DEBUG: Show matchups and probabilities
        print(f"\n🏈 MATCHUP ANALYSIS (Away @ Home):")
        print(f"{'Matchup':<30} {'Favorite':<10} {'Home Win %':<12} {'Spread':<8} {'Home=Fav?'}")
        print("=" * 80)

        for _, game_row in enhanced_games.iterrows():
            favorite, underdog = game_row["favorite"], game_row["underdog"]

            if game_row["home_favorite"]:
                home_team, away_team = favorite, underdog
                home_prob = game_row["win_prob"]
                crowd_home_pct = game_row["favorite_pick_pct"] / 100.0
                home_conf, away_conf = (
                    game_row["favorite_confidence"],
                    game_row["underdog_confidence"],
                )
            else:
                home_team, away_team = underdog, favorite
                home_prob = 1.0 - game_row["win_prob"]
                crowd_home_pct = game_row["underdog_pick_pct"] / 100.0
                home_conf, away_conf = (
                    game_row["underdog_confidence"],
                    game_row["favorite_confidence"],
                )

            # DEBUG: Print each matchup
            matchup = f"{away_team} @ {home_team}"
            is_home_fav = "YES" if game_row["home_favorite"] else "NO"
            spread = game_row.get("spread", 0.0)
            print(
                f"{matchup:<30} {favorite:<10} {home_prob*100:>6.1f}%     {spread:>5.1f}     {is_home_fav}"
            )

            # Determine actual outcome if mid-week or locked mode
            actual_outcome = None
            if args.mode in ("midweek", "locked"):
                for completed in yahoo.results:
                    if completed["winner"]:
                        game_teams = {completed["favorite"], completed["underdog"]}
                        our_teams = {home_team, away_team}
                        if game_teams == our_teams:
                            actual_outcome = completed["winner"] == home_team
                            break

            games_data.append(
                {
                    "home_team": home_team,
                    "away_team": away_team,
                    "vegas_win_prob": home_prob,
                    "crowd_home_pick_pct": crowd_home_pct,
                    "crowd_home_confidence": home_conf,
                    "crowd_away_confidence": away_conf,
                    "week": args.week,
                    "kickoff_time": game_row["kickoff_time"],
                    "actual_outcome": actual_outcome,
                }
            )

        simulator.add_games_from_dataframe(pd.DataFrame(games_data))

        if args.mode == "locked":
            return _run_locked_mode(args, yahoo, simulator)

        # Calculate current standings if mid-week
        current_standings = {}
        your_used_confidence = set()
        your_remaining_confidence = None

        # Check if using synthetic opponents
        if args.num_opponents is not None:
            # Create synthetic average players
            players = []
            # Add "You" as the first player (the one we're optimizing for)
            players.append(
                Player(name="You", skill_level=0.6, crowd_following=0.5, confidence_following=0.5)
            )
            # Add N synthetic opponents with average skills
            for i in range(args.num_opponents):
                players.append(
                    Player(
                        name=f"Opponent {i + 1}",
                        skill_level=0.6,
                        crowd_following=0.5,
                        confidence_following=0.5,
                    )
                )
            simulator.players = players
            print(f"✅ Created {args.num_opponents} synthetic average opponents")
            selected = "You"
        else:
            # Load real players from Yahoo league
            # Load player skills
            try:
                with open("current_player_skills.json", "r") as f:
                    player_skills = json.load(f)
                print("✅ Using realistic player skills from current_player_skills.json")
            except FileNotFoundError:
                print("⚠️  current_player_skills.json not found, using default skills")
                player_skills = {}

            # Add players
            players = []
            for _, player in yahoo.players.iterrows():
                name = player["player_name"]
                if name in player_skills:
                    skill_data = player_skills[name]
                    skill = skill_data["skill_level"]
                    crowd = skill_data["crowd_following"]
                    confidence = skill_data["confidence_following"]
                else:
                    skill, crowd, confidence = 0.6, 0.5, 0.5

                players.append(
                    Player(
                        name=name,
                        skill_level=skill,
                        crowd_following=crowd,
                        confidence_following=confidence,
                    )
                )

            simulator.players = players
            print(f"✅ Added {len(players)} league players")

            if args.mode == "midweek" and len(completed_games) > 0:
                print(f"\n📊 CURRENT STANDINGS (from completed games):")

                for _, player in yahoo.players.iterrows():
                    player_name = player["player_name"]
                    points_earned = 0

                    for i, game in enumerate(simulator.games):
                        if game.actual_outcome is not None:
                            game_num = i + 1
                            pick = player.get(f"game_{game_num}_pick")
                            conf = player.get(f"game_{game_num}_confidence", 0)

                            if pick:
                                if (pick == game.home_team and game.actual_outcome) or (
                                    pick == game.away_team and not game.actual_outcome
                                ):
                                    points_earned += conf

                    current_standings[player_name] = points_earned

                # Show top 10
                sorted_standings = sorted(
                    current_standings.items(), key=lambda x: x[1], reverse=True
                )
                for i, (name, points) in enumerate(sorted_standings[:10], 1):
                    print(f"   {i}. {name}: {points} points")

                if len(sorted_standings) > 10:
                    print(f"   ... and {len(sorted_standings) - 10} more")

            # Player selection
            player_names = [p.name for p in simulator.players]
            print(f"\n👥 Select your player from {len(player_names)} total:")

            for i in range(0, min(15, len(player_names)), 3):
                row_players = player_names[i : i + 3]
                for j, name in enumerate(row_players):
                    current_points = current_standings.get(name, 0) if current_standings else 0
                    print(f"   {i+j+1:2d}. {name:<25} ({current_points} pts)", end="")
                print()

            if len(player_names) > 15:
                print(f"   ... and {len(player_names) - 15} more")

            choice = input(f"\nPlayer (number or name): ").strip()

            # Find player
            selected = None
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(player_names):
                    selected = player_names[idx]
            except ValueError:
                matches = [p for p in player_names if choice.lower() in p.lower()]
                if len(matches) == 1:
                    selected = matches[0]
                else:
                    print(f"❌ Player not found: {choice}")
                    return 1

            print(f"✅ Selected: {selected}")

        # Calculate available confidence levels for mid-week
        if args.mode == "midweek" and len(completed_games) > 0:
            your_player_data = None
            for _, player in yahoo.players.iterrows():
                if player["player_name"] == selected:
                    your_player_data = player
                    break

            if your_player_data is not None:
                for i, game in enumerate(simulator.games):
                    if game.actual_outcome is not None:
                        game_num = i + 1
                        conf = your_player_data.get(f"game_{game_num}_confidence")
                        if conf:
                            your_used_confidence.add(conf)

                all_confidence = set(range(1, len(yahoo.games) + 1))
                your_remaining_confidence = all_confidence - your_used_confidence

                print(f"\n📊 YOUR CONFIDENCE LEVELS:")
                print(f"   Used: {sorted(your_used_confidence)}")
                print(f"   Available: {sorted(your_remaining_confidence)}")

        # Get available teams for remaining games
        available_teams = set()
        remaining_games = []
        all_games = []
        for i, game_sim in enumerate(simulator.games):
            game_row = enhanced_games.iloc[i]
            game_entry = {
                "home": game_sim.home_team,
                "away": game_sim.away_team,
                "spread": float(game_row.get("spread", 0.0)),
                "favorite": game_row.get("favorite"),
                "home_win_prob": float(game_sim.vegas_win_prob),
                "home_pick_pct": float(game_sim.crowd_home_pick_pct),
                "kickoff_time": game_sim.kickoff_time,
            }
            all_games.append(game_entry)
            if game_sim.actual_outcome is None:
                available_teams.add(game_sim.home_team)
                available_teams.add(game_sim.away_team)
                remaining_games.append(game_entry)

        available_teams = sorted(list(available_teams))

        print(f"\n🏈 {len(remaining_games)} GAMES TO OPTIMIZE:")
        for i, game in enumerate(remaining_games[:5], 1):
            print(f"   {i}. {game['away']} @ {game['home']}")
        if len(remaining_games) > 5:
            print(f"   ... and {len(remaining_games) - 5} more")

        # Fixed picks
        print(f"\n📌 Lock in any high-confidence picks, or just a team you want to win?")
        print(f"   Examples: 'SF 16, KC 15, DAL' (DAL's confidence is optimized) "
              f"or just press Enter to optimize all")
        fixed_input = input("Fixed picks: ").strip()

        fixed_picks = None
        if fixed_input:
            fixed_picks = {}
            for pick in fixed_input.split(","):
                try:
                    parts = pick.strip().split()
                    if len(parts) >= 1:
                        team_input = parts[0].strip()
                        # A team with no number pins the team but leaves its
                        # confidence value for the optimizer to choose.
                        conf = int(parts[1]) if len(parts) >= 2 else None

                        matched_team = None
                        for team in available_teams:
                            if team.lower() == team_input.lower():
                                matched_team = team
                                break

                        if matched_team:
                            fixed_picks[matched_team] = conf
                            print(f"✅ {matched_team}" + (f" ({conf} pts)" if conf is not None else " (confidence TBD)"))
                        else:
                            print(f"❌ Team '{team_input}' not available")
                except Exception as e:
                    print(f"⚠️  Could not parse '{pick}': {e}")

            if not fixed_picks:
                fixed_picks = None

        # Calculate time estimate
        games_to_optimize = len(remaining_games)
        if fixed_picks:
            games_to_optimize -= len(fixed_picks)

        time_per_game = 0.03 if args.fast else 0.75
        estimated_minutes = games_to_optimize * time_per_game

        # Run optimization
        print(f"\n🚀 STARTING OPTIMIZATION:")
        print(f"   Mode: {mode_str}")
        print(f"   Algorithm: {algo_label}")
        if args.live_odds:
            print(f"   Live Odds: {live_updates} games updated")
        if algo == "analytic":
            print(
                f"   P(win) draws: {args.an_outcomes:,} | "
                f"hill-climb: {args.an_iterations} iters × {args.an_restarts} restarts"
            )
            estimated_minutes = 0.1 if args.mode == "beginning" else 0.2
        else:
            print(f"   Simulations: {num_sims:,} per evaluation")
        print(f"   Games to optimize: {games_to_optimize}")
        if args.fast:
            print(f"   ⚡ Fast mode: ~85% accuracy, 10x speed")
        if algo == "hill_climb":
            print(
                f"   🔍 Hill climb: {args.hc_iterations} iterations × {args.hc_restarts} restarts"
            )
            # Adjust time estimate for hill climbing
            estimated_minutes = (
                games_to_optimize * time_per_game * args.hc_iterations * args.hc_restarts / 100
            )
        if estimated_minutes >= 1:
            print(
                f"   ⏱️  Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.5:.0f} minutes"
            )
        else:
            print(f"   ⏱️  Estimated time: a few seconds")
        print()

        adaptive_res = None
        if args.adaptive_opener:
            print("🔀 ADAPTIVE OPENER (rest of slate chosen after the opener's result)...")
            try:
                adaptive_res = simulator.optimize_opener_adaptive(
                    selected,
                    iterations=args.an_iterations,
                    n_outcomes=args.an_outcomes,
                    player_data=yahoo.players if args.mode == "midweek" else None,
                    as_of=datetime.now() if args.mode == "midweek" else None,
                )
                for line in adaptive_opener_lines(adaptive_res, indent="   "):
                    print(line)
            except ValueError as e:
                print(f"   ⚠️  Skipped: {e}")
            print()

        try:
            fixed_formatted = {selected: fixed_picks} if fixed_picks else None

            # Initialize summary_stats to None (only hill climb returns this)
            summary_stats = None

            if algo == "analytic":
                # Analytical Poisson-binomial P(win) optimizer - returns just picks.
                # Midweek: pass player_data + as_of=now so the method locks every
                # frozen game (finished OR kicked off) and derives the unspent
                # confidence itself -- once the first Sunday game starts, all
                # picks are locked and your_remaining_confidence (completed-only)
                # would understate what's spent.
                optimal_picks = simulator.optimize_picks_analytic(
                    player_name=selected,
                    fixed_picks=fixed_formatted,
                    iterations=args.an_iterations,
                    restarts=args.an_restarts,
                    n_outcomes=args.an_outcomes,
                    player_data=yahoo.players if args.mode == "midweek" else None,
                    as_of=datetime.now() if args.mode == "midweek" else None,
                    verbose=True,
                )
            elif algo == "hill_climb":
                # Use hill climbing optimizer - returns (picks, summary_stats)
                optimal_picks, summary_stats = simulator.optimize_picks_hill_climb(
                    player_name=selected,
                    fixed_picks=fixed_formatted,
                    iterations=args.hc_iterations,
                    restarts=args.hc_restarts,
                    available_points=your_remaining_confidence if args.mode == "midweek" else None,
                    player_data=yahoo.players,
                    top_n=args.hc_top_n,
                )
            else:
                # Use greedy optimizer - returns just picks
                optimal_picks = simulator.optimize_picks(
                    player_name=selected,
                    fixed_picks=fixed_formatted,
                    confidence_range=confidence_range,
                    available_points=your_remaining_confidence if args.mode == "midweek" else None,
                    player_data=yahoo.players,
                )

            if optimal_picks:
                print("\n🏆 OPTIMIZATION RESULTS:")
                print("=" * 60)

                # Performance analysis
                optimal_fixed = {selected: optimal_picks}
                optimal_stats = simulator.simulate_all(optimal_fixed, player_data=yahoo.players)
                random_stats = simulator.simulate_all({}, player_data=yahoo.players)

                opt_win = optimal_stats["win_pct"][selected]
                rand_win = random_stats["win_pct"][selected]

                # Lead with the analytic P(win) -- the same calculation the optimizer
                # maximizes and --compare-slate scores with -- so the headline matches
                # the comparison table. The Monte Carlo above re-draws a noisier opponent
                # field and runs several points higher; it still feeds the standings table.
                try:
                    headline = simulator.headline_win_probabilities(
                        selected,
                        optimal_picks,
                        player_data=yahoo.players if args.mode == "midweek" else None,
                        as_of=datetime.now() if args.mode == "midweek" else None,
                        n_outcomes=args.an_outcomes,
                    )
                    opt_win, rand_win = headline["optimized"], headline["baseline"]
                except Exception as e:
                    print(f"   ⚠️  Analytic win probability unavailable ({e}); using Monte Carlo")

                print(f"📈 Win Probability:")
                print(f"   🎯 Optimized strategy: {opt_win:.1%}")
                print(f"   🎲 Your usual style: {rand_win:.1%}")
                print(f"   💪 Advantage: +{(opt_win - rand_win)*100:.1f} percentage points")

                # Show simulated final standings
                print(f"\n📊 SIMULATED FINAL STANDINGS (with your optimized picks):")
                print(f"   Based on {num_sims:,} Monte Carlo simulations of remaining games")
                print("   (Win % here is a noisier, higher estimate than the analytic one above)")
                print()

                # Calculate number of remaining games to determine what portion is projected
                num_remaining = sum(1 for g in simulator.games if g.actual_outcome is None)
                num_completed = len(simulator.games) - num_remaining

                # Get all players' win probabilities and calculate total expected points
                all_win_probs = []
                for player_name in optimal_stats["win_pct"].index:
                    win_pct = optimal_stats["win_pct"][player_name]

                    # The simulation returns expected points for ALL games (completed + remaining)
                    # We need to show: current actual points + expected remaining points
                    simulated_total = optimal_stats["expected_points"][player_name]

                    # Current points from completed games
                    current_pts = current_standings.get(player_name, 0) if current_standings else 0

                    # For mid-week: show total expected (which is already calculated correctly)
                    # For beginning of week: simulated_total is the full expected
                    total_expected = simulated_total

                    all_win_probs.append(
                        {
                            "player": player_name,
                            "win_pct": win_pct,
                            "total_expected": total_expected,
                            "current_pts": current_pts,
                            "is_you": player_name == selected,
                        }
                    )

                # Sort by win probability
                all_win_probs.sort(key=lambda x: x["win_pct"], reverse=True)

                # Display top contenders and your position
                if args.mode == "midweek" and current_standings:
                    print(
                        f"   {'Rank':<6} {'Player':<25} {'Win %':<10} {'Total Exp':<12} {'Current':<10} {'Remaining'}"
                    )
                    print(f"   {'-'*6} {'-'*25} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
                else:
                    print(f"   {'Rank':<6} {'Player':<25} {'Win %':<10} {'Exp Points'}")
                    print(f"   {'-'*6} {'-'*25} {'-'*10} {'-'*12}")

                for i, player_data in enumerate(all_win_probs[:25], 1):
                    player_name = player_data["player"]
                    win_pct = player_data["win_pct"]
                    total_exp = player_data["total_expected"]
                    current_pts = player_data["current_pts"]
                    remaining_exp = total_exp - current_pts

                    marker = "👉 " if player_data["is_you"] else "   "

                    if args.mode == "midweek" and current_standings:
                        print(
                            f"{marker}{i:<4} {player_name:<25} {win_pct:>6.1%}     {total_exp:>6.1f} pts    {current_pts:>4.0f} pts   +{remaining_exp:>5.1f}"
                        )
                    else:
                        print(
                            f"{marker}{i:<4} {player_name:<25} {win_pct:>6.1%}     {total_exp:>6.1f} pts"
                        )

                if len(all_win_probs) > 25:
                    print(f"   ... and {len(all_win_probs) - 25} more players")

                    # If you're not in top 25, show your position
                    your_rank = next(
                        (i + 1 for i, p in enumerate(all_win_probs) if p["is_you"]), None
                    )
                    if your_rank and your_rank > 25:
                        your_data = next(p for p in all_win_probs if p["is_you"])
                        total_exp = your_data["total_expected"]
                        current_pts = your_data["current_pts"]
                        remaining_exp = total_exp - current_pts
                        print()
                        if args.mode == "midweek" and current_standings:
                            print(
                                f"👉 {your_rank:<4} {selected:<25} {your_data['win_pct']:>6.1%}     {total_exp:>6.1f} pts    {current_pts:>4.0f} pts   +{remaining_exp:>5.1f}"
                            )
                        else:
                            print(
                                f"👉 {your_rank:<4} {selected:<25} {your_data['win_pct']:>6.1%}     {total_exp:>6.1f} pts"
                            )

                # Initialize midweek tracking variables
                your_rank = None
                your_points = None

                if args.mode == "midweek" and current_standings:
                    your_points = current_standings.get(selected, 0)
                    sorted_standings = sorted(
                        current_standings.items(), key=lambda x: x[1], reverse=True
                    )
                    your_rank = next(
                        i for i, (n, _) in enumerate(sorted_standings, 1) if n == selected
                    )
                    print(f"\n📊 Current Position:")
                    print(f"   Rank: #{your_rank}")
                    print(f"   Points from completed: {your_points}")

                print(f"\n🎯 OPTIMIZED PICKS:")
                sorted_picks = sorted(optimal_picks.items(), key=lambda x: x[1], reverse=True)

                for team, conf in sorted_picks:
                    # Find opponent
                    opponent = "Unknown"
                    is_remaining = False
                    for game in remaining_games:
                        if team in [game["home"], game["away"]]:
                            opponent = game["away"] if team == game["home"] else game["home"]
                            is_remaining = True
                            break

                    status = "📅" if is_remaining else "✅"
                    print(f"   {conf:2d}. {team} vs {opponent} {status}")

                # Game importance
                print(f"\n🔥 GAME IMPORTANCE ANALYSIS:")
                print("   (Impact on your win probability)")

                try:
                    # For game importance, we need ALL picks (completed + optimized)
                    # Build complete picks dictionary for this player
                    complete_picks = optimal_picks.copy()

                    # Add completed game picks from player_data if in midweek mode
                    if args.mode == "midweek" and yahoo.players is not None:
                        player_row = yahoo.players[yahoo.players["player_name"] == selected]
                        if not player_row.empty:
                            # Iterate through games to find completed ones
                            for game_idx, game in enumerate(simulator.games):
                                if game.actual_outcome is not None:  # Completed game
                                    # Yahoo data uses game_N_pick and game_N_confidence columns
                                    pick_col = f"game_{game_idx+1}_pick"
                                    conf_col = f"game_{game_idx+1}_confidence"

                                    if (
                                        pick_col in yahoo.players.columns
                                        and conf_col in yahoo.players.columns
                                    ):
                                        picked_team = player_row[pick_col].values[0]
                                        confidence = player_row[conf_col].values[0]

                                        if (
                                            pd.notna(picked_team)
                                            and pd.notna(confidence)
                                            and confidence > 0
                                        ):
                                            complete_picks[picked_team] = int(confidence)

                    complete_fixed = {selected: complete_picks}

                    importance_df = simulator.assess_game_importance(
                        player_name=selected, fixed_picks=complete_fixed, player_data=yahoo.players
                    )

                    importance_sorted = importance_df.sort_values("total_impact", ascending=False)

                    for i, (_, row) in enumerate(importance_sorted.head(8).iterrows()):
                        game_desc = row["game"]
                        pick = row["pick"]
                        conf = int(row["points_bid"])
                        importance = row["total_impact"]
                        correct_prob = row["win_probability"]
                        incorrect_prob = row["loss_probability"]

                        # Check if remaining
                        away_team, home_team = game_desc.split("@")
                        is_remaining = any(
                            set([home_team, away_team]) == set([g["home"], g["away"]])
                            for g in remaining_games
                        )
                        status = "📅" if is_remaining else "✅"

                        print(
                            f"   {i+1:2d}. {game_desc:<20} → {pick:3} ({conf:2d} pts) {importance:+5.1%} (Correct: {correct_prob:4.1%}, Wrong: {incorrect_prob:4.1%}) {status}"
                        )

                except Exception as e:
                    print(f"   ⚠️  Could not calculate: {e}")

                # Compare user-supplied slates against the optimizer's own picks
                comparison_df = None
                if parsed_compare_slates:
                    print(f"\n⚖️  SLATE COMPARISON:")
                    try:
                        slates_to_compare = {"optimized": optimal_picks}
                        slates_to_compare.update(dict(parsed_compare_slates))
                        season_kwargs = {}
                        standings = getattr(yahoo, "standings", None)
                        if standings is not None and len(standings) > 0:
                            from src.confpickem.season_sim import load_week_templates

                            templates = load_week_templates()
                            if templates:
                                season_kwargs = dict(
                                    season_standings=standings,
                                    completed_weeks=args.week - 1,
                                    week_templates=templates,
                                )
                            else:
                                print("   ℹ️  No PickEmCache<year>/ history found -- skipping dollars")
                        compare_args = dict(
                            player_name=selected,
                            slates=slates_to_compare,
                            player_data=yahoo.players if args.mode == "midweek" else None,
                            as_of=datetime.now() if args.mode == "midweek" else None,
                            n_outcomes=args.an_outcomes,
                        )
                        try:
                            comparison_df = simulator.compare_slates(
                                **compare_args,
                                objective=args.compare_objective
                                if season_kwargs
                                else "win_probability",
                                **season_kwargs,
                            )
                        except Exception as e:
                            if not season_kwargs:
                                raise
                            # Don't lose the win-probability table over the dollars add-on.
                            print(f"   ⚠️  Dollar valuation unavailable ({e}); win % only")
                            comparison_df = simulator.compare_slates(**compare_args)
                        for line in comparison_lines(comparison_df, indent="   "):
                            print(line)
                    except ValueError as e:
                        print(f"   ⚠️  Could not compare slates: {e}")
                        comparison_df = None

                # Season-long picture: outlook + how much this week moves it
                season_ctx = None
                standings = getattr(yahoo, "standings", None)
                if standings is not None and len(standings) > 0 and args.mode != "locked":
                    try:
                        from src.confpickem.season_sim import load_week_templates

                        templates = load_week_templates()
                        if templates:
                            season_ctx = simulator.season_context(
                                selected,
                                optimal_picks,
                                standings,
                                completed_weeks=args.week - 1,
                                week_templates=templates,
                                player_data=yahoo.players if args.mode == "midweek" else None,
                                as_of=datetime.now() if args.mode == "midweek" else None,
                                n_outcomes=args.an_outcomes,
                            )
                    except Exception as e:
                        print(f"\n   ⚠️  Season outlook unavailable: {e}")
                if season_ctx is not None:
                    for line in season_context_lines(season_ctx):
                        print(line)

                # Display summary statistics if available (from hill climbing)
                if summary_stats is not None and len(summary_stats) > 0:
                    print(f"\n📊 PICK ROBUSTNESS ANALYSIS:")
                    print(
                        f"   Frequency each team appears in top {len(summary_stats)} combinations"
                    )
                    print()
                    print(
                        f"   {'Team':<8} {'Frequency':<14} {'Avg':<6} {'Med':<6} {'Std':<6} {'Range':<8} {'Signal'}"
                    )
                    print(f"   {'-'*8} {'-'*14} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*20}")

                    for _, row in summary_stats.head(20).iterrows():
                        team = row["team"]
                        freq = row["frequency"]
                        avg_conf = row["avg_confidence"]
                        med_conf = row["median_confidence"]
                        std_conf = row["std_confidence"]
                        min_conf = row["min_confidence"]
                        max_conf = row["max_confidence"]

                        # Determine signal strength
                        if freq > 0.9:
                            signal = "🔒 Lock it in"
                        elif freq > 0.7:
                            signal = "✅ Very confident"
                        elif freq > 0.5:
                            signal = "👍 Confident"
                        elif freq > 0.3:
                            signal = "🤔 Moderate"
                        else:
                            signal = "⚠️  Uncertain"

                        # Check if this team is in optimal picks
                        in_optimal = "→" if team in optimal_picks else " "

                        print(
                            f"   {team:<8} {freq:>6.1%} ({row['appearances']:>4})  {avg_conf:>5.1f} {med_conf:>5.1f} {std_conf:>5.2f}  {min_conf:.0f}-{max_conf:.0f}    {signal} {in_optimal}"
                        )

                    if len(summary_stats) > 20:
                        print(f"\n   ... and {len(summary_stats) - 20} more teams analyzed")

                    print(f"\n   Legend:")
                    print(f"   → = Team in final optimized picks")
                    print(f"   🔒 = Appears in >90% of top solutions (very stable pick)")
                    print(f"   ✅ = Appears in >70% of top solutions (confident pick)")
                    print(f"   Std = Standard deviation (lower = more consistent point assignment)")

                # Copy-paste format
                print(f"\n📋 COPY-PASTE FORMAT:")
                paste_format = ", ".join(f"{team} {conf}" for team, conf in sorted_picks)
                print(f"   {paste_format}")

                # Save results
                mode_suffix = "MidWeek" if args.mode == "midweek" else "BeginningWeek"
                odds_suffix = (
                    "_LiveOdds" if args.live_odds and args.odds_source == "vegas"
                    else f"_{args.odds_source.capitalize()}Odds" if args.live_odds else ""
                )
                fast_suffix = "_Fast" if args.fast else ""
                algo_suffix = {
                    "analytic": "_Analytic",
                    "hill_climb": "_HillClimb",
                    "greedy": "_Greedy",
                }[algo]
                timestamp = datetime.now().strftime("%Y%m%d_%H%M")
                safe_name = selected.replace(" ", "_").replace("/", "_")
                filename = f"NFL_Week{args.week}_{mode_suffix}{odds_suffix}{fast_suffix}{algo_suffix}_{safe_name}_{timestamp}.txt"

                with open(filename, "w") as f:
                    f.write(f"NFL Week {args.week} Optimized Picks\n")
                    f.write(f"Player: {selected}\n")
                    f.write(f"Generated: {datetime.now()}\n")
                    f.write(f"Mode: {mode_str}{odds_suffix}{fast_suffix}\n")
                    f.write(f"Algorithm: {algo_label}\n")
                    if algo == "analytic":
                        f.write(
                            f"Analytic params: {args.an_outcomes} P(win) draws, "
                            f"{args.an_iterations} iterations × {args.an_restarts} restarts\n"
                        )
                    elif algo == "hill_climb":
                        f.write(
                            f"Hill climb params: {args.hc_iterations} iterations × {args.hc_restarts} restarts\n"
                        )
                    if algo != "analytic":
                        f.write(f"Simulations: {num_sims:,}\n")
                    if args.live_odds:
                        f.write(f"Live odds updates: {live_updates}/{len(enhanced_games)} games\n")
                    f.write(f"Win probability: {opt_win:.1%}\n")
                    f.write(f"Advantage: +{(opt_win - rand_win)*100:.1f} pp\n")
                    if args.mode == "midweek" and your_rank is not None:
                        f.write(f"Current rank: #{your_rank}\n")
                        f.write(f"Current points: {your_points}\n")
                    f.write("\n")

                    f.write("OPTIMIZED PICKS:\n")
                    for team, conf in sorted_picks:
                        f.write(f"{conf:2d}. {team}\n")

                    # Write game importance analysis if available
                    try:
                        if "importance_sorted" in locals():
                            f.write(f"\nGAME IMPORTANCE ANALYSIS:\n")
                            f.write("(Impact on your win probability)\n\n")
                            for i, (_, row) in enumerate(importance_sorted.iterrows()):
                                game_desc = row["game"]
                                pick = row["pick"]
                                conf = int(row["points_bid"])
                                importance = row["total_impact"]
                                correct_prob = row["win_probability"]
                                incorrect_prob = row["loss_probability"]

                                # Check if remaining
                                away_team, home_team = game_desc.split("@")
                                is_remaining = any(
                                    set([home_team, away_team]) == set([g["home"], g["away"]])
                                    for g in remaining_games
                                )
                                status = "[REMAINING]" if is_remaining else "[COMPLETE]"

                                f.write(
                                    f"{i+1:2d}. {game_desc:<20} -> {pick:3} ({conf:2d} pts) {importance:+5.1%} "
                                    f"(Correct: {correct_prob:4.1%}, Wrong: {incorrect_prob:4.1%}) {status}\n"
                                )
                    except Exception as e:
                        f.write(f"\nGame importance analysis: Could not calculate ({e})\n")

                    # Write slate comparison if available
                    if comparison_df is not None and len(comparison_df) > 0:
                        f.write(f"\nSLATE COMPARISON:\n")
                        for line in comparison_lines(comparison_df):
                            f.write(line + "\n")

                    if adaptive_res is not None:
                        f.write("\nADAPTIVE OPENER:\n")
                        for line in adaptive_opener_lines(adaptive_res):
                            f.write(line + "\n")

                    if season_ctx is not None:
                        for line in season_context_lines(season_ctx):
                            f.write(line.replace("🏆 ", "") + "\n")

                    # Write summary statistics if available
                    if summary_stats is not None and len(summary_stats) > 0:
                        f.write(f"\nPICK ROBUSTNESS ANALYSIS:\n")
                        f.write(
                            f"Frequency each team appears in top solutions from hill climbing\n\n"
                        )
                        f.write(
                            f"{'Team':<10} {'Frequency':<12} {'Count':<8} {'Avg':<8} {'Median':<8} {'Std':<8} {'Range':<10} {'Signal'}\n"
                        )
                        f.write(
                            f"{'-'*10} {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*20}\n"
                        )

                        for _, row in summary_stats.iterrows():
                            team = row["team"]
                            freq = row["frequency"]
                            appearances = row["appearances"]
                            avg_conf = row["avg_confidence"]
                            med_conf = row["median_confidence"]
                            std_conf = row["std_confidence"]
                            min_conf = row["min_confidence"]
                            max_conf = row["max_confidence"]

                            # Determine signal strength
                            if freq > 0.9:
                                signal = "Lock it in"
                            elif freq > 0.7:
                                signal = "Very confident"
                            elif freq > 0.5:
                                signal = "Confident"
                            elif freq > 0.3:
                                signal = "Moderate"
                            else:
                                signal = "Uncertain"

                            in_optimal = "*" if team in optimal_picks else " "

                            f.write(
                                f"{team:<10} {freq:>6.1%}       {appearances:>5}   {avg_conf:>5.1f}    {med_conf:>5.1f}    {std_conf:>5.2f}    {min_conf:.0f}-{max_conf:.0f}      {signal} {in_optimal}\n"
                            )

                        f.write(f"\n* = Team in final optimized picks\n")
                        f.write(
                            f"Std = Standard deviation (lower = more consistent point assignment)\n"
                        )

                    f.write(f"\nCOPY-PASTE FORMAT:\n")
                    f.write(f"{paste_format}\n")

                print(f"\n💾 Results saved: {filename}")

                if args.html:
                    html_filename = filename.rsplit(".", 1)[0] + ".html"
                    html_report = generate_html_report(
                        week=args.week,
                        league_id=args.league_id,
                        player_name=selected,
                        mode=args.mode,
                        algo_label=algo_label,
                        sorted_picks=sorted_picks,
                        remaining_games=remaining_games,
                        all_games=all_games,
                        opt_win=opt_win,
                        rand_win=rand_win,
                        importance_sorted=(
                            importance_sorted if "importance_sorted" in locals() else None
                        ),
                        all_win_probs=all_win_probs,
                        current_standings=current_standings,
                        your_rank=your_rank,
                        your_points=your_points,
                        num_remaining_games=num_remaining,
                        total_games=len(simulator.games),
                        summary_stats=summary_stats,
                        comparison_df=comparison_df,
                        season_context=season_ctx,
                    )
                    with open(html_filename, "w") as f:
                        f.write(html_report)
                    print(f"🌐 HTML report saved: {html_filename}")

                print(f"\n✅ Optimization complete!")

            else:
                print("❌ Optimization failed")
                return 1

        except Exception as e:
            print(f"❌ Optimization error: {e}")
            import traceback

            traceback.print_exc()
            return 1

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
