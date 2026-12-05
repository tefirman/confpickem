#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   confidence_pickem_sim.py
@Time    :   2024/12/07 13:38:47
@Author  :   Taylor Firman
@Version :   v0.1
@Contact :   tefirman@gmail.com
@Desc    :   Simulation script for NFL Confidence Pick 'Em groups
'''

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import scipy
from datetime import datetime

@dataclass
class Game:
    home_team: str
    away_team: str 
    vegas_win_prob: float
    crowd_home_pick_pct: float
    crowd_home_confidence: float
    crowd_away_confidence: float
    week: int
    kickoff_time: datetime  # Add kickoff time
    actual_outcome: Optional[bool] = None
    picks_locked: bool = False  # Whether picks have been revealed

@dataclass 
class Player:
    name: str
    skill_level: float  # 0-1 scale
    crowd_following: float  # 0-1 scale
    confidence_following: float  # 0-1 scale

class ConfidencePickEmSimulator:
    def __init__(self, num_sims: int = 10000):
        if num_sims <= 0:
            raise ValueError("Number of simulations must be positive")
        self.num_sims = num_sims
        self.games: List[Game] = []
        self.players: List[Player] = []
        
    def add_games_from_dataframe(self, games_df: pd.DataFrame):
        """Load games from a pandas DataFrame for efficient bulk loading"""
        for _, row in games_df.iterrows():
            self.games.append(Game(
                home_team=row['home_team'],
                away_team=row['away_team'],
                vegas_win_prob=row['vegas_win_prob'],
                crowd_home_pick_pct=row['crowd_home_pick_pct'],
                crowd_home_confidence=row['crowd_home_confidence'],
                crowd_away_confidence=row['crowd_away_confidence'],
                week=row['week'],
                kickoff_time=row['kickoff_time'],
                actual_outcome=row.get('actual_outcome', None)
            ))

    def simulate_picks(self, fixed_picks: Dict[str, Dict[str, int]] = None, 
                      player_data: pd.DataFrame = None) -> pd.DataFrame:
        """Vectorized simulation of all picks and confidence points
        
        Args:
            fixed_picks: Dictionary mapping player names to their fixed picks.
                Structure: {
                    'Player Name': {
                        'SF': 16,  # Team abbreviation -> confidence points
                        'KC': 15,
                        # etc...
                    }
                }
                If player name is not in fixed_picks, all their picks will be simulated.
                For players in fixed_picks, any teams not specified will be simulated.
            player_data: DataFrame from yahoo.players with actual pick data for completed games.
                Used to calculate each player's already-used confidence levels.
        """
        num_games = len(self.games)
        if num_games == 0:
            raise ValueError("No games loaded for simulation")
        num_players = len(self.players)
        if num_players == 0:
            raise ValueError("No players loaded for simulation")
        
        # Calculate each player's used confidence levels from completed games
        player_used_confidence = {}
        if player_data is not None:
            for _, player_row in player_data.iterrows():
                player_name = player_row['player_name']
                used_confidence = set()
                
                # Check each game to see if it's completed and get confidence used
                for i, game in enumerate(self.games):
                    if game.actual_outcome is not None:  # Completed game
                        game_num = i + 1
                        pick = player_row.get(f'game_{game_num}_pick')
                        confidence = player_row.get(f'game_{game_num}_confidence')
                        
                        if pick and confidence and not pd.isna(confidence):
                            used_confidence.add(int(confidence))
                
                player_used_confidence[player_name] = used_confidence
        fixed_picks = fixed_picks or {}
        
        # Validate fixed picks
        for player_name, picks in fixed_picks.items():
            # Validate player exists
            if player_name not in [p.name for p in self.players]:
                raise ValueError(f"Fixed picks specified for unknown player: {player_name}")
            
            # Validate teams exist
            game_teams = set()
            for game in self.games:
                game_teams.add(game.home_team)
                game_teams.add(game.away_team)
                
            for team in picks.keys():
                if team not in game_teams:
                    raise ValueError(f"Fixed pick specified for unknown team: {team}")
                    
            # Validate confidence points
            for points in picks.values():
                if not isinstance(points, int) or points < 1 or points > num_games:
                    raise ValueError(f"Invalid confidence points: {points}. Must be between 1 and {num_games}")

        # Create matrices for efficient computation
        vegas_probs = np.array([g.vegas_win_prob for g in self.games])
        crowd_pcts = np.array([g.crowd_home_pick_pct for g in self.games])
        crowd_home_conf = np.array([g.crowd_home_confidence for g in self.games])
        crowd_away_conf = np.array([g.crowd_away_confidence for g in self.games])
        
        # Player characteristics matrices
        skill_levels = np.array([p.skill_level for p in self.players])
        crowd_following = np.array([p.crowd_following for p in self.players])
        conf_following = np.array([p.confidence_following for p in self.players])
        
        # Simulate picks for all players at once
        picks = np.zeros((self.num_sims, num_players, num_games))
        confidence = np.zeros((self.num_sims, num_players, num_games))
        
        for sim in range(self.num_sims):
            # Calculate pick probabilities
            base_probs = vegas_probs.reshape(1, -1) * (1 - crowd_following.reshape(-1, 1)) + \
                        crowd_pcts.reshape(1, -1) * crowd_following.reshape(-1, 1)
            
            # Add skill-based noise
            noise = np.random.normal(0, 0.1, (num_players, num_games)) * \
                   (1 - skill_levels.reshape(-1, 1))
            # pick_probs = np.clip(base_probs + noise, 0.1, 0.9)
            pick_probs = np.clip(base_probs + noise, 0.0, 1.0)
            
            # Generate picks
            picks[sim] = np.random.random((num_players, num_games)) < pick_probs
            
            # Calculate confidence points
            for p, player in enumerate(self.players):
                player_picks = picks[sim, p]
                
                # Get relevant confidence values based on picks
                chosen_conf = np.where(player_picks, 
                                     crowd_home_conf,
                                     crowd_away_conf)
                opposing_conf = np.where(player_picks,
                                       crowd_away_conf, 
                                       crowd_home_conf)
                
                # Calculate confidence scores
                conf_diff = (chosen_conf - opposing_conf) / (chosen_conf + opposing_conf)
                vegas_conf = np.abs(vegas_probs - 0.5) * 2 * num_games
                
                # Blend signals
                blended_conf = chosen_conf * (1 + conf_diff) * conf_following[p] + \
                             vegas_conf * (1 - conf_following[p])
                
                # Add skill-based noise
                noise = np.random.normal(0, 2, num_games) * (1 - skill_levels[p])
                final_conf = np.clip(blended_conf + noise, 1, num_games)
                
                # Get available confidence levels for this player (accounting for completed games)
                player_name = player.name
                used_conf = player_used_confidence.get(player_name, set())
                available_conf = set(range(1, num_games + 1)) - used_conf
                
                # Only rank games that haven't been completed (actual_outcome is None)
                incomplete_game_indices = [i for i, game in enumerate(self.games) if game.actual_outcome is None]
                
                if len(incomplete_game_indices) > 0 and len(available_conf) >= len(incomplete_game_indices):
                    # Get confidence scores only for incomplete games
                    incomplete_conf_scores = final_conf[incomplete_game_indices]
                    
                    # Create stable ranking using both confidence scores and game indices for tie-breaking
                    # This ensures deterministic behavior when confidence scores are tied
                    score_index_pairs = list(zip(-incomplete_conf_scores, incomplete_game_indices))  # Negative for descending
                    score_index_pairs.sort()  # Sort by confidence (desc), then by game index (asc) for ties
                    
                    available_conf_list = sorted(list(available_conf), reverse=True)  # Highest first
                    
                    # Initialize confidence array with zeros
                    game_confidences = np.zeros(num_games)
                    
                    # Assign confidence levels to incomplete games only
                    for rank, (_, game_idx) in enumerate(score_index_pairs):
                        if rank < len(available_conf_list):
                            game_confidences[game_idx] = available_conf_list[rank]
                    
                    confidence[sim, p] = game_confidences
                else:
                    # Fallback: use traditional ranking if no completed games or no available confidence
                    confidence[sim, p] = num_games + 1 - scipy.stats.rankdata(final_conf)
        
        # Convert to pandas dataframe
        results = []
        for sim in range(self.num_sims):
            for p_idx, player in enumerate(self.players):
                # First, apply actual picks from completed games for all players
                if player_data is not None:
                    player_row = player_data[player_data['player_name'] == player.name]
                    if not player_row.empty:
                        player_row = player_row.iloc[0]
                        for g_idx, game in enumerate(self.games):
                            if game.actual_outcome is not None:  # Completed game
                                game_num = g_idx + 1
                                pick_col = f'game_{game_num}_pick'
                                conf_col = f'game_{game_num}_confidence'

                                if pick_col in player_data.columns and conf_col in player_data.columns:
                                    picked_team = player_row[pick_col]
                                    conf_value = player_row[conf_col]

                                    if pd.notna(picked_team) and pd.notna(conf_value) and conf_value > 0:
                                        # Set the pick
                                        picks[sim, p_idx, g_idx] = (picked_team == game.home_team)
                                        # Set the confidence
                                        confidence[sim, p_idx, g_idx] = int(conf_value)

                # Handle fixed picks for this player if they exist (for remaining games)
                if player.name in fixed_picks:
                    player_fixed = fixed_picks[player.name]

                    # Pinned game indices -> point value. Includes completed games
                    # applied above (their confidence is already spent) so the repack
                    # below never reuses those point values or reshuffles those slots.
                    pinned_points = {}
                    for g_idx, game in enumerate(self.games):
                        if game.actual_outcome is not None and confidence[sim, p_idx, g_idx] > 0:
                            pinned_points[g_idx] = int(confidence[sim, p_idx, g_idx])

                    # Apply this player's fixed picks
                    for g_idx, game in enumerate(self.games):
                        # Check if either team in this game has a fixed pick
                        fixed_home = game.home_team in player_fixed
                        fixed_away = game.away_team in player_fixed

                        if fixed_home or fixed_away:
                            if fixed_home:
                                picks[sim, p_idx, g_idx] = True
                                pts = player_fixed[game.home_team]
                            else:
                                picks[sim, p_idx, g_idx] = False
                                pts = player_fixed[game.away_team]

                            confidence[sim, p_idx, g_idx] = pts
                            pinned_points[g_idx] = pts

                    # Repack every non-pinned game with the leftover point values,
                    # ranked by the (noisy) confidence scores from the block above.
                    # Tracking pinned games *by index* (not by value) guarantees the
                    # result is a valid permutation of 1..num_games even when a fixed
                    # point value collides with one already sitting in a free slot.
                    free_indices = [i for i in range(num_games) if i not in pinned_points]
                    if free_indices:
                        leftover_points = sorted(
                            set(range(1, num_games + 1)) - set(pinned_points.values()),
                            reverse=True,
                        )
                        free_scores = confidence[sim, p_idx, free_indices]
                        rank_order = np.argsort(-free_scores)  # highest score first
                        for rank, idx in enumerate(rank_order):
                            confidence[sim, p_idx, free_indices[idx]] = leftover_points[rank]
                
                # Add results for this player
                for g_idx, game in enumerate(self.games):
                    game_id = f"{game.away_team}@{game.home_team}"
                    results.append({
                        'simulation': sim,
                        'player': player.name,
                        'week': game.week,
                        'game': game_id,
                        'picked_home': picks[sim, p_idx, g_idx],
                        'confidence': confidence[sim, p_idx, g_idx]
                    })
        
        return pd.DataFrame(results)

    def simulate_outcomes(self) -> np.ndarray:
        """Simulate game outcomes efficiently"""
        vegas_probs = np.array([g.vegas_win_prob for g in self.games])
        actual_outcomes = np.array([g.actual_outcome for g in self.games])
        
        # Use actual outcomes where available
        outcomes = np.zeros((self.num_sims, len(self.games)))
        for i, outcome in enumerate(actual_outcomes):
            if outcome is not None:
                outcomes[:, i] = outcome
            else:
                outcomes[:, i] = np.random.random(self.num_sims) < vegas_probs[i]
                
        return outcomes

    def analyze_results(self, picks_df: pd.DataFrame, outcomes: np.ndarray) -> Dict:
        """Analyze simulation results and compute statistics with tiebreaker handling"""
        # Calculate points for each simulation
        picks_df['correct'] = picks_df.apply(
            lambda x: outcomes[x.simulation, 
                    [g.away_team + '@' + g.home_team for g in self.games].index(x.game)] == x.picked_home,
            axis=1
        )
        picks_df['points'] = picks_df.correct * picks_df.confidence
        
        # Aggregate results by simulation and player
        by_sim = picks_df.groupby(['simulation', 'player'])['points'].sum().reset_index()
        
        # Calculate win percentages with tiebreaker
        win_pcts = []
        for player in by_sim['player'].unique():
            wins = 0
            for sim in by_sim['simulation'].unique():
                sim_results = by_sim[by_sim['simulation'] == sim]
                max_points = sim_results['points'].max()
                
                # Find players tied for first
                tied_players = sim_results[sim_results['points'] == max_points]['player'].values
                
                if len(tied_players) == 1:
                    # Clear winner
                    wins += 1 if tied_players[0] == player else 0
                else:
                    # Tie - randomly select winner using consistent seed for reproducibility
                    np.random.seed(sim)  # Use simulation number as seed
                    winner = np.random.choice(tied_players)
                    wins += 1 if winner == player else 0
                    np.random.seed(None)  # Reset seed
            
            win_pct = wins / self.num_sims
            win_pcts.append({'player': player, 'win_pct': win_pct})
        
        win_pct_series = pd.Series(
            [x['win_pct'] for x in win_pcts],
            index=[x['player'] for x in win_pcts]
        )
        
        # Calculate other statistics
        stats = {
            'expected_points': by_sim.groupby('player')['points'].mean(),
            'point_std': by_sim.groupby('player')['points'].std(),
            'win_pct': win_pct_series,
            'value_at_risk': by_sim.groupby('player')['points'].quantile(0.05)
        }
        
        return stats

    def simulate_all(self, fixed_picks: Dict[str, int] = {}, player_data: pd.DataFrame = None):
        # Run focused simulation
        picks_df = self.simulate_picks(fixed_picks, player_data)
        
        # Simulate outcomes and analyze results
        outcomes = self.simulate_outcomes()
        stats = self.analyze_results(picks_df, outcomes)
        return stats

    def optimize_picks(self, player_name: str, fixed_picks: Dict[str, Dict[str, int]] = None,
                    confidence_range: int = 3, available_points: set = None,
                    player_data: pd.DataFrame = None) -> Dict[str, int]:
        """Optimize picks using simulation results for a specific player.

        Args:
            player_name: Name of the player to optimize picks for
            fixed_picks: Dictionary mapping player names to their fixed picks.
                A confidence value of ``None`` pins the team but leaves its
                confidence value for the optimizer to choose.
            confidence_range: Number of confidence values to explore for each game
            available_points: Set of confidence points available to use (if None, auto-calculate)
            player_data: DataFrame containing actual player picks for completed games

        Returns:
            Dict mapping team abbreviations to optimal confidence points
        """
        # Set consistent random seed for deterministic optimization
        np.random.seed(51)

        # Validate player exists
        if player_name not in [p.name for p in self.players]:
            raise ValueError(f"Unknown player: {player_name}")

        optimal = {}
        if fixed_picks is None:
            fixed_picks = {}

        # Get current player's fixed picks if they exist
        player_fixed = fixed_picks.get(player_name, {})
        # Teams pinned with a specific confidence value are locked outright;
        # teams pinned with None still need a confidence value chosen below.
        locked_fixed = {team: conf for team, conf in player_fixed.items() if conf is not None}
        pick_only_teams = {team for team, conf in player_fixed.items() if conf is None}
        optimal.update(locked_fixed)

        # Track which points have been used
        used_points = list(locked_fixed.values())

        # Validate no duplicate confidence points in fixed picks
        if len(used_points) != len(set(used_points)):
            raise ValueError("Fixed picks cannot have duplicate confidence points")

        used_points = set(used_points)

        # Use provided available_points or auto-calculate
        if available_points is None:
            # Use full confidence range (1 to total games) minus any used points
            # This is correct because confidence points 1-16 are available regardless of completed games
            available_points = set(range(1, len(self.games) + 1)) - used_points
        else:
            # Use the provided set, but remove any already used in fixed picks
            available_points = available_points - used_points

        # Sort games by certainty (most certain to least certain)
        # Process most certain games first so they get highest confidence
        # Skip games that are already completed (have actual_outcome) or fully fixed
        remaining_games = [g for g in sorted(self.games,
                                        key=lambda g: abs(g.vegas_win_prob - 0.5), reverse=True)
                        if g.actual_outcome is None  # Skip completed games
                        and g.home_team not in locked_fixed
                        and g.away_team not in locked_fixed]

        # Assign picks for remaining games
        for game in remaining_games:
            if not available_points:  # Safety check
                break

            # A team-pinned-only game restricts the search to that one team.
            pinned_team = None
            if game.home_team in pick_only_teams:
                pinned_team = game.home_team
            elif game.away_team in pick_only_teams:
                pinned_team = game.away_team

            # Optional debug output (can be controlled via parameter)
            print(f"\nOptimizing: {game.away_team}@{game.home_team}")

            # Track best result for this game
            best_pick = None
            best_points = None
            best_win_prob = 0

            # Get range of points to try
            if confidence_range == 1:
                # Special case: only try the highest available point
                points_to_try = [max(available_points)]
            else:
                increment = max(1, (len(available_points) - 1) // (confidence_range - 1))
                points_to_try = sorted(available_points, reverse=True)[::increment]
            print(f"  Points to try: {points_to_try}")
            # points_to_try = sorted(available_points, reverse=True)[:confidence_range]

            # Try each team with different confidence points
            for current_points in points_to_try:
                # Try home team pick (skipped if a different team is pinned)
                if pinned_team is None or pinned_team == game.home_team:
                    home_picks = fixed_picks.copy()
                    if player_name not in home_picks:
                        home_picks[player_name] = {}
                    home_picks[player_name] = optimal.copy()
                    home_picks[player_name][game.home_team] = current_points

                    # Simulate home team pick (with consistent seed)
                    np.random.seed(51 + hash(f"{game.home_team}_{current_points}") % 10000)
                    home_results = self.simulate_all(home_picks, player_data=player_data)
                    home_prob = home_results['win_pct'][player_name]

                    # Update best result if better (use >= with deterministic tie-breaking)
                    if (home_prob > best_win_prob or
                        (home_prob == best_win_prob and (best_pick is None or game.home_team < best_pick))):
                        best_win_prob = home_prob
                        best_pick = game.home_team
                        best_points = current_points

                # Try away team pick (skipped if a different team is pinned)
                if pinned_team is None or pinned_team == game.away_team:
                    away_picks = fixed_picks.copy()
                    if player_name not in away_picks:
                        away_picks[player_name] = {}
                    away_picks[player_name] = optimal.copy()
                    away_picks[player_name][game.away_team] = current_points

                    # Simulate away team pick (with consistent seed)
                    np.random.seed(51 + hash(f"{game.away_team}_{current_points}") % 10000)
                    away_results = self.simulate_all(away_picks, player_data=player_data)
                    away_prob = away_results['win_pct'][player_name]

                    # Update best result if better (use >= with deterministic tie-breaking)
                    if (away_prob > best_win_prob or
                        (away_prob == best_win_prob and (best_pick is None or game.away_team < best_pick))):
                        best_win_prob = away_prob
                        best_pick = game.away_team
                        best_points = current_points

            # Add best pick/points combination to optimal picks
            optimal[best_pick] = best_points
            available_points.remove(best_points)

            print(f"  Chose {best_pick} with {best_points} points for win probability {best_win_prob:.4f}")

        return optimal

    def _player_game_pick(self, player_row: pd.Series, game_idx: int,
                          game: Game) -> Optional[Tuple[bool, int]]:
        """``(pick_home, points)`` for one player on one game from ``yahoo.players``
        row data, or ``None`` if they have no recorded pick there."""
        pick = player_row.get(f'game_{game_idx + 1}_pick')
        conf = player_row.get(f'game_{game_idx + 1}_confidence')
        if pick is None or conf is None or pd.isna(pick) or pd.isna(conf):
            return None
        try:
            conf = int(conf)
        except (TypeError, ValueError):
            return None
        if conf <= 0:
            return None
        return (pick == game.home_team), conf

    def _build_analytic_field(self, player_name: str, n_outcomes: int, seed: int,
                              player_data: pd.DataFrame = None,
                              as_of: datetime = None,
                              max_opponent_types: int = 16):
        """Shared setup for the analytical ``P(win)`` methods.

        Builds the modeled-opponent field, the sampled outcome draws and the
        ``pwin`` closure, and reports which games are frozen (finished or
        kicked-off-but-live) plus this player's real pick/confidence on them.

        Returns a dict with keys: ``games``, ``n``, ``vegas_home``, ``rng``,
        ``outcomes``, ``pwin``, ``completed`` (bool list), ``frozen`` (bool
        list), ``my_frozen`` (``{game_idx: (pick_home, points)}``).
        """
        from . import analytical as _an

        if player_name not in [p.name for p in self.players]:
            raise ValueError(f"Unknown player: {player_name}")

        games = self.games
        n = len(games)
        if n == 0:
            raise ValueError("No games loaded")

        vegas_home = np.array([g.vegas_win_prob for g in games])
        crowd_home_pct = np.array([g.crowd_home_pick_pct for g in games])
        crowd_home_conf = np.array([g.crowd_home_confidence for g in games])
        crowd_away_conf = np.array([g.crowd_away_confidence for g in games])

        completed = [g.actual_outcome is not None for g in games]

        def _kicked_off(g):
            """Has ``g`` started as of ``as_of``? Robust to naive/aware and
            pandas.Timestamp kickoff times."""
            if as_of is None or g.kickoff_time is None:
                return False
            kt = g.kickoff_time
            try:
                return kt.timestamp() <= as_of.timestamp()
            except (TypeError, ValueError, OverflowError, OSError):
                kt_naive = kt.replace(tzinfo=None)
                as_naive = as_of.replace(tzinfo=None)
                return kt_naive <= as_naive

        locked_pending = [
            (not completed[i]) and (g.picks_locked or _kicked_off(g))
            for i, g in enumerate(games)]
        frozen = [completed[i] or locked_pending[i] for i in range(n)]

        def _row_for(name):
            if player_data is None:
                return None
            match = player_data[player_data['player_name'] == name]
            return match.iloc[0] if not match.empty else None

        opp_names = [p.name for p in self.players if p.name != player_name]
        opponents = [(p.crowd_following, p.confidence_following)
                     for p in self.players if p.name != player_name]
        opp_completed = opp_locked = None
        if any(frozen) and player_data is not None:
            opp_completed, opp_locked = [], []
            for name in opp_names:
                row = _row_for(name)
                done, live = {}, {}
                if row is not None:
                    for i, g in enumerate(games):
                        if not frozen[i]:
                            continue
                        got = self._player_game_pick(row, i, g)
                        if got is None:
                            continue
                        (done if completed[i] else live)[i] = got
                opp_completed.append(done or None)
                opp_locked.append(live or None)

        actual_outcomes = ([g.actual_outcome for g in games]
                           if any(completed) else None)
        opp_types = _an.build_opponent_types(
            vegas_home, crowd_home_pct, crowd_home_conf, crowd_away_conf,
            opponents, completed_picks=opp_completed,
            actual_outcomes=actual_outcomes, locked_picks=opp_locked,
            max_types=max_opponent_types if any(frozen) else None)
        rng = np.random.default_rng(seed)
        outcomes = _an.sample_outcomes(vegas_home, n_outcomes, rng,
                                       actual_outcomes=actual_outcomes)
        pwin = _an.make_pwin(opp_types, outcomes)

        my_frozen = {}
        my_row = _row_for(player_name)
        if my_row is not None:
            for i, g in enumerate(games):
                if frozen[i]:
                    got = self._player_game_pick(my_row, i, g)
                    if got is not None:
                        my_frozen[i] = got

        return dict(games=games, n=n, vegas_home=vegas_home, rng=rng,
                    outcomes=outcomes, pwin=pwin, completed=completed,
                    frozen=frozen, my_frozen=my_frozen, opp_types=opp_types,
                    actual_outcomes=actual_outcomes)

    def optimize_picks_analytic(self, player_name: str,
                                fixed_picks: Dict[str, Dict[str, int]] = None,
                                iterations: int = 400, restarts: int = 10,
                                n_outcomes: int = 6000, seed: int = 51,
                                available_points: set = None,
                                player_data: pd.DataFrame = None,
                                as_of: datetime = None,
                                max_opponent_types: int = 16,
                                verbose: bool = False) -> Dict[str, int]:
        """Optimize picks against an exact analytical ``P(win)``.

        A weekly confidence score is a Poisson-binomial (weighted sum of
        Bernoullis), so ``P(you finish 1st)`` against a modeled field can be
        computed without Monte-Carlo noise -- see ``confpickem.analytical`` and
        ``docs/optimization-methodology.md``. This runs a random-restart hill
        climb on that objective, which in backtest beats the greedy
        :meth:`optimize_picks` on wins, "one game from winning" weeks, and mean
        finish.

        Midweek (some ``self.games`` are decided or already kicked off): pass
        ``player_data`` (``yahoo.players``) so that

        * every game whose picks are frozen -- finished, or kicked off but not
          yet final -- is locked to this player's real pick and confidence, and
          the free games are optimized over exactly the **unspent** confidence
          values;
        * the sampled outcome vectors are pinned to the real results on
          *finished* games (kicked-off-but-live games stay random);
        * each opponent's *actual* frozen picks are folded into the field model
          instead of their modal slate -- finished games as the points they
          banked, live games as a pinned pick still awaiting an outcome.

        A game counts as frozen if ``game.actual_outcome`` is set, if
        ``game.picks_locked`` is true, or if ``as_of`` is given and the game's
        ``kickoff_time`` is at or before it (the pool locks *all* picks once the
        first Sunday game starts, so mid-Sunday only a game or two is usually
        finished while the rest are frozen-but-live).

        Args:
            player_name: player to optimize for (must be in ``self.players``).
            fixed_picks: ``{player: {TEAM: confidence}}``; this player's entries
                are locked and everything else is optimized around them.
            iterations: hill-climb steps per restart.
            restarts: random restarts.
            n_outcomes: outcome-vector draws for the analytical P(win) estimate.
            seed: RNG seed (deterministic given identical inputs).
            available_points: optional set of confidence values the free games
                may use. If given it is validated against the values left
                unspent after completed games + fixed picks; normally you can
                leave it ``None`` and let ``player_data`` imply it.
            player_data: ``yahoo.players`` DataFrame -- required for midweek to
                know spent confidence and opponents' real picks.
            as_of: optional timestamp; any not-yet-final game that kicked off at
                or before it is treated as frozen (picks locked, outcome still
                live). Use ``datetime.now()`` for a live mid-Sunday run.
            max_opponent_types: midweek only -- cap on distinct modeled
                opponent types after folding in real frozen picks (each
                distinct history is otherwise its own type and ``P(win)`` slows
                by the same factor). The rarest histories past the cap are
                merged; 16 keeps evaluation fast with negligible effect on the
                chosen slate.
            verbose: print the chalk vs. optimized P(win).

        Returns:
            ``{TEAM: confidence}`` -- a full valid 1..N assignment.
        """
        from . import analytical as _an

        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data,
            as_of=as_of, max_opponent_types=max_opponent_types)
        games, n = field['games'], field['n']
        vegas_home, rng = field['vegas_home'], field['rng']
        pwin, frozen, my_frozen = field['pwin'], field['frozen'], field['my_frozen']

        # --- this player's locked slots: fixed picks + every frozen game -----
        # A fixed pick's value may be ``None``, meaning the team is pinned but
        # the confidence value is left for the optimizer to choose.
        fixed_picks = fixed_picks or {}
        mine = fixed_picks.get(player_name, {})
        pick_home_fixed = np.zeros(n, dtype=bool)
        points_fixed = np.zeros(n, dtype=int)
        pick_only_fixed = np.zeros(n, dtype=bool)

        for i, (ph_i, pts_i) in my_frozen.items():
            pick_home_fixed[i], points_fixed[i] = ph_i, pts_i
        for i, g in enumerate(games):
            if g.home_team in mine:
                team_conf = mine[g.home_team]
                pick_home_fixed[i] = True
            elif g.away_team in mine:
                team_conf = mine[g.away_team]
                pick_home_fixed[i] = False
            else:
                continue
            if team_conf is None:
                pick_only_fixed[i] = True
            else:
                points_fixed[i] = int(team_conf)

        locked_vals = points_fixed[points_fixed > 0].tolist()
        if len(locked_vals) != len(set(locked_vals)):
            raise ValueError("Locked picks (frozen games + fixed picks) reuse "
                             "a confidence value")
        unspent = set(range(1, n + 1)) - set(locked_vals)
        if available_points is not None:
            requested = set(available_points) - set(locked_vals)
            if requested != unspent:
                raise ValueError(
                    f"available_points {sorted(requested)} does not match the "
                    f"unspent confidence values {sorted(unspent)}")

        ph, pts, val = _an.optimize_slate(
            pwin, vegas_home,
            pick_home_fixed=pick_home_fixed if (points_fixed.any() or pick_only_fixed.any()) else None,
            points_fixed=points_fixed if points_fixed.any() else None,
            pick_only_fixed=pick_only_fixed if pick_only_fixed.any() else None,
            iterations=iterations, restarts=restarts, rng=rng)

        if verbose:
            cph, cpts = _an.chalk_slate(vegas_home)
            print(f"analytical P(win): chalk {pwin(cph, cpts):.4f} "
                  f"-> optimized {val:.4f}")

        return {(games[i].home_team if ph[i] else games[i].away_team): int(pts[i])
                for i in range(n)}

    def optimize_opener_adaptive(self, player_name: str, game_idx: int = None,
                                 iterations: int = 400, restarts: int = 4,
                                 n_outcomes: int = 6000, n_test: int = 8000,
                                 seed: int = 51,
                                 player_data: pd.DataFrame = None,
                                 as_of: datetime = None,
                                 max_opponent_types: int = 16) -> pd.DataFrame:
        """Value every pick (team, confidence) on the next early-locking game
        *adaptively*, i.e. assuming the rest of the slate is chosen after the
        game's result is known.

        Only the early game (TNF, an international game, Thanksgiving...) locks
        before the rest of the slate is decided, so the right objective for it is

            V(team, conf) = sum_o P(o) * max_rest P(win | o, team, conf)

        rather than the win probability of one slate committed to everything up
        front. For each ``(team, conf)`` this re-optimizes the other games once
        per outcome ``o`` (outcome column pinned in the same sampled draws, so
        comparisons use common random numbers) and weights by the game's win
        probability. ``commit`` is the same pick scored the old way (rest of the
        slate fixed across both outcomes), so ``adaptive - commit`` is the value
        of waiting.

        Values are out-of-sample: slates are optimized on ``n_outcomes`` draws
        and scored on ``n_test`` fresh ones (the hill climb overfits the draws it
        sees by about as much as the effect being measured). ``gain_se`` is the
        paired holdout standard error of ``gain`` -- it excludes optimizer
        randomness, so treat gains within ~2x of it as noise.

        Staged weeks (Wednesday/Thanksgiving/international chains): the next
        early game is chosen after the previous one is final, which is just a
        midweek run. Pass ``player_data`` (``yahoo.players``) and ``as_of`` as
        for :meth:`optimize_picks_analytic`; finished/locked games are frozen to
        your real picks, the opener defaults to the earliest *unfrozen* kickoff,
        and only unspent confidence values are scanned. Later early games stay
        part of the "rest" and are re-optimized as one committed block per
        outcome (their own adaptivity is not nested), so the gain is a slight
        underestimate when several early games remain.

        Opponents' real picks on the opener are not modeled as revealed -- they
        stay stochastic given the outcome -- so this captures *your*
        re-optimization, not extra information about the field.

        Args:
            game_idx: index into ``self.games``; defaults to the earliest
                kickoff among games that are not yet frozen.

        Returns:
            DataFrame sorted by ``adaptive`` (desc) with columns ``team``,
            ``conf``, ``commit``, ``adaptive``, ``gain``, ``gain_se``,
            ``p_if_win``, ``p_if_lose`` (best P(win) after the team wins /
            loses). ``.attrs`` carries ``joint`` = the unconstrained joint-optimal
            slate's ``(team, conf, value)`` on the game, ``game``, ``game_idx``
            and ``home_win_prob``.
        """
        from . import analytical as _an

        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data, as_of=as_of,
            max_opponent_types=max_opponent_types)
        games, n, vegas_home = field['games'], field['n'], field['vegas_home']
        frozen, my_frozen = field['frozen'], field['my_frozen']
        if game_idx is None:
            open_idx = [i for i in range(n) if not frozen[i]]
            if not open_idx:
                raise ValueError("Every game is already decided or locked")
            game_idx = min(open_idx, key=lambda i: (games[i].kickoff_time is None,
                                                    games[i].kickoff_time))
        if frozen[game_idx]:
            raise ValueError(f"Game {game_idx} is already decided or locked")
        g = games[game_idx]
        p_home = float(vegas_home[game_idx])

        # Slots already spent on frozen games (midweek) stay fixed throughout.
        base_ph = np.zeros(n, dtype=bool)
        base_pts = np.zeros(n, dtype=int)
        for i, (ph_i, pts_i) in my_frozen.items():
            base_ph[i], base_pts[i] = ph_i, pts_i
        spent = set(base_pts[base_pts > 0].tolist())
        confs = [c for c in range(1, n + 1) if c not in spent]

        opp_types = field['opp_types']
        test_draws = _an.sample_outcomes(
            vegas_home, n_test, np.random.default_rng(seed + 1),
            actual_outcomes=field['actual_outcomes'])

        def _pinned(draws):
            out = {}
            for home_wins in (True, False):
                pinned = draws.copy()
                pinned[:, game_idx] = home_wins
                out[home_wins] = _an.make_pwin(opp_types, pinned)
            return out

        train, test = _pinned(field['outcomes']), _pinned(test_draws)
        train_joint = field['pwin']
        weight = {True: p_home, False: 1.0 - p_home}

        def _fixed(is_home: bool, conf: int):
            ph, pts = base_ph.copy(), base_pts.copy()
            ph[game_idx], pts[game_idx] = is_home, conf
            return ph, pts

        def _opt(pwin, ph_fix, pts_fix):
            return _an.optimize_slate(
                pwin, vegas_home, pick_home_fixed=ph_fix, points_fixed=pts_fix,
                iterations=iterations, restarts=restarts,
                rng=np.random.default_rng(seed))

        def _held_out(ph, pts):
            """Per-draw P(win) on each pinned holdout field: ``{home_wins: [K]}``."""
            return {hw: test[hw].per_outcome(ph, pts) for hw in (True, False)}

        def _value(per_draw):
            return sum(weight[hw] * per_draw[hw].mean() for hw in (True, False))

        rows = []
        for is_home in (True, False):
            team = g.home_team if is_home else g.away_team
            for conf in confs:
                ph_fix, pts_fix = _fixed(is_home, conf)
                # Hill climbs land in different local optima, so pool every slate
                # found for this opener pick and give each objective the best of
                # them *by training score* -- a response to one outcome can never
                # beat the slate that would also serve the other (adaptive >=
                # commit in-sample), which strips most optimizer noise.
                pool = [_opt(train_joint, ph_fix, pts_fix)[:2]]
                pool += [_opt(train[hw], ph_fix, pts_fix)[:2] for hw in (True, False)]

                def _best(pwin):
                    return max(pool, key=lambda sl: pwin(*sl))

                commit = _held_out(*_best(train_joint))
                adapt = {hw: test[hw].per_outcome(*_best(train[hw]))
                         for hw in (True, False)}
                adaptive_v, commit_v = _value(adapt), _value(commit)
                se = float(np.sqrt(sum(
                    (weight[hw] * (adapt[hw] - commit[hw]).std() / np.sqrt(n_test)) ** 2
                    for hw in (True, False))))
                won, lost = (True, False) if is_home else (False, True)
                rows.append(dict(
                    team=team, conf=conf, commit=commit_v, adaptive=adaptive_v,
                    gain=adaptive_v - commit_v, gain_se=se,
                    p_if_win=float(adapt[won].mean()),
                    p_if_lose=float(adapt[lost].mean())))

        out = pd.DataFrame(rows).sort_values('adaptive', ascending=False,
                                             ignore_index=True)
        jph, jpts, _ = _an.optimize_slate(
            train_joint, vegas_home, pick_home_fixed=base_ph if base_pts.any() else None,
            points_fixed=base_pts if base_pts.any() else None,
            iterations=iterations, restarts=restarts, rng=np.random.default_rng(seed))
        out.attrs['joint'] = (g.home_team if jph[game_idx] else g.away_team,
                              int(jpts[game_idx]), float(_value(_held_out(jph, jpts))))
        out.attrs['game'] = f"{g.away_team} @ {g.home_team}"
        out.attrs['game_idx'] = game_idx
        out.attrs['home_win_prob'] = p_home
        return out

    def assess_game_importance(self, player_name: str, picks_df: pd.DataFrame = None,
                            fixed_picks: Dict[str, Dict[str, int]] = None,
                            player_data: pd.DataFrame = None,
                            n_outcomes: int = 6000, seed: int = 51,
                            as_of: datetime = None) -> pd.DataFrame:
        """
        Rank each game by how much its result swings your probability of
        finishing first, computed **analytically** -- no forced re-simulation.

        The player's slate (which team, how many points on each game) comes from
        ``picks_df`` if given, else from ``fixed_picks[player_name]`` plus any
        completed/locked games, else from one quick simulation. Holding that
        slate fixed, ``P(win | draw)`` is evaluated once over ``n_outcomes``
        importance-sampled game-outcome vectors (see ``confpickem.analytical``),
        and each game's importance is

            ``P(win | game i home win) - P(win | game i away win)``

        obtained by slicing those same draws on game ``i``'s outcome bit. A game
        already decided (or Vegas 0/1) has no live split -> importance 0.

        Args:
            player_name: player to analyze (must be in ``self.players``).
            picks_df: optional simulator picks DataFrame; its first simulation
                supplies this player's slate.
            fixed_picks: ``{player: {TEAM: confidence}}``; used for the slate
                when ``picks_df`` is not given, and to flag ``is_fixed``.
            player_data: ``yahoo.players`` -- lets completed/locked games be
                pinned and opponents' real picks fold into the field model.
            n_outcomes: outcome-vector draws for the analytical estimate.
            seed: RNG seed (deterministic given identical inputs).
            as_of: optional timestamp; not-yet-final games that kicked off by it
                count as locked (see :meth:`optimize_picks_analytic`).

        Returns:
            DataFrame with one row per game and columns ``game``, ``points_bid``,
            ``pick``, ``win_probability`` (P(win) if this game's pick hits),
            ``loss_probability`` (if it misses), ``win_delta`` / ``loss_delta``
            (vs. the unconditioned base), ``total_impact``
            (``win_probability - loss_probability``) and ``is_fixed``, sorted by
            ``|total_impact|`` descending.
        """
        from . import analytical as _an

        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data, as_of=as_of)
        games, n = field['games'], field['n']
        outcomes, pwin, my_frozen = field['outcomes'], field['pwin'], field['my_frozen']

        # --- resolve this player's slate: pick_home + points per game --------
        pick_home = np.zeros(n, dtype=bool)
        points = np.zeros(n, dtype=int)
        got_all = False
        fp = (fixed_picks or {}).get(player_name, {})

        if picks_df is not None:
            first_sim = picks_df['simulation'].min() if 'simulation' in picks_df else None
            for i, game in enumerate(games):
                game_id = f"{game.away_team}@{game.home_team}"
                sel = picks_df[(picks_df.player == player_name)
                               & (picks_df.game == game_id)]
                if first_sim is not None:
                    sel = sel[sel.simulation == first_sim]
                if sel.empty:
                    break
                row = sel.iloc[0]
                pick_home[i] = bool(row.picked_home)
                points[i] = int(row.confidence)
            else:
                got_all = True

        if not got_all:
            for i, game in enumerate(games):
                if game.home_team in fp:
                    pick_home[i], points[i] = True, int(fp[game.home_team])
                elif game.away_team in fp:
                    pick_home[i], points[i] = False, int(fp[game.away_team])
                elif i in my_frozen:
                    pick_home[i], points[i] = my_frozen[i]
            if not points.all():  # slate still incomplete -> simulate one
                sim_df = self.simulate_picks(fixed_picks or {}, player_data)
                s0 = sim_df['simulation'].min()
                for i, game in enumerate(games):
                    if points[i]:
                        continue
                    game_id = f"{game.away_team}@{game.home_team}"
                    row = sim_df[(sim_df.player == player_name)
                                 & (sim_df.game == game_id)
                                 & (sim_df.simulation == s0)].iloc[0]
                    pick_home[i] = bool(row.picked_home)
                    points[i] = int(row.confidence)

        p_home_wins, p_away_wins, base = _an.game_importance(
            pwin, outcomes, pick_home, points)

        rows = []
        for i, game in enumerate(games):
            win_prob = p_home_wins[i] if pick_home[i] else p_away_wins[i]
            loss_prob = p_away_wins[i] if pick_home[i] else p_home_wins[i]
            is_fixed = bool(fp) and (game.home_team in fp or game.away_team in fp)
            rows.append({
                'game': f"{game.away_team}@{game.home_team}",
                'points_bid': int(points[i]),
                'pick': game.home_team if pick_home[i] else game.away_team,
                'win_probability': float(win_prob),
                'loss_probability': float(loss_prob),
                'win_delta': float(win_prob - base),
                'loss_delta': float(loss_prob - base),
                'total_impact': float(win_prob - loss_prob),
                'is_fixed': is_fixed,
            })

        results = pd.DataFrame(rows)
        return results.sort_values('total_impact', ascending=False, key=abs)

    def compare_slates(self, player_name: str,
                       slates: Dict[str, Dict[str, int]],
                       player_data: pd.DataFrame = None,
                       as_of: datetime = None,
                       n_outcomes: int = 6000, seed: int = 51,
                       max_opponent_types: int = 16,
                       season_standings: pd.DataFrame = None,
                       completed_weeks: int = None,
                       week_templates=None,
                       objective: str = 'win_probability') -> pd.DataFrame:
        """Compare full pick sets head-to-head on the same analytical field.

        Each slate in ``slates`` is scored with :func:`analytical.make_pwin`'s
        ``pwin`` against the *same* modeled opponent field and the *same*
        outcome draws, so differences between slates reflect the slate choice
        itself rather than simulation noise -- unlike re-running
        :meth:`simulate_all` per slate, which draws fresh outcomes each time.

        Args:
            player_name: player the slates belong to (must be in ``self.players``).
            slates: ``{label: {TEAM: confidence}}`` -- each value a full
                1..N confidence assignment for the games not already frozen
                (completed or kicked off per ``as_of``); frozen games are
                filled in automatically from ``player_data`` and need not be
                included.
            player_data: ``yahoo.players`` DataFrame -- required to fill in
                frozen-game picks/confidence and to model opponents' actual
                picks midweek; omit for a beginning-of-week comparison.
            as_of: optional timestamp; games kicked off at or before it count
                as frozen (see :meth:`optimize_picks_analytic`).
            n_outcomes: outcome-vector draws for the analytical P(win) estimate.
            seed: RNG seed (deterministic given identical inputs).
            max_opponent_types: midweek cap on distinct modeled opponent types.
            season_standings: ``yahoo.standings`` (``get_standings()``). When given,
                each slate is also valued in dollars -- ``weekly_dollars``
                (``WEEKLY_PRIZE`` x ``win_probability``) plus ``season_dollars``,
                the slate's effect on season-prize equity from a season-long
                simulation (see :func:`season_sim.slate_season_equity`) --
                summed into ``expected_dollars``, with ``p_season_top4`` the
                chance of a paying season finish and ``season_dollars_se`` the
                (paired) standard error of ``season_dollars`` against the
                highest-``win_probability`` slate -- judge a gap in
                ``season_dollars`` against it.
            completed_weeks: weeks already final in ``season_standings``
                (default: this slate's ``week - 1``).
            week_templates: historical slates for the weeks after this one
                (default: ``season_sim.load_week_templates()`` from the working
                directory).
            objective: ranks the result by ``'win_probability'`` (default) or
                ``'expected_dollars'`` (needs ``season_standings``).

        Returns:
            DataFrame with one row per slate label, columns ``label``,
            ``win_probability``, ``win_std`` (standard deviation of
            ``P(win | draw)`` across outcome draws -- higher means the slate's
            fate swings more between a good week and a bad one) and ``rank``
            (1 = highest ``win_probability``), sorted by ``win_probability``
            descending. Two slates with similar ``win_probability`` but very
            different ``win_std`` differ in *risk*, not just expected value --
            e.g. one big-swing pick vs. several moderate ones can produce the
            same average win probability with very different week-to-week
            volatility. Raises ``ValueError`` if a slate leaves any non-frozen
            game unassigned or reuses a confidence value.
        """
        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data,
            as_of=as_of, max_opponent_types=max_opponent_types)
        games, n = field['games'], field['n']
        pwin, frozen, my_frozen = field['pwin'], field['frozen'], field['my_frozen']

        rows = []
        my_scores = {}
        for label, picks in slates.items():
            pick_home, points = self._slate_vectors(label, picks, field)
            per_outcome = pwin.per_outcome(pick_home, points)  # type: ignore[attr-defined]
            rows.append({
                'label': label,
                'win_probability': float(per_outcome.mean()),
                'win_std': float(per_outcome.std()),
            })
            my_scores[label] = (points[None, :]
                                * (pick_home[None, :] == field['outcomes'])).sum(axis=1)

        results = pd.DataFrame(rows)
        if objective not in ('win_probability', 'expected_dollars'):
            raise ValueError(f"Unknown objective {objective!r}")
        if season_standings is not None:
            results = self._add_expected_dollars(
                results, my_scores, field, player_name, season_standings,
                completed_weeks, week_templates, player_data)
        elif objective == 'expected_dollars':
            raise ValueError("objective='expected_dollars' needs season_standings")

        results = results.sort_values(objective, ascending=False)
        results['rank'] = range(1, len(results) + 1)
        return results.reset_index(drop=True)

    def season_context(self, player_name: str, picks: Dict[str, int],
                       season_standings: pd.DataFrame,
                       completed_weeks: int = None, week_templates=None,
                       player_data: pd.DataFrame = None, as_of: datetime = None,
                       n_outcomes: int = 6000, seed: int = 51,
                       top_n: int = 10, step: float = 10.0) -> Dict:
        """Season-long picture for the week's report: outlook + how much this week matters.

        Args:
            picks: the slate being reported on (full 1..N for the games not frozen).
            season_standings: ``yahoo.standings``.
            completed_weeks: final weeks in the standings (default: this week - 1).
            step: points used to measure this week's leverage.
            (other arguments as in :meth:`compare_slates`)

        Returns a dict:

        * ``outlook`` -- DataFrame from ``SeasonSimulator.run()`` (season *before*
          this week's results), sorted by expected dollars; ``top`` its first
          ``top_n`` rows plus yours; ``you`` your row as a dict.
        * ``dollars_per_point`` -- change in your season-prize equity per extra point
          scored this week (central difference at ``+/- step``), measured on the same
          outcome draws as every rival's week; ``dollars_per_point_se`` is its paired
          standard error.
        * ``week_score_sd`` -- SD of your score this week under ``picks``.
        * ``season_swing`` -- ``dollars_per_point * week_score_sd``: what a typical
          one-SD good-or-bad week does to your season equity, in dollars;
          ``leverage`` labels it low / moderate / high against the weekly prize.
        * ``weekly_prize`` -- the weekly prize, for scale.
        """
        from . import season_sim as _ss

        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data, as_of=as_of)
        season, me, frozen = self._season_setup(
            field, player_name, season_standings, completed_weeks, week_templates,
            player_data)
        pick_home, points = self._slate_vectors('picks', picks, field)
        base = (points[None, :] * (pick_home[None, :] == field['outcomes'])).sum(axis=1)

        eq = _ss.slate_season_equity(
            season, me, _ss.week_spec_from_games(field['games']), field['outcomes'],
            {'base': base, 'up': base + step, 'down': base - step}, frozen=frozen,
            ref='base')
        per_point = (eq['up'][0] - eq['down'][0]) / (2 * step)
        # paired SE of (up - base) scaled to a per-point central difference
        per_point_se = eq['up'][2] / step
        sd = float(base.std())

        outlook = season.run()
        you_mask = outlook['player'].str.casefold() == str(player_name).casefold()
        top = outlook.head(top_n)
        if not you_mask.any():
            raise ValueError(f"{player_name!r} not found in season standings")
        if not top['player'].str.casefold().eq(str(player_name).casefold()).any():
            top = pd.concat([top, outlook[you_mask]])
        swing = float(per_point * sd)
        ratio = abs(swing) / season.weekly_prize
        return {
            'outlook': outlook,
            'top': top.reset_index(drop=True),
            'you': outlook[you_mask].iloc[0].to_dict(),
            'dollars_per_point': float(per_point),
            'dollars_per_point_se': float(per_point_se),
            'week_score_sd': sd,
            'season_swing': swing,
            # vs. the weekly prize: <10% low, <25% moderate, otherwise high (a heuristic)
            'leverage': 'low' if ratio < 0.10 else 'moderate' if ratio < 0.25 else 'high',
            'weekly_prize': season.weekly_prize,
            'completed_weeks': season.completed_weeks,
            'total_weeks': season.total_weeks,
            'num_sims': len(field['outcomes']),
        }

    def headline_win_probabilities(self, player_name: str, picks: Dict[str, int],
                                   player_data: pd.DataFrame = None,
                                   as_of: datetime = None,
                                   n_outcomes: int = 6000, seed: int = 51,
                                   max_opponent_types: int = 16,
                                   n_baseline: int = 64) -> Dict[str, float]:
        """Analytic win probability of ``picks`` and of the player's usual style.

        Scores on the same field and outcome draws as :meth:`compare_slates`, so
        the headline number a report leads with agrees with its slate-comparison
        table for the same slate (the Monte Carlo :meth:`simulate_all` re-draws a
        noisier opponent field and lands several points higher).

        ``baseline`` is the average win probability of ``n_baseline`` slates drawn
        from the player's own behavioral model, the way opponents are modeled:
        each pick is a Bernoulli draw from their ``crowd_following`` Vegas/crowd
        blend, and confidence follows their ``confidence_following`` ranking, fitted
        into whatever values are still unspent. (The single most-likely slate isn't
        used: it's near-chalk, which scores ~0 and says nothing about typical play.)

        Returns ``{'optimized': P(win | picks), 'baseline': mean P(win | style)}``.
        """
        from . import analytical as _an

        field = self._build_analytic_field(
            player_name, n_outcomes, seed, player_data=player_data,
            as_of=as_of, max_opponent_types=max_opponent_types)
        games, n = field['games'], field['n']
        frozen, my_frozen = field['frozen'], field['my_frozen']
        pwin = field['pwin']

        me = next(p for p in self.players if p.name == player_name)
        p_home, _, modal_pts = _an.modal_opponent(
            field['vegas_home'],
            np.array([g.crowd_home_pick_pct for g in games]),
            np.array([g.crowd_home_confidence for g in games]),
            np.array([g.crowd_away_confidence for g in games]),
            me.crowd_following, me.confidence_following)

        base_pts = np.zeros(n, dtype=int)
        for i, (_, pts_i) in my_frozen.items():
            base_pts[i] = pts_i
        open_idx = [i for i in range(n) if not frozen[i]]
        unspent = sorted(set(range(1, n + 1)) - {int(base_pts[i]) for i in my_frozen})
        # rank the open games by the style's confidence, hand out unspent values in order
        for i, pts in zip(sorted(open_idx, key=lambda i: modal_pts[i]), unspent):
            base_pts[i] = pts

        rng = np.random.default_rng(seed + 1)
        base_probs = []
        for _ in range(n_baseline):
            base_home = np.zeros(n, dtype=bool)
            for i, (ph_i, _) in my_frozen.items():
                base_home[i] = ph_i
            for i in open_idx:
                base_home[i] = rng.random() < p_home[i]
            base_probs.append(float(pwin.per_outcome(base_home, base_pts).mean()))  # type: ignore[attr-defined]

        opt_home, opt_pts = self._slate_vectors('optimized', picks, field)
        return {
            'optimized': float(pwin.per_outcome(opt_home, opt_pts).mean()),  # type: ignore[attr-defined]
            'baseline': float(np.mean(base_probs)),
        }

    def _slate_vectors(self, label, picks, field):
        """Validate a slate and return ``(pick_home[n], points[n])`` with this
        player's frozen-game picks filled in."""
        games, n = field['games'], field['n']
        frozen, my_frozen = field['frozen'], field['my_frozen']
        pick_home = np.zeros(n, dtype=bool)
        points = np.zeros(n, dtype=int)

        for i, (ph_i, pts_i) in my_frozen.items():
            pick_home[i], points[i] = ph_i, pts_i

        for i, g in enumerate(games):
            if frozen[i]:
                continue
            if g.home_team in picks:
                pick_home[i], points[i] = True, int(picks[g.home_team])
            elif g.away_team in picks:
                pick_home[i], points[i] = False, int(picks[g.away_team])

        missing = [f"{games[i].away_team}@{games[i].home_team}"
                   for i in range(n) if not frozen[i] and points[i] == 0]
        if missing:
            raise ValueError(f"Slate {label!r} is missing a pick for: {', '.join(missing)}")
        if sorted(points.tolist()) != list(range(1, n + 1)):
            raise ValueError(
                f"Slate {label!r} is not a valid 1..{n} confidence "
                f"permutation: {sorted(points.tolist())}")
        return pick_home, points

    def _season_setup(self, field, player_name, standings, completed_weeks, templates,
                      player_data):
        """Shared setup for the season-aware methods: the ``SeasonSimulator``, this
        player's index in it, and rivals' real locked picks (midweek)."""
        from . import season_sim as _ss

        games, n = field['games'], field['n']
        if completed_weeks is None:
            completed_weeks = int(games[0].week) - 1
        if templates is None:
            templates = _ss.load_week_templates()
        skills_by_name = {p.name: {'skill_level': p.skill_level,
                                   'crowd_following': p.crowd_following,
                                   'confidence_following': p.confidence_following}
                          for p in self.players}
        season = _ss.SeasonSimulator.from_standings(
            standings, skills_by_name, templates, completed_weeks=completed_weeks,
            seed=getattr(self, 'season_seed', 51), num_sims=len(field['outcomes']))
        names = [str(x).casefold() for x in season.names]
        if str(player_name).casefold() not in names:
            raise ValueError(f"{player_name!r} not found in season standings")
        me = names.index(str(player_name).casefold())
        season.active[me] = True  # you are submitting this week

        frozen = None
        if player_data is not None and any(field['frozen']):
            others = [i for i in range(len(names)) if i != me]
            rows_by_name = {str(r['player_name']).casefold(): r
                            for _, r in player_data.iterrows()}
            mask = np.array(field['frozen'], dtype=bool)
            pick_a = np.zeros((len(others), n), dtype=bool)
            points = np.zeros((len(others), n), dtype=int)
            for j, i in enumerate(others):
                row = rows_by_name.get(names[i])
                if row is None:
                    continue
                for g_idx in np.flatnonzero(mask):
                    got = self._player_game_pick(row, g_idx, games[g_idx])
                    if got is not None:
                        pick_a[j, g_idx], points[j, g_idx] = got
            frozen = _ss.FrozenPicks(mask, pick_a, points)
        return season, me, frozen

    def _add_expected_dollars(self, results, my_scores, field, player_name,
                              standings, completed_weeks, templates, player_data):
        """Add weekly / season / total expected dollars to a compare_slates table."""
        from . import season_sim as _ss

        games = field['games']
        season, me, frozen = self._season_setup(
            field, player_name, standings, completed_weeks, templates, player_data)

        equity = _ss.slate_season_equity(
            season, me, _ss.week_spec_from_games(games), field['outcomes'],
            my_scores, frozen=frozen,
            ref=results.sort_values('win_probability', ascending=False)['label'].iloc[0])
        results['weekly_dollars'] = results['win_probability'] * season.weekly_prize
        results['season_dollars'] = [equity[l][0] for l in results['label']]
        results['p_season_top4'] = [equity[l][1] for l in results['label']]
        results['season_dollars_se'] = [equity[l][2] for l in results['label']]
        results['expected_dollars'] = results['weekly_dollars'] + results['season_dollars']
        return results

    def standings_analytic(self, player_data: pd.DataFrame,
                           n_outcomes: int = 6000, seed: int = 51,
                           fill_missing: bool = False, player_name: str = None):
        """Live league standings once every pick is locked -- no optimization.

        After the first Sunday kickoff a confidence pool locks *every* entry, so
        there is nothing left to choose: each entrant's slate is known and only
        the game outcomes are uncertain. This scores every entrant's real slate
        (from ``player_data`` == ``yahoo.players``) against ``n_outcomes``
        importance-sampled outcome vectors -- with the games already decided
        (``game.actual_outcome``) pinned to their real results -- and returns the
        current win probabilities plus how much each remaining game swings them.
        No opponent model, no Monte-Carlo pick sampling.

        Args:
            player_data: ``yahoo.players`` DataFrame -- every entrant must have a
                pick + confidence on every game (that is the point of the
                fully-locked state), unless ``fill_missing`` is set.
            n_outcomes: outcome-vector draws.
            seed: RNG seed (deterministic given identical inputs).
            fill_missing: if ``True``, entrants missing a pick (or holding
                confidence 0) on some games are scored rather than raising.
                Yahoo credits no points for a game with no team picked, so
                those games are worth zero to that entrant whatever the
                outcome -- no team or leftover confidence is invented for them.
            player_name: if given, ``importance`` also reports that entrant's
                own ``pick``/``points_bid``/``win_probability``/
                ``loss_probability``/``win_delta``/``loss_delta``/
                ``total_impact`` -- the same columns and meaning as
                ``assess_game_importance`` -- alongside the field-wide
                ``top_swing``. Must match a name in ``player_data``.

        Returns:
            ``(standings, importance)``:

            * ``standings`` -- one row per entrant: ``player``, ``locked_points``
              (already banked on decided games), ``win_pct``, ``expected_points``,
              sorted by ``win_pct`` descending.
            * ``importance`` -- one row per *undecided* game: ``game``,
              ``vegas_home_win_pct``, and ``top_swing`` = the largest
              ``|P(win | home) - P(win | away)|`` over all entrants (how much
              first place hinges on that game); plus, when ``player_name`` is
              given, that entrant's ``pick``, ``points_bid``,
              ``win_probability``, ``loss_probability``, ``win_delta``,
              ``loss_delta``, ``total_impact``. Sorted by ``total_impact``
              (or ``top_swing`` if no player was given) descending.
        """
        from . import analytical as _an

        games = self.games
        n = len(games)
        if n == 0:
            raise ValueError("No games loaded")

        names = player_data['player_name'].tolist()
        N = len(names)
        pick_home = np.zeros((N, n), dtype=bool)
        points = np.zeros((N, n), dtype=int)
        for e, name in enumerate(names):
            row = player_data.iloc[e]
            for i, g in enumerate(games):
                got = self._player_game_pick(row, i, g)
                if got is None:
                    if not fill_missing:
                        raise ValueError(
                            f"{name!r} has no locked pick for "
                            f"{g.away_team}@{g.home_team}; standings_analytic "
                            f"needs every entrant's full slate (or pass "
                            f"fill_missing=True)")
                    # No pick, no points: leave the default zero-point slot.
                    continue
                pick_home[e, i], points[e, i] = got

        vegas_home = np.array([g.vegas_win_prob for g in games])
        completed = [g.actual_outcome is not None for g in games]
        actual_outcomes = [g.actual_outcome for g in games] if any(completed) else None
        rng = np.random.default_rng(seed)
        outcomes = _an.sample_outcomes(vegas_home, n_outcomes, rng,
                                       actual_outcomes=actual_outcomes)

        win_pct, exp_pts, swing, if_home, if_away = _an.locked_board_standings(
            pick_home, points, outcomes)

        locked_points = np.array([
            sum(points[e, i] for i in range(n)
                if completed[i] and pick_home[e, i] == bool(games[i].actual_outcome))
            for e in range(N)])

        standings = pd.DataFrame({
            'player': names,
            'locked_points': locked_points,
            'win_pct': win_pct,
            'expected_points': exp_pts,
        }).sort_values('win_pct', ascending=False, ignore_index=True)

        player_idx = None
        if player_name is not None:
            if player_name not in names:
                raise ValueError(f"Unknown player: {player_name!r}")
            player_idx = names.index(player_name)

        imp_rows = []
        for i, g in enumerate(games):
            if completed[i]:
                continue
            row = {
                'game': f"{g.away_team}@{g.home_team}",
                'vegas_home_win_pct': float(vegas_home[i]),
                'top_swing': float(np.abs(swing[:, i]).max()),
            }
            if player_idx is not None:
                e = player_idx
                win_prob = if_home[e, i] if pick_home[e, i] else if_away[e, i]
                loss_prob = if_away[e, i] if pick_home[e, i] else if_home[e, i]
                row.update({
                    'pick': g.home_team if pick_home[e, i] else g.away_team,
                    'points_bid': int(points[e, i]),
                    'win_probability': float(win_prob),
                    'loss_probability': float(loss_prob),
                    'win_delta': float(win_prob - win_pct[e]),
                    'loss_delta': float(loss_prob - win_pct[e]),
                    'total_impact': float(win_prob - loss_prob),
                })
            imp_rows.append(row)

        sort_col = 'total_impact' if player_idx is not None else 'top_swing'
        importance = pd.DataFrame(imp_rows).sort_values(
            sort_col, ascending=False, key=abs, ignore_index=True)

        return standings, importance

    def optimize_picks_hill_climb(self, player_name: str, fixed_picks: Dict[str, Dict[str, int]] = None,
                                   iterations: int = 1000, restarts: int = 10,
                                   available_points: set = None, player_data: pd.DataFrame = None,
                                   top_n: int = 1000, return_all_combinations: bool = False,
                                   initial_temperature: float = 0.0,
                                   perturbed_restart_fraction: float = 0.0
                                   ) -> Tuple[Dict[str, int], pd.DataFrame]:
        """Optimize picks using hill climbing with random restarts.

        This is a local search optimization that explores the solution space more thoroughly
        than the greedy sequential approach. It can find better global optima by:
        1. Starting from random or greedy initial solutions
        2. Making small iterative improvements (swapping teams, swapping confidence)
        3. Restarting multiple times to avoid local minima

        Args:
            player_name: Name of the player to optimize picks for
            fixed_picks: Dictionary mapping player names to their fixed picks.
                A confidence value of ``None`` pins the team but leaves its
                confidence value for the optimizer to choose.
            iterations: Number of hill climbing iterations per restart
            restarts: Number of random restarts
            available_points: Set of confidence points available to use (if None, auto-calculate)
            player_data: DataFrame with actual player picks for completed games
            top_n: Number of top combinations to analyze for summary statistics
            return_all_combinations: if True, also return every
                ``(picks_dict, win_probability, restart_index)`` triple explored
                during the search -- e.g. for clustering/visualizing the
                pick-set landscape (see ``scripts/explore_pickset_landscape.py``).
                Off by default since it can be a few thousand entries.
            initial_temperature: if > 0, enables simulated-annealing-style
                acceptance -- a worse neighbor is still accepted (as the new
                ``current_picks``) with probability ``exp(-delta / T)``, where
                ``T`` decays linearly from ``initial_temperature`` to 0 over
                each restart's iterations and ``delta`` is the win-probability
                drop. This lets a restart escape a mediocre local optimum
                instead of only ever climbing uphill; the single best solution
                seen during the restart is still what carries forward,
                regardless of where the walk ends up. 0 (default) disables
                this and reproduces the original strict hill-climb behavior.
            perturbed_restart_fraction: fraction (0-1) of the non-greedy
                restarts (restarts 1..restarts-1) that start from a perturbed
                copy of the greedy solution -- a handful of random neighbor
                moves applied to it -- instead of a fully random slate. Purely
                random restarts rarely climb back to the greedy solution's
                neighborhood within a normal iteration budget (see
                ``scripts/explore_pickset_landscape.py`` findings); starting
                closer to it lets those restarts spend their budget refining
                nearby instead of rediscovering "favor the favorites" from
                scratch. 0 (default) disables this and reproduces the original
                behavior (every non-greedy restart is fully random).

        Returns:
            Tuple of (optimal_picks, summary_stats) where:
            - optimal_picks: Dict mapping team abbreviations to optimal confidence points
            - summary_stats: DataFrame with frequency and average points for each team in top N solutions
            If ``return_all_combinations`` is True, returns a 4-tuple with the list of
            every ``(picks_dict, win_probability, restart_index)`` triple explored
            appended at the end.
        """
        # Set consistent random seed for deterministic optimization
        np.random.seed(42)

        # Store player_data for use in evaluations
        self._optimization_player_data = player_data

        # Validate player exists
        if player_name not in [p.name for p in self.players]:
            raise ValueError(f"Unknown player: {player_name}")

        if fixed_picks is None:
            fixed_picks = {}

        # Get current player's fixed picks if they exist. A confidence value
        # of None pins the team but leaves its confidence for the optimizer.
        raw_player_fixed = fixed_picks.get(player_name, {})
        player_fixed = {team: conf for team, conf in raw_player_fixed.items() if conf is not None}
        pick_only_teams = {team for team, conf in raw_player_fixed.items() if conf is None}

        # Track which points have been used in fixed picks
        used_points = set(player_fixed.values())

        # Validate no duplicate confidence points in fixed picks
        if len(player_fixed) != len(used_points):
            raise ValueError("Fixed picks cannot have duplicate confidence points")

        # Use provided available_points or auto-calculate
        if available_points is None:
            available_points = set(range(1, len(self.games) + 1)) - used_points
        else:
            available_points = available_points - used_points

        # Get games that need picks (not completed, not fully fixed) -- a
        # team-pinned-only game stays in this list since its confidence is
        # still free, but pinned_teams (below) restricts it to one team.
        games_to_pick = [g for g in self.games
                        if g.actual_outcome is None
                        and g.home_team not in player_fixed
                        and g.away_team not in player_fixed]

        # Keyed by id(game) since Game is unhashable (dataclass without frozen=True).
        pinned_teams = {
            id(g): (g.home_team if g.home_team in pick_only_teams else g.away_team)
            for g in games_to_pick
            if g.home_team in pick_only_teams or g.away_team in pick_only_teams
        }

        if len(games_to_pick) == 0:
            print("No games to optimize (all fixed or completed)")
            return player_fixed.copy()

        if len(available_points) < len(games_to_pick):
            raise ValueError(f"Not enough confidence points ({len(available_points)}) for games ({len(games_to_pick)})")

        print(f"\n🔍 HILL CLIMBING OPTIMIZATION")
        print(f"   Games to optimize: {len(games_to_pick)}")
        print(f"   Iterations per restart: {iterations}")
        print(f"   Restarts: {restarts}")
        print(f"   Total evaluations: ~{iterations * restarts:,}")
        print(f"   Tracking top {top_n} combinations for summary statistics")

        best_overall_picks = None
        best_overall_prob = 0

        # Track all explored combinations: list of (picks_dict, win_probability, restart_index)
        all_combinations = []

        greedy_picks = self._generate_greedy_picks(
            player_name, player_fixed, games_to_pick, available_points, fixed_picks, pinned_teams
        )
        # First `num_perturbed` non-greedy restarts start near the greedy
        # solution instead of fully random -- see perturbed_restart_fraction.
        num_perturbed = round(perturbed_restart_fraction * max(restarts - 1, 0))

        for restart in range(restarts):
            print(f"\n🔄 Restart {restart + 1}/{restarts}")

            # Generate initial solution
            if restart == 0:
                # First restart: use greedy approach as starting point
                print("   Starting from greedy solution...")
                current_picks = greedy_picks.copy()
            elif restart <= num_perturbed:
                # A perturbed-greedy start: a handful of random neighbor moves
                # applied to the greedy solution, rather than a fresh random slate.
                num_kicks = int(np.random.randint(2, 6))
                print(f"   Starting from perturbed-greedy solution ({num_kicks} kicks)...")
                current_picks = greedy_picks.copy()
                for _ in range(num_kicks):
                    current_picks = self._get_neighbor_solution(
                        current_picks, games_to_pick, player_fixed, pinned_teams
                    )
            else:
                # Remaining restarts: use random solutions
                print("   Starting from random solution...")
                current_picks = self._generate_random_picks(games_to_pick, available_points, pinned_teams)

            # Combine with fixed picks
            current_picks.update(player_fixed)

            # Evaluate initial solution
            current_prob = self._evaluate_picks(player_name, current_picks, fixed_picks)
            print(f"   Initial win probability: {current_prob:.4f}")

            # Track this initial solution
            all_combinations.append((current_picks.copy(), current_prob, restart))

            # Best solution seen this restart -- tracked separately from
            # current_picks/current_prob, which may wander to worse solutions
            # under simulated annealing (see initial_temperature).
            restart_best_picks = current_picks.copy()
            restart_best_prob = current_prob

            improvements = 0
            no_improvement_count = 0

            # Hill climbing iterations
            for i in range(iterations):
                # Generate neighbor solution
                neighbor_picks = self._get_neighbor_solution(
                    current_picks, games_to_pick, player_fixed, pinned_teams
                )

                # Evaluate neighbor
                neighbor_prob = self._evaluate_picks(player_name, neighbor_picks, fixed_picks)

                # Track this neighbor solution
                all_combinations.append((neighbor_picks.copy(), neighbor_prob, restart))

                # Accept if better, or -- under simulated annealing -- accept a
                # worse neighbor with probability exp(-delta / T) so the walk
                # can escape a mediocre local optimum instead of only ever
                # climbing uphill. Temperature decays linearly to 0 over the
                # restart, so later iterations behave like plain hill climbing.
                delta = neighbor_prob - current_prob
                if delta > 0:
                    accept = True
                elif initial_temperature > 0:
                    temperature = initial_temperature * (1 - i / iterations)
                    accept = (temperature > 0 and
                              np.random.random() < np.exp(delta / temperature))
                else:
                    accept = False

                if accept:
                    current_picks = neighbor_picks
                    current_prob = neighbor_prob
                    if delta > 0:
                        improvements += 1
                        no_improvement_count = 0
                    else:
                        no_improvement_count += 1
                else:
                    no_improvement_count += 1

                if neighbor_prob > restart_best_prob:
                    restart_best_picks = neighbor_picks.copy()
                    restart_best_prob = neighbor_prob

                # Early stopping if no improvement for a while. Skipped under
                # simulated annealing -- accepted sideways/downhill moves would
                # otherwise trigger it long before the temperature has decayed,
                # cutting the escape short.
                if initial_temperature <= 0 and no_improvement_count >= 100:
                    print(f"   Early stop at iteration {i+1} (no improvement for 100 iterations)")
                    break

                # Progress update every 100 iterations
                if (i + 1) % 100 == 0:
                    print(f"   Iteration {i+1}/{iterations}: {current_prob:.4f} ({improvements} improvements)")

            print(f"   Final win probability: {restart_best_prob:.4f} ({improvements} total improvements)")

            # Update best overall solution
            if restart_best_prob > best_overall_prob:
                best_overall_picks = restart_best_picks.copy()
                best_overall_prob = restart_best_prob
                print(f"   ⭐ New best solution!")

            # Print best solution so far after each restart (safety net for interruptions)
            print(f"\n   💾 Best solution so far (after {restart + 1}/{restarts} restarts):")
            print(f"      Win probability: {best_overall_prob:.4f}")
            if best_overall_picks:
                sorted_best = sorted(best_overall_picks.items(), key=lambda x: x[1], reverse=True)
                picks_summary = ", ".join(f"{team}({pts})" for team, pts in sorted_best)
                print(f"      Picks: {picks_summary}")

                # Save checkpoint to file
                checkpoint_file = "hill_climb_checkpoint.txt"
                with open(checkpoint_file, 'w') as f:
                    f.write(f"Hill Climbing Checkpoint - Restart {restart + 1}/{restarts}\n")
                    f.write(f"Win Probability: {best_overall_prob:.4f}\n")
                    f.write(f"\nBest Picks (sorted by confidence):\n")
                    for team, pts in sorted_best:
                        f.write(f"  {team}: {pts}\n")
                    f.write(f"\nCopy-paste format:\n")
                    paste_format = ", ".join(f"{team} {pts}" for team, pts in sorted_best)
                    f.write(f"{paste_format}\n")

        # Calculate summary statistics from top N combinations
        print(f"\n📊 CALCULATING SUMMARY STATISTICS...")
        print(f"   Total combinations explored: {len(all_combinations):,}")

        # Filter out combinations with zero win probability
        viable_combinations = [(picks, prob) for picks, prob, _ in all_combinations if prob > 0]
        print(f"   Viable combinations (win prob > 0): {len(viable_combinations):,}")

        # Sort viable combinations by win probability (descending)
        viable_combinations.sort(key=lambda x: x[1], reverse=True)

        # Take top N from viable combinations
        top_combinations = viable_combinations[:top_n]
        actual_n = len(top_combinations)
        print(f"   Analyzing top {actual_n} combinations")

        # Build summary statistics for each team
        team_stats = {}

        for picks, win_prob in top_combinations:
            for team, points in picks.items():
                if team not in team_stats:
                    team_stats[team] = {
                        'appearances': 0,
                        'total_points': 0,
                        'point_values': []
                    }

                team_stats[team]['appearances'] += 1
                team_stats[team]['total_points'] += points
                team_stats[team]['point_values'].append(points)

        # Convert to DataFrame
        summary_rows = []
        for team, stats in team_stats.items():
            frequency = stats['appearances'] / actual_n
            avg_points = stats['total_points'] / stats['appearances']
            point_values = stats['point_values']
            median_points = float(np.median(point_values))
            std_points = float(np.std(point_values)) if len(point_values) > 1 else 0.0

            summary_rows.append({
                'team': team,
                'frequency': frequency,
                'appearances': stats['appearances'],
                'avg_confidence': avg_points,
                'median_confidence': median_points,
                'std_confidence': std_points,
                'min_confidence': min(point_values),
                'max_confidence': max(point_values)
            })

        summary_df = pd.DataFrame(summary_rows)
        summary_df = summary_df.sort_values('frequency', ascending=False)

        print(f"\n📈 SUMMARY STATISTICS (Top {actual_n} combinations):")
        print(f"   {'Team':<8} {'Frequency':<12} {'Avg Pts':<10} {'Range'}")
        print(f"   {'-'*8} {'-'*12} {'-'*10} {'-'*15}")

        for _, row in summary_df.head(15).iterrows():
            team = row['team']
            freq = row['frequency']
            avg_conf = row['avg_confidence']
            min_conf = row['min_confidence']
            max_conf = row['max_confidence']

            # Add visual indicator for very high frequency (>80%)
            indicator = "🔒" if freq > 0.8 else "  "

            print(f"   {team:<8} {freq:>6.1%} ({row['appearances']:>4})  {avg_conf:>5.1f}      {min_conf:.0f}-{max_conf:.0f} {indicator}")

        if len(summary_df) > 15:
            print(f"   ... and {len(summary_df) - 15} more teams")

        print(f"\n✅ Best win probability found: {best_overall_prob:.4f}")
        if return_all_combinations:
            return best_overall_picks, summary_df, all_combinations
        return best_overall_picks, summary_df

    def _generate_greedy_picks(self, player_name: str, player_fixed: Dict[str, int],
                               games_to_pick: List[Game], available_points: set,
                               fixed_picks: Dict[str, Dict[str, int]],
                               pinned_teams: Dict[int, str] = None) -> Dict[str, int]:
        """Generate initial picks using a simple greedy heuristic based on Vegas odds.

        ``pinned_teams`` maps ``id(game)`` (Game is unhashable) to the team a
        team-pinned-only fixed pick requires for that game.
        """
        pinned_teams = pinned_teams or {}
        picks = {}
        remaining_points = sorted(list(available_points), reverse=True)

        # Sort games by certainty (most certain first)
        sorted_games = sorted(games_to_pick, key=lambda g: abs(g.vegas_win_prob - 0.5), reverse=True)

        for i, game in enumerate(sorted_games):
            if i >= len(remaining_points):
                break

            # A team-pinned-only game always uses its pinned team.
            if id(game) in pinned_teams:
                picks[pinned_teams[id(game)]] = remaining_points[i]
            # Otherwise pick the team favored by Vegas
            elif game.vegas_win_prob >= 0.5:
                picks[game.home_team] = remaining_points[i]
            else:
                picks[game.away_team] = remaining_points[i]

        return picks

    def _generate_random_picks(self, games_to_pick: List[Game],
                               available_points: set,
                               pinned_teams: Dict[int, str] = None) -> Dict[str, int]:
        """Generate random picks for initial solution.

        ``pinned_teams`` maps ``id(game)`` to the team a team-pinned-only
        fixed pick requires for that game.
        """
        pinned_teams = pinned_teams or {}
        picks = {}
        points_list = list(available_points)
        np.random.shuffle(points_list)

        for i, game in enumerate(games_to_pick):
            if i >= len(points_list):
                break

            # A team-pinned-only game always uses its pinned team; otherwise
            # randomly pick home or away.
            if id(game) in pinned_teams:
                team = pinned_teams[id(game)]
            else:
                team = game.home_team if np.random.random() < 0.5 else game.away_team
            picks[team] = points_list[i]

        return picks

    def _evaluate_picks(self, player_name: str, picks: Dict[str, int],
                        all_fixed_picks: Dict[str, Dict[str, int]]) -> float:
        """Evaluate a set of picks and return win probability."""
        # Format picks for simulation
        formatted_picks = all_fixed_picks.copy() if all_fixed_picks else {}
        formatted_picks[player_name] = picks

        # Run simulation with player_data if available (for mid-week optimization)
        player_data = getattr(self, '_optimization_player_data', None)
        stats = self.simulate_all(formatted_picks, player_data=player_data)
        return stats['win_pct'][player_name]

    def _get_neighbor_solution(self, current_picks: Dict[str, int],
                               games_to_pick: List[Game],
                               player_fixed: Dict[str, int],
                               pinned_teams: Dict[int, str] = None) -> Dict[str, int]:
        """Generate a neighbor solution by making a small change.

        Possible changes:
        1. Swap which team we pick in a random game (50% probability) --
           never a team-pinned-only game, since its team is fixed.
        2. Swap confidence values between two random games (50% probability)
           -- may include a team-pinned-only game, whose confidence is free.

        ``pinned_teams`` maps ``id(game)`` to the team a team-pinned-only
        fixed pick requires for that game.
        """
        pinned_teams = pinned_teams or {}
        neighbor = current_picks.copy()

        pinned_team_names = set(pinned_teams.values())
        # Teams whose game+confidence are both free (can flip to the other team)
        modifiable_teams = [
            team for team in neighbor.keys()
            if team not in player_fixed and team not in pinned_team_names
        ]
        # Teams whose confidence is free, including team-pinned-only games
        swappable_teams = [team for team in neighbor.keys() if team not in player_fixed]

        if len(swappable_teams) < 2:
            return neighbor  # Can't make meaningful changes

        if np.random.random() < 0.5 and len(modifiable_teams) >= 1:
            # Operation 1: Swap which team we pick in a game
            # Find a game where we picked one of the teams
            game_to_swap = None
            picked_team = None

            for game in games_to_pick:
                if game.home_team in modifiable_teams:
                    game_to_swap = game
                    picked_team = game.home_team
                    break
                elif game.away_team in modifiable_teams:
                    game_to_swap = game
                    picked_team = game.away_team
                    break

            if game_to_swap and picked_team:
                # Swap to the other team in this game
                other_team = game_to_swap.away_team if picked_team == game_to_swap.home_team else game_to_swap.home_team
                confidence = neighbor[picked_team]
                del neighbor[picked_team]
                neighbor[other_team] = confidence
        else:
            # Operation 2: Swap confidence values between two games
            if len(swappable_teams) >= 2:
                team1, team2 = np.random.choice(swappable_teams, size=2, replace=False)
                neighbor[team1], neighbor[team2] = neighbor[team2], neighbor[team1]

        return neighbor

    def assess_remaining_game_importance(self, player_name: str, current_standings: dict,
                                       player_picks: dict) -> pd.DataFrame:
        """
        Assess the importance of remaining games based on current standings and locked-in results.
        This is designed for mid-week/Sunday analysis when some games are completed.

        Args:
            player_name: Name of the player to analyze
            current_standings: Dict mapping player names to current points
            player_picks: Dict mapping players to their pick dictionaries
                Example: {'Player1': {'GB': 16, 'Cin': 15, ...}, 'Player2': {...}}

        Returns:
            DataFrame with remaining game importance analysis
        """
        if player_name not in current_standings:
            raise ValueError(f"Player {player_name} not found in current standings")
        
        # Get remaining games (those without actual outcomes)
        remaining_games = [g for g in self.games if g.actual_outcome is None]
        
        if not remaining_games:
            # No games remaining
            return pd.DataFrame()
        
        # Current player's position
        your_current_points = current_standings[player_name]
        sorted_standings = sorted(current_standings.items(), key=lambda x: x[1], reverse=True)
        your_current_rank = next(i for i, (name, _) in enumerate(sorted_standings, 1) if name == player_name)
        
        # Calculate maximum possible points for each player from remaining games
        max_remaining_points = {}
        for p_name, picks in player_picks.items():
            # Find confidence levels used in completed games
            used_conf = set()
            for game in self.games:
                if game.actual_outcome is not None:  # Completed game
                    for team in [game.home_team, game.away_team]:
                        if team in picks:
                            used_conf.add(picks[team])
                            break
            
            # Available confidence levels for remaining games
            all_conf = set(range(1, len(self.games) + 1))
            available_conf = all_conf - used_conf
            max_remaining = sum(sorted(list(available_conf), reverse=True)[:len(remaining_games)])
            max_remaining_points[p_name] = max_remaining
        
        # Analyze each remaining game
        game_impacts = []
        
        for game_idx, game in enumerate(remaining_games):
            game_id = f"{game.away_team}@{game.home_team}"
            
            # Get your pick and confidence for this game
            your_pick = None
            your_confidence = 0
            
            if player_name in player_picks:
                picks = player_picks[player_name]
                if game.home_team in picks:
                    your_pick = game.home_team
                    your_confidence = picks[game.home_team]
                elif game.away_team in picks:
                    your_pick = game.away_team  
                    your_confidence = picks[game.away_team]
            
            if your_pick is None:
                continue  # Skip games where we don't have picks
            
            # Simulate scenarios: you win this game vs you lose this game
            win_scenario_final = your_current_points + your_confidence
            loss_scenario_final = your_current_points
            
            # Count how many players you could beat/lose to based on this game
            players_you_could_pass = 0
            players_who_could_pass_you = 0
            
            for other_name, other_current_points in current_standings.items():
                if other_name == player_name:
                    continue
                    
                other_max_possible = other_current_points + max_remaining_points.get(other_name, 0)
                
                # If you win this game, could you pass them?
                if win_scenario_final > other_max_possible and your_current_points <= other_current_points:
                    players_you_could_pass += 1
                
                # If you lose this game, could they pass you?
                if other_max_possible > loss_scenario_final and other_current_points <= your_current_points:
                    players_who_could_pass_you += 1
            
            # Calculate importance based on Vegas probability and positional impact
            vegas_win_prob = game.vegas_win_prob if your_pick == game.home_team else (1.0 - game.vegas_win_prob)
            
            # Higher importance for:
            # - Close games (uncertainty)
            # - High confidence bids
            # - Games that affect many position changes
            # - Games late in remaining schedule (fewer chances left)
            
            uncertainty_factor = 1.0 - abs(vegas_win_prob - 0.5) * 2  # 0 to 1, higher for closer games
            confidence_factor = your_confidence / 16.0  # Normalize confidence
            position_factor = (players_you_could_pass + players_who_could_pass_you) / len(current_standings)
            scarcity_factor = (len(remaining_games) - game_idx) / len(remaining_games)  # Later games more important
            
            # Combined importance score (0 to 1)
            importance_score = (uncertainty_factor * 0.3 + 
                              confidence_factor * 0.3 + 
                              position_factor * 0.2 + 
                              scarcity_factor * 0.2)
            
            game_impacts.append({
                'game': game_id,
                'pick': your_pick,
                'points_bid': your_confidence,
                'vegas_win_prob': vegas_win_prob,
                'uncertainty_factor': uncertainty_factor,
                'confidence_factor': confidence_factor, 
                'position_factor': position_factor,
                'scarcity_factor': scarcity_factor,
                'importance_score': importance_score,
                'players_could_pass': players_you_could_pass,
                'players_could_pass_you': players_who_could_pass_you,
                'current_rank': your_current_rank
            })
        
        results = pd.DataFrame(game_impacts)
        
        if len(results) > 0:
            # Sort by importance score
            results = results.sort_values('importance_score', ascending=False)
        
        return results
