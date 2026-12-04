"""Rank Roblox games most likely to break out past 100k visits.

Reads every ``*.in`` snapshot from $MAKEFUN_INPUT_DIR (default /input) and
writes one ``*.out`` answer per case to $MAKEFUN_OUTPUT_DIR (default
/output).  Pure standard library, deterministic, no network.

Method: a logistic model over 14 per-game features (recent level, growth
slopes with spike days removed, favourites share, session length, age,
size, level change, zero days, spike ratio, platform drift and two
interactions).  On a week where the whole platform is drifting down and
the typical game is shrinking, nothing breaks out, so the answer is empty.
"""

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ELIGIBLE_VISITS = 25000
KEEP_AT = 0.10
MAX_PICKS = 10
GATE_MIN_GAMES = 100
GATE_DRIFT = 1.07
GATE_MEDIAN_RATIO = 0.91


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _is_spike(series, idx):
    """True when one day dwarfs the rest of the window and is large."""
    rest = [v for j, v in enumerate(series) if j != idx]
    if not rest:
        return False
    return series[idx] > 4.0 * _median(rest) and series[idx] > 500


def _slope_of(points):
    """Least-squares slope of (x, y) points; 0 when too few points."""
    if len(points) < 2:
        return 0.0
    mx = _mean([p[0] for p in points])
    my = _mean([p[1] for p in points])
    denom = sum((x - mx) ** 2 for x, _ in points)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in points) / denom


def _trend(series):
    """Least-squares slope of log(daily + 1) against day index.

    Spike days are dropped first.  Returns 0 when too few points survive.
    """
    points = [
        (i, math.log(v + 1.0))
        for i, v in enumerate(series)
        if not _is_spike(series, i)
    ]
    return _slope_of(points)


def _tail_median(nonzero, count):
    """Median of the last `count` non-zero daily visits (0 if none)."""
    if not nonzero:
        return 0.0
    return _median(nonzero[-count:])


def _window_sums(daily):
    """(sum of first 7 days, sum of last 7 days) of one game's history."""
    return sum(daily[:7]), sum(daily[-7:])


def platform_stats(games):
    """Platform drift and the median per-game last-7 / first-7 ratio."""
    first_total = 0
    last_total = 0
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        first, last = _window_sums(daily)
        first_total += first
        last_total += last
        if first > 0:
            ratios.append(last / first)
    drift = (last_total / first_total) if first_total > 0 else 1.0
    return drift, _median(ratios)


def game_features(game, drift):
    """The 14 features, in the order the fitted weights expect."""
    daily = [int(v) for v in (game.get("daily_visits") or [])]
    nonzero = [v for v in daily if v > 0]
    recent3 = _tail_median(nonzero, 3)
    recent7 = _tail_median(nonzero, 7)
    level = math.log(recent3 + 1.0)
    level7 = math.log(recent7 + 1.0)
    growth = _trend(daily)
    # Last-7 slope: spike days are judged against the whole window, so a
    # day that spikes in the full history is dropped here too, even if it
    # would not look like a spike inside the short tail alone.
    spiked = {i for i in range(len(daily)) if _is_spike(daily, i)}
    tail = daily[-7:]
    offset = len(daily) - len(tail)
    growth7 = _slope_of(
        [
            (i, math.log(v + 1.0))
            for i, v in enumerate(tail)
            if (offset + i) not in spiked
        ]
    )
    visits = int(game.get("visits") or 0)
    fav_share = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    age = math.log(max(int(game.get("days_since_release") or 1), 1))
    size = math.log(visits + 1.0)
    first_mean = _mean(nonzero[:3])
    change = math.log((recent3 + 1.0) / (first_mean + 1.0))
    zeros = float(sum(1 for v in daily if v == 0))
    peak = (max(daily) if daily else 0) / (recent3 + 1.0)
    return [
        level,
        level7,
        growth,
        growth7,
        fav_share,
        session,
        age,
        size,
        change,
        zeros,
        peak,
        drift,
        growth * level,
        level - size,
    ]


def breakout_chance(features, params):
    """Sigmoid of the standardised linear score."""
    mu = params["mu"]
    sd = params["sd"]
    weights = params["weights"]
    total = params["bias"]
    for value, centre, spread, weight in zip(features, mu, sd, weights):
        total += weight * (value - centre) / spread
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    exp_total = math.exp(total)
    return exp_total / (1.0 + exp_total)


def rank_snapshot(snapshot, params):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    if not games:
        return []
    drift, median_ratio = platform_stats(games)
    if (
        len(games) >= GATE_MIN_GAMES
        and drift < GATE_DRIFT
        and median_ratio < GATE_MEDIAN_RATIO
    ):
        return []  # a dead week: nothing breaks out, only empty scores
    scored = []
    for game in games:
        visits = int(game.get("visits") or 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        chance = breakout_chance(game_features(game, drift), params)
        scored.append((chance, str(game.get("id"))))
    if not scored:
        return []
    # Highest chance first; game id breaks ties so output is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    strong = [gid for chance, gid in scored if chance >= KEEP_AT]
    if strong:
        return strong[:MAX_PICKS]
    return [scored[0][1]]  # a breakout week: never answer empty


def load_params():
    with open(HERE / "weights.json", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    params = load_params()
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        try:
            with open(in_path, encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except Exception:
            snapshot = {"games": []}
        try:
            ranked = rank_snapshot(snapshot, params)
        except Exception:
            ranked = []
        out_path = out_dir / (in_path.stem + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"ranked": ranked}, handle)
            handle.write("\n")


if __name__ == "__main__":
    main()
