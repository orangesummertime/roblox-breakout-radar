#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot in MAKEFUN_INPUT_DIR (default /input) and writes one
ranked shortlist per snapshot to MAKEFUN_OUTPUT_DIR (default /output).

Method
------
A game breaks out when it is eligible (under 25,000 total visits) and its
visits plus the next 30 days' visits reach 100,000. From the kit's 12 public
practice snapshots I fitted a logistic model on 14 per-game features:

  * recent level: log of the median of the last 3 (non-zero) daily visits,
    and of the last 7 days - a spike-robust level, so one viral day cannot
    fake a high level;
  * growth: log-linear slope of daily visits over the whole window and over
    the last 7 days, fitted after dropping one-day spikes (a day over 4x the
    median of the others and over 500 visits);
  * staying power: favourites / visits and average session minutes;
  * age: log days since release (young games still ramping score higher);
  * total visits (closer to the 25k cap needs less growth to reach 100k);
  * growth over the window: recent level vs the first 3 non-zero days;
  * newness: count of zero days (a game released days ago has leading zeros);
  * spike ratio: max day over recent level (a fading spike scores low);
  * the week's platform drift (last 7 days' total daily visits over the
    first 7), which shifts every game's odds a little.

The weights below are that fit (standardised features, L2 logistic
regression on all 2,325 eligible games of the 12 practice snapshots,
68 breakouts). On those snapshots the model scores a mean of 0.55 per
case under the contest's own scoring, and passes 6 of 12 at the 0.4 bar.

Week kind
---------
Some weeks nothing breaks out, and on those only an empty list scores.
The rules say a no-breakout week is slower and weaker across the whole
platform, and the practice data shows it twice over: total platform drift
(last 7 days over first 7) is 0.98-1.06 on no-breakout weeks vs 1.09-1.70
on breakout weeks, and the median per-game 7-day ratio is 0.86-0.89 vs
0.95-1.30. So on a full snapshot (100+ games) where BOTH are below their
gaps (drift < 1.07 and median ratio < 0.91) the answer is the empty list.
Tiny snapshots (like the brief's 2-game example) skip the gate: there the
only eligible game is the pick.

Picks
-----
Otherwise the 10 eligible games with the highest breakout probability are
ranked first, keeping only those with probability >= 0.10: extra wrong
picks dilute the score, since the denominator grows with the longer of
the pick list and the breakout list. Ties break by game id, so two runs
over the same input write the same bytes.
"""

import json
import math
import os
import sys

# Fitted on the 12 public practice snapshots (see module docstring).
MU = [4.699264, 4.647748, 0.085402, 0.103853, 0.052467, 13.89871, 3.572775,
      8.060291, 0.14093, 2.068387, 2.415895, 1.236141, 0.480931, -3.361027]
SD = [1.531144, 1.4911, 0.17307, 0.320975, 0.029847, 7.748136, 1.581743,
      1.31499, 0.77045, 4.02776, 4.091389, 0.212167, 1.004225, 1.495072]
W = [-0.17079, 2.171997, -0.251781, 0.366095, 0.465416, 0.307117, -0.763007,
     -0.223859, 0.929313, -0.57462, -1.560899, 0.592464, 0.165185, 0.021984]
B = -6.275903

DRIFT_GATE = 1.07
MEDIAN_RATIO_GATE = 0.91
PROB_FLOOR = 0.10
MAX_PICKS = 10
ELIGIBLE_BELOW = 25000


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def log_slope(days, values):
    """Slope of log(daily + 1) against day, for the kept (non-spike) days."""
    if len(values) < 3 or days[-1] - days[0] < 2:
        return 0.0
    xm = sum(days) / len(days)
    ym = sum(math.log(v + 1.0) for v in values) / len(values)
    num = 0.0
    den = 0.0
    for d, v in zip(days, values):
        num += (d - xm) * (math.log(v + 1.0) - ym)
        den += (d - xm) * (d - xm)
    return num / den if den > 1e-9 else 0.0


def game_features(game, drift):
    daily = [float(v) for v in game.get("daily_visits", [])]
    n = len(daily)
    nonzero = [v for v in daily if v > 0]
    last3 = [v for v in daily[-3:] if v > 0]
    last7 = [v for v in daily[-7:] if v > 0]
    level3 = median(last3) if last3 else (nonzero[-1] if nonzero else 0.0)
    level7 = median(last7) if last7 else (nonzero[-1] if nonzero else 0.0)
    # Drop one-day spikes before fitting the slope: a day over 4x the
    # median of the other days and over 500 visits is a spike, not growth.
    keep_days = []
    keep_vals = []
    for i, v in enumerate(daily):
        others = daily[:i] + daily[i + 1:]
        med = median(others) if others else 0.0
        if v > 4.0 * max(1.0, med) and v > 500:
            continue
        keep_days.append(i)
        keep_vals.append(v)
    slope_all = log_slope(keep_days, keep_vals)
    recent = [(d, v) for d, v in zip(keep_days, keep_vals) if d >= n - 7]
    slope_recent = log_slope([d for d, _ in recent], [v for _, v in recent])
    first3 = nonzero[:3]
    first_level = sum(first3) / len(first3) if first3 else 0.0
    visits = float(game.get("visits", 0))
    fav_ratio = float(game.get("favorites", 0)) / visits if visits > 0 else 0.0
    age = max(1, int(game.get("days_since_release", 1)))
    return [
        math.log(level3 + 1.0),
        math.log(level7 + 1.0),
        slope_all,
        slope_recent,
        fav_ratio,
        float(game.get("avg_session_min", 0.0)),
        math.log(age),
        math.log(visits + 1.0),
        math.log((level3 + 1.0) / (first_level + 1.0)),
        float(sum(1 for v in daily if v == 0)),
        (max(daily) if daily else 0.0) / (level3 + 1.0),
        drift,
        slope_all * math.log(level3 + 1.0),
        math.log(level3 + 1.0) - math.log(visits + 1.0),
    ]


def breakout_probability(game, drift):
    feats = game_features(game, drift)
    z = B
    for wi, mu, sd, xi in zip(W, MU, SD, feats):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def week_signals(games):
    """Platform drift and median per-game 7-day ratio for one snapshot."""
    first = 0.0
    last = 0.0
    ratios = []
    for game in games:
        daily = [float(v) for v in game.get("daily_visits", [])]
        f = sum(daily[:7])
        l = sum(daily[-7:])
        first += f
        last += l
        if f > 0:
            ratios.append(l / f)
    drift = last / first if first > 0 else 1.0
    return drift, median(ratios) if ratios else 1.0


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    drift, med_ratio = week_signals(games)
    # A week where nothing breaks out: only the empty list scores. The
    # practice weeks show it in both platform signals at once; tiny
    # snapshots carry no week signal, so they skip the gate.
    if len(games) >= 100 and drift < DRIFT_GATE and med_ratio < MEDIAN_RATIO_GATE:
        return []
    scored = []
    for game in games:
        if float(game.get("visits", 0)) >= ELIGIBLE_BELOW:
            continue
        p = breakout_probability(game, drift)
        scored.append((-p, str(game.get("id", "")), p))
    scored.sort()
    picks = [gid for _, gid, p in scored[:MAX_PICKS] if p >= PROB_FLOOR]
    if not picks and scored:
        # No game cleared the floor, but an empty list scores 0 on a
        # breakout week while one pick might score: take the single most
        # likely game. (The no-breakout gate above already returned [].)
        picks = [scored[0][1]]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
