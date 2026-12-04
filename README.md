# Undervisited Radar: Rank the Next Roblox Breakout

Entry for make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 paid
places). The program reads one snapshot of Roblox game records per test
case from `/input/<id>.in` and writes a ranked shortlist of at most 10
game ids to `/output/<id>.out`.

## Method

A logistic model fitted on the kit's 12 public practice snapshots (2,325
eligible games, 68 breakouts). Each eligible game (under 25,000 total
visits) gets a breakout probability from 14 features: spike-robust recent
level (median of the last 3 / 7 non-zero daily visits), log-linear growth
slopes over the whole window and the last 7 days with one-day spikes
dropped, favourites / visits, average session length, log age, log total
visits, growth over the window, zero-day count, spike ratio, the week's
platform drift, and two interactions. The fitted weights live in
`main.py`; the model was built and checked against the practice
snapshots with the kit's own checker.

## Week kind

Some weeks nothing breaks out, and only an empty list scores there. The
practice weeks show it in the platform signals: total drift (last 7 days
over first 7) is 0.98-1.06 on no-breakout weeks vs 1.09-1.70 on breakout
weeks, and the median per-game 7-day ratio is 0.86-0.89 vs 0.95-1.30.
On a full snapshot (100+ games) where both signals sit below their gaps
(drift < 1.07 and median ratio < 0.91) the answer is the empty list.

## Picks

Otherwise the eligible games with breakout probability >= 0.10 are
ranked first, up to 10 (extra wrong picks dilute the score). If no game
clears the floor, the single most likely game is picked instead: an
empty list scores 0 on a breakout week, one pick might score.

## Local score

52 / 100 dev points on the kit's 13 public examples (mean case score
0.586): the brief's example plus 3 practice weeks pass at their bars,
and all 3 no-breakout practice weeks are correctly answered empty.

## Run

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR (default /input),
                  # writes $MAKEFUN_OUTPUT_DIR (default /output)
```

Pure Python 3 standard library, deterministic, no network.
