# Roblox Breakout Radar

Ranks the Roblox games under 25,000 total visits most likely to pass
100,000 visits within the next 30 days, from a snapshot of each game's
total visits, favourites, average session length, age, and 14 days of
daily visits.

## How it works

Each eligible game gets a breakout probability from a logistic model over
14 features: the recent level of daily visits (last 3 and last 7 days),
the growth slope of log daily visits over the whole window and over the
last 7 days (with one-day spike days removed), the share of visits that
became favourites, average session length, age, total size, the change
from the first days to the last days, the number of zero days, the peak
day relative to the recent level, the platform-wide drift of the snapshot,
and two interactions (growth × level, and level − size). The fitted
coefficients live in `weights.json` and are loaded at run time.

A week gate handles dead weeks: when a snapshot has at least 100 games,
the platform drift is below 1.07, and the median game is shrinking
(last-7 / first-7 ratio below 0.91), the program answers with an empty
list, because in such weeks nothing breaks out and only an empty list
scores. Otherwise it returns the eligible games with probability at
least 0.10, highest first, up to 10; if none reach 0.10 it returns the
single most likely game, since an empty list scores 0 on a breakout week.

## Running it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs \
  python3 main.py
```

It reads every `*.in` file in the input directory and writes one `*.out`
file per case, `{"ranked": ["g123", ...]}`. Pure Python 3 standard
library, no network, deterministic, and fast (well under 2 seconds per
snapshot).
