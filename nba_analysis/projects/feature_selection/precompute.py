"""Precompute the 30-team rankings shown in "Comparação entre times".

Run after changing the selection methods:

    python -m nba_analysis.projects.feature_selection.precompute

Each target/framing/window takes ~15 s on a 4-core machine (120 combinations). On a small shared host
the same work would exceed the web server's request timeout, so the results ship with the app.
"""

import json
import sys
import time
from datetime import date

from .selection import CROSS_TEAM_CACHE, cache_key, compute_cross_team
from .variables import DEFAULT_WINDOW, TARGETS, WINDOWS

TOP = 5


def combinations():
    for target in TARGETS:
        for window in WINDOWS:
            yield target, "next", window
        yield target, "same", DEFAULT_WINDOW


def main():
    entries = {}
    combos = list(combinations())
    start = time.time()
    for i, (target, mode, window) in enumerate(combos, start=1):
        entries[cache_key(target, mode, window, TOP)] = compute_cross_team(target, mode, window, TOP)
        print(f"[{i}/{len(combos)}] {target} {mode} {window} ({time.time() - start:.0f}s)", file=sys.stderr, flush=True)
    CROSS_TEAM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated": date.today().isoformat(), "top": TOP, "entries": entries}
    with open(CROSS_TEAM_CACHE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    print(f"Saved {len(entries)} combinations to {CROSS_TEAM_CACHE}", file=sys.stderr)


if __name__ == "__main__":
    main()
