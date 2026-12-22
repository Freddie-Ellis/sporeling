"""Fast mode: evolve spores over many worlds with no rendering: `python -m sporeling.fast`.

Each round is one world, run until its time is up or everything has died. Its longest-lived spores found the next one.
Everything is kept, so `python -m sporeling.replay` can render any moment, and `python -m sporeling.live` does the
same with a window onto it.
"""

import itertools
import shutil
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from sporeling.config import WorldConfig
from sporeling.history import load_founders, moments_to_watch, run_history
from sporeling.life import Founders
from sporeling.world import World

# ---- settings ----
RUNS = Path(__file__).resolve().parents[2] / "runs" / "history"
WORLD = WorldConfig()  # change the world here
ROUNDS = 10
DECISIONS = 30_000  # most in one round; each is WORLD.steps_per_decision solver steps
DECISIONS_PER_STAT = 25
STATS_PER_SNAPSHOT = 40  # a replay recomputes at most this many statistics' worth of decisions first
KEEP_SNAPSHOTS = 10  # latest rounds of an endless run that can still be replayed
SEED = 0  # of the first round; each round gets its own water, light and starting places
FOUNDERS: Path | None = None  # a longest_lived.npz to carry on from; None starts with unrelated random spores


def newest_survivors(config: WorldConfig, runs: Path = RUNS) -> Founders | None:
    """The longest-lived spores of the last round that finished, if there is one."""
    saved = sorted(runs.glob("*/round-*/longest_lived.npz"))
    if not saved:
        return None
    try:
        return load_founders(saved[-1], config)
    except ValueError as error:
        print(f"  starting from random spores instead: {error}", flush=True)
        return None


def evolve(
    config: WorldConfig,
    founders: Founders | None,
    rounds: int | None,
    decisions: int,
    seed: int,
    runs: Path = RUNS,
    begin: Callable[[int, bool], None] | None = None,
    look_in: Callable[[World], None] | None = None,
) -> Path:
    """Run worlds one after another, each founded by the longest-lived spores of the one before. No `rounds` means for ever.

    `begin` is told the number of each round and whether it has founders; `look_in` is as in `run_history`.
    """
    folder = runs / f"{datetime.now():%Y%m%d-%H%M%S}-seed{seed}"
    for number in itertools.count(1) if rounds is None else range(1, rounds + 1):
        place, start = folder / f"round-{number:03d}", time.perf_counter()
        if begin:
            begin(number, founders is not None)
        world = run_history(
            place, config, seed * 1000 + number, decisions, DECISIONS_PER_STAT, STATS_PER_SNAPSHOT, founders, look_in
        )
        alive, tally = int(world.spores.alive.sum()), world.tally
        ending = f"{alive} alive at the end" if alive else f"all dead by step {int(world.time)}"
        print(
            f"Round {number}: {ending}; {int(tally.births)} births, {int(tally.killed)} killed, {int(tally.starved)} starved, "
            f"{int(tally.aged)} died of old age ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
        moments_to_watch(place)
        founders = load_founders(place / "longest_lived.npz", config)
        old = folder / f"round-{number - KEEP_SNAPSHOTS:03d}" / "snapshots"
        if rounds is None and old.exists():
            shutil.rmtree(old)  # an endless run would fill the disk; its statistics and survivors stay
    print(f"Saved in {folder}")
    return folder


def run_fast() -> Path:
    """Run every round, printing how each one went."""
    return evolve(WORLD, load_founders(FOUNDERS, WORLD) if FOUNDERS else None, ROUNDS, DECISIONS, SEED)


if __name__ == "__main__":
    run_fast()
