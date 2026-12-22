"""How varied the spores of a saved run are, round by round: `python -m sporeling.diversity`.

Reads only `births.csv`, so it works on any finished round, needs no GPU and cannot disturb a run. Two measures are taken
over each group of births in a row:

- **body types:** the effective number of different bodies (Leinster and Cobbold 2012, order 2). Many copies of one body
  count as 1, and k equally common, very different bodies as k. Nobody has to decide where one species ends.
- **founding lines:** from how many of the spores that began the round those born are descended.

Measuring changes nothing in the world: spores are never rewarded for being different.
"""

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

from sporeling.body import MAX_ARMOUR, MAX_DEPTH, MAX_FIN, MAX_JAW, MAX_RADIUS, MIN_JAW, MIN_RADIUS, N_PARTS

# ---- settings ----
RUNS = Path(__file__).resolve().parents[2] / "runs" / "history"
RUN: Path | None = None  # a run folder; None takes the newest
GROUP = 200  # births measured together
ALIKE_WITHIN = 0.15  # distance at which two bodies are 37% alike, as a share of the range each trait can take
# TODO: 0.15 was chosen, not measured. Runs with habitats will show whether bodies that look distinct count as distinct.

FULL_RANGE: dict[str, float] = {
    "trunk_radius": MAX_RADIUS - MIN_RADIUS,
    "fin_length": N_PARTS * MAX_FIN,
    "spike_length": N_PARTS * MAX_FIN,
    "jaw": MAX_JAW - MIN_JAW,
    "armour": MAX_ARMOUR,
    "parts": N_PARTS,
    "muscle_length": N_PARTS * MAX_FIN,
    "fat_length": N_PARTS * MAX_FIN,
    "joints": MAX_DEPTH,
}


class Variety(NamedTuple):
    """Diversity of one group of births."""

    step: int  # when the last of them was born
    body_types: float
    lines: int


def body_types(traits: np.ndarray, alike_within: float = ALIKE_WITHIN) -> float:
    """Effective number of different bodies among rows of traits, each scaled by its full range."""
    apart = np.linalg.norm(traits[:, None] - traits[None], axis=-1)
    return float(1 / np.exp(-apart / alike_within).mean())


def founders_of(ids: list[int], parents: dict[int, int]) -> set[int]:
    """The spores at the root of each family tree. Founders are the ones with no recorded birth."""
    roots = set()
    for spore in ids:
        while spore in parents:
            spore = parents[spore]
        roots.add(spore)
    return roots


def measure_round(births: Path, group: int = GROUP) -> list[Variety]:
    """Diversity of each full group of births in one round, in order."""
    with births.open(encoding="utf-8") as file:
        rows = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(file)]
    parents = {int(row["id"]): int(row["parent"]) for row in rows}
    found = []
    for start in range(0, len(rows) - group + 1, group):
        part = rows[start : start + group]
        traits = np.array([[row.get(name, 0.0) / size for name, size in FULL_RANGE.items()] for row in part])
        lines = founders_of([int(row["id"]) for row in part], parents)
        found.append(Variety(int(part[-1]["step"]), body_types(traits), len(lines)))
    return found


def run_diversity(run: Path | None = RUN) -> None:
    """Print how diversity changed within every round of a run."""
    folder = run or max(path for path in RUNS.iterdir() if path.is_dir())
    print(f"{folder.name}: first, middle and last {GROUP} births of each round")
    for births in sorted(folder.glob("round-*/births.csv")):
        found = measure_round(births)
        if not found:
            continue
        picks = (found[0], found[len(found) // 2], found[-1])
        kinds = " -> ".join(f"{pick.body_types:.2f}" for pick in picks)
        lines = " -> ".join(str(pick.lines) for pick in picks)
        print(f"  {births.parent.name}: body types {kinds}; founding lines {lines} (to step {found[-1].step})")


if __name__ == "__main__":
    run_diversity()
