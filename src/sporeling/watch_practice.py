"""Pages to watch a spore practise, before and after: `python -m sporeling.watch_practice ["swim fast" ...]`.

For each finished drill of a practice run it plays one round twice from the same start, with learning off: as the spore was born, and with
what its best pupil learnt. A drill that is not finished yet only gets the first. The pages open in any browser.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.brain import SHAPES, Parts
from sporeling.practice import DECISIONS, DRILLS, MEASURES, OUTPUT, SPORE, WORLD, Usual, begin, drill_named, load_genes, practise, quiet_world
from sporeling.recording import record
from sporeling.world import World

# ---- settings ----
RUN: str | None = None  # a folder in `runs/practice`; None takes the newest
START = 1000  # picks the start of the round, which no pupil has met


def learnt_by_best(folder: Path, name: str) -> tuple[Parts[jax.Array], str] | None:
    """The connections of the pupil with the best tests, and which it was, or None if the drill is not finished."""
    path = folder / "results.json"
    results = json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else []
    scores = next((result["after"] for result in results if result["drill"] == name), None)
    if scores is None:
        return None
    best = int(np.argmax(scores))
    with np.load(folder / f"{name.replace(' ', '-')}.npz") as saved:
        weights = Parts(*(jnp.asarray(saved[f"arr_{i}"][best]) for i in range(len(SHAPES))))
    return weights, f"pupil {best + 1}, the best of {len(scores)}"


def film(name: str, weights: Parts[jax.Array], quiet: World, title: str, note: str, path: Path) -> Path:
    """Play one round of a drill with these connections, with learning off, and write its page."""
    drill = drill_named(name)
    genes = quiet.spores.genes._replace(learn_rate=jnp.zeros(WORLD.n_spores))
    everyone = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (WORLD.n_spores, *leaf.shape)), weights)
    now = begin(jax.random.key(START), quiet._replace(spores=quiet.spores._replace(genes=genes)), everyone, drill, Usual(jnp.zeros(()), jnp.zeros(())))
    onward = jax.jit(lambda now: practise(now, drill)[0])

    def step(_: World) -> World:
        nonlocal now
        now = onward(now)
        return now.world

    return record(now.world, WORLD, title, note, n_frames=DECISIONS, decisions_per_frame=1, block=1, step=step)[1].save_html(path)


def run_watch_practice(drills: tuple[str, ...] = DRILLS) -> list[Path]:
    """Write the pages beside the run they show."""
    folder = OUTPUT / RUN if RUN else max(path for path in OUTPUT.iterdir() if path.is_dir())
    quiet = quiet_world(load_genes(SPORE))
    born = jax.tree.map(lambda leaf: leaf[0], quiet.spores.genes.weights)
    pages: list[Path] = []
    for name in drills:
        file = folder / "watch" / name.replace(" ", "-")
        about = f"One round, scored in {MEASURES[name]}. Learning is off while you watch."
        pages.append(film(name, born, quiet, f"{name.capitalize()}: as born", about, file.with_name(f"{file.name}-before.html")))
        if found := learnt_by_best(folder, name):
            weights, who = found
            pages.append(film(name, weights, quiet, f"{name.capitalize()}: after practice", f"{about} This is {who}.", file.with_name(f"{file.name}-after.html")))
        print("\n".join(str(page) for page in pages[-2:]), flush=True)
    return pages


if __name__ == "__main__":
    run_watch_practice(tuple(sys.argv[1:]) or DRILLS)
