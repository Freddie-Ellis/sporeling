"""Pages to watch the swimmers that were bred: `python -m sporeling.watch_breeding [folder in runs/breeding]`, the newest run if none is named.

One page has the best spore beside spore 869 as it was born, another the best of each of up to four families. Each is one round from a start nobody
has met, with learning off. For a skill with a target each spore has water of its own, so there is one page each, all from the same start. The pages open in any browser and are kept in `watch/` beside the run.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import sporeling.pacing as pacing
from sporeling.breeding import DECISIONS, LEG, OUTPUT, ROOM, Lap, _begin, join, load_many, pool, swim_on, take
from sporeling.genes import Genes
from sporeling.plan import grow_bodies
from sporeling.practice import SPORE, load_genes
from sporeling.recording import record
from sporeling.targets import ALONE, SKILLS, Rooms, Skill, begin, go_on
from sporeling.world import World, create

# ---- settings ----
SIDE = 2  # rooms along each side of the water on a page, so at most four spores
START = 1000  # picks the start of the round
ALONE_PAGES = 2  # families shown for a skill with a target; each page takes a few minutes


def best_of_families(folder: Path, most: int) -> tuple[Genes, list[int]]:
    """The best last parent of each family, best first, and the families."""
    last = json.loads((folder / "generations.json").read_text(encoding="utf-8"))["generations"][-1]
    families = [last["family"][i] for i in last["chosen"]]
    places = [families.index(family) for family in dict.fromkeys(families)][:most]
    return take(load_many(folder / "parents.npz"), np.array(places)), [families[i] for i in places]


def film(genes: Genes, title: str, note: str, path: Path) -> Path:
    """Play one round of up to four spores together and write its page."""
    config, count = pool(SIDE), genes.hue.shape[0]
    n = config.n_spores
    everyone = take(genes, np.arange(n) % count)
    everyone = everyone._replace(learn_rate=jnp.zeros(n), hue=jnp.arange(n) % count / count)  # colours that are easy to tell apart
    start = _begin(jax.random.key(START), create(jax.random.key(0), config), everyone, grow_bodies(everyone.body), everyone.weights, jnp.arange(n) < count, config)
    lap = Lap(start, jnp.zeros((LEG + 1, n, 2)), jnp.zeros(n), jnp.zeros(()))
    onward = jax.jit(lambda lap: swim_on(lap, jnp.zeros(n), config)[0])

    def step(_: World) -> World:
        nonlocal lap
        lap = onward(lap)
        return lap.world

    return record(start, config, title, note, n_frames=DECISIONS, decisions_per_frame=1, block=1, step=step)[1].save_html(path)


def film_alone(genes: Genes, skill: Skill, title: str, note: str, path: Path) -> Path:
    """Play one round of one spore with a target and write its page."""
    genes = genes._replace(learn_rate=jnp.zeros(1))
    trip = begin(jax.random.key(START), Rooms(skill).quiet, genes, grow_bodies(genes.body), skill, False, ALONE)
    start, onward = trip.world, jax.jit(lambda trip: go_on(trip, skill, False, ALONE))

    def step(_: World) -> World:
        nonlocal trip
        trip = onward(trip)
        return trip.world

    recording = record(start, ALONE, title, note, n_frames=DECISIONS, decisions_per_frame=1, block=1, step=step)[1]
    print(path.name, {name: round(float(value), 2) for name, value in trip.sums._asdict().items()})
    return recording.save_html(path)


def film_pace(genes: Genes, title: str, note: str, path: Path) -> Path:
    """Play one round of one spore that food comes to now and then, and write its page."""
    genes = genes._replace(learn_rate=jnp.zeros(1))
    trip, patch = pacing.begin(jax.random.key(START), pacing.Rooms().quiet, genes, grow_bodies(genes.body)), pacing.food_patch()
    start, onward = trip.world, jax.jit(lambda trip: pacing.go_on(trip, patch, False))

    def step(_: World) -> World:
        nonlocal trip
        trip = onward(trip)
        return trip.world

    recording = record(start, pacing.WATER, title, note, n_frames=pacing.DECISIONS, decisions_per_frame=1, block=1, step=step)[1]
    print(path.name, {name: round(float(value), 2) for name, value in trip.sums._asdict().items() if not isinstance(value, pacing.Pace)})
    return recording.save_html(path)


def run_watch_breeding(name: str | None = None) -> list[Path]:
    folder = OUTPUT / name if name else max(path for path in OUTPUT.iterdir() if (path / "parents.npz").exists())
    genes, families = best_of_families(folder, SIDE**2)
    skill = json.loads((folder / "generations.json").read_text(encoding="utf-8"))["plan"]["skill"]
    if skill == "pace":
        about = "One round in still water. Food comes four times, near or far, and soon goes again. Nothing but eating refills energy. Learning is off, and every page has the same start and the same luck."
        pages = [film_pace(load_genes(SPORE), "Spore 869 as it was born: when to hurry", about, folder / "watch" / "869.html")]
        pages += [film_pace(take(genes, np.array([i])), f"Bred for when to hurry: family {family}", about, folder / "watch" / f"family-{family}.html") for i, family in enumerate(families[:ALONE_PAGES])]
        print("\n".join(str(page) for page in pages))
        return pages
    if skill == "blend":
        both, best = "bred to swim fast and find food", take(genes, np.array([0]))
        fast = best_of_families(max(OUTPUT.glob("2026*-fast-seed0-no-practice")), 1)[0]
        about = f"One round in still water, {SIDE * ROOM} cells wide, with no food. Learning is off while you watch. Spore 1 is 869 as it was born, spore 2 the fastest of those bred for speed alone, spore 3 family {families[0]}, {both}."
        pages = [film(join(load_genes(SPORE), fast, best), "Swimming: 869, the fast champion and the blend", about, folder / "watch" / "swimming.html")]
        about = f"One round in still water, {ALONE.nx} cells wide, from the same start as the other pages. Learning is off while you watch."
        pages += [film_alone(fast, "food", "Bred for speed alone: finding food", about, folder / "watch" / "food-fast-champion.html")]
        pages += [film_alone(take(genes, np.array([i])), "food", f"Family {family}, {both}: finding food", about, folder / "watch" / f"food-family-{family}.html") for i, family in enumerate(families[:ALONE_PAGES])]
        print("\n".join(str(page) for page in pages))
        return pages
    if skill in SKILLS:
        about = f"One round in still water, {ALONE.nx} cells wide, from the same start as the other pages. Learning is off while you watch."
        pages = [film_alone(load_genes(SPORE), skill, f"Spore 869 as it was born: {skill}", about, folder / "watch" / "869.html")]
        pages += [film_alone(take(genes, np.array([i])), skill, f"Bred for one skill, {skill}: family {family}", about, folder / "watch" / f"family-{family}.html") for i, family in enumerate(families[:ALONE_PAGES])]
        print("\n".join(str(page) for page in pages))
        return pages
    about = f"One round in still water, {SIDE * ROOM} cells wide. Learning is off while you watch."
    pages = [
        film(join(load_genes(SPORE), take(genes, np.array([0]))), "The best bred swimmer beside spore 869", f"{about} Spore 1 is 869 as it was born, spore 2 the best swimmer.", folder / "watch" / "beside-869.html"),
        film(genes, "The best swimmer of each family", f"{about} Best first: families {', '.join(map(str, families))}.", folder / "watch" / "families.html"),
    ]
    print("\n".join(str(page) for page in pages))
    return pages


if __name__ == "__main__":
    run_watch_breeding(sys.argv[1] if len(sys.argv) > 1 else None)
