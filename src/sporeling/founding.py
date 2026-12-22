"""Who founds the next world: a mix, so that every world starts with offspring of the best and is still diverse.

Four sources, each with its own share of the founders (`WorldConfig`):

- mutated offspring of spores alive at the end (`found_alive`), so families that live fast count too
- mutated offspring of the longest-lived, dead or alive (`found_longest`); these also take the first share if nothing is alive
- exact copies of the spores most different from everyone picked before them (`found_different`)
- new random spores, for the rest

A family is one line of descent, followed from world to world: everyone whose dividing ancestors go back to the same random spore. None may
supply more than `family_most` of the founders. Half of the places this leaves empty go to more of the most different spores, if there are
any of other families, and the rest to new random ones, which each begin a family.
"""

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.body import MAX_RADIUS, Body, sharpness
from sporeling.config import WorldConfig
from sporeling.genes import Genes, mutate, random_genes
from sporeling.life import Founders, Hall, region_of, remember
from sporeling.plan import grow_bodies
from sporeling.world import World


def traits(genes: Genes) -> np.ndarray:
    """What kind of spore each is, (n, traits), every trait roughly from 0 to 1: shape, limbs and what they are made of, armour, diet, senses."""
    body: Body = jax.jit(grow_bodies)(genes.body)
    long = jnp.maximum(body.size.sum(axis=1), 1e-6)
    tissues = [(part * body.size).sum(axis=1) / long for part in (body.muscle, body.hard, body.fat, body.soak, body.glue, sharpness(body), body.width)]
    single = [body.radius / MAX_RADIUS, body.length / 2.5, body.size.sum(axis=1) / 10, (body.size > 0).mean(axis=1), body.jaw / 2, body.armour]
    senses = [(body.eye_range > 0).mean(axis=1), body.nose.mean(axis=1), genes.tolerance]
    return np.concatenate([np.stack([np.asarray(t) for t in (*tissues, *single, *senses)], axis=1), np.asarray(genes.gut)], axis=1)


def _most_different(kinds: np.ndarray, family: np.ndarray, taken: list[int], used: dict[int, int], count: int, most: int) -> list[int]:
    """Places of spores as unlike each other and those already taken as possible: each time the one furthest from its nearest.

    There may be fewer than `count`: it stops when every family has had its share, or only doubles of those taken are left.
    """
    found: list[int] = []
    for _ in range(count):
        open_ = np.array([used.get(int(f), 0) < most for f in family])
        open_[found] = False
        if not open_.any():
            break
        known = taken + found
        gap = np.linalg.norm(kinds[:, None] - kinds[known][None], axis=-1).min(axis=1) if known else np.linalg.norm(kinds - kinds.mean(axis=0), axis=1)
        pick = int(np.argmax(np.where(open_, gap, -1.0)))
        if known and gap[pick] <= 0:
            break
        found.append(pick)
        used[int(family[pick])] = used.get(int(family[pick]), 0) + 1
    return found


def next_founders(world: World, config: WorldConfig, seed: int) -> tuple[Founders, dict[str, int]]:
    """As many founders as a world starts with, and how many came from each source."""
    spores = world.spores
    hall: Hall = remember(world.hall, spores, spores.alive, config, entries=world.hall.score.shape[1])
    region, place = np.nonzero(np.asarray(hall.score) >= 0)
    living = np.flatnonzero(np.asarray(spores.alive))
    # everyone who could be picked: first the living, then the longest-lived
    pool = jax.tree.map(lambda now, old: jnp.concatenate([now[living], old[region, place]]), spores.genes, hall.genes)
    family = np.concatenate([np.asarray(spores.family)[living], np.asarray(hall.family)[region, place]])
    home = np.concatenate([np.asarray(region_of(spores.motion.position, config))[living], region])

    total, most = config.start_spores, max(1, round(config.family_most * config.start_spores))
    shares = {name: round(getattr(config, f"found_{name}") * total) for name in ("alive", "longest", "different")}
    if not len(living):
        shares["longest"] += shares.pop("alive")
    chance, used, picks = np.random.default_rng(seed), dict[int, int](), dict[str, list[int]]()
    groups = {"alive": np.arange(len(living)), "longest": np.arange(len(living), len(family))}
    for name, group in groups.items():
        picks[name], wanted = [], shares.get(name, 0)
        # the living in random order, the longest-lived from the top; round again if there are fewer than wanted
        order = chance.permutation(group) if name == "alive" else group[np.argsort(-np.asarray(hall.score)[region, place], kind="stable")]
        while len(picks[name]) < wanted:
            before = len(picks[name])
            for spore in order:
                if len(picks[name]) < wanted and used.get(int(family[spore]), 0) < most:
                    picks[name].append(int(spore))
                    used[int(family[spore])] = used.get(int(family[spore]), 0) + 1
            if len(picks[name]) == before:
                break  # every family there has had its share
    parents = picks["alive"] + picks["longest"]
    missing = shares.get("alive", 0) + shares["longest"] - len(parents)
    wanted = shares["different"] + (missing + 1) // 2
    picks["different"] = _most_different(traits(pool), family, parents, used, wanted, most) if len(family) else []

    keys = jax.random.split(jax.random.key(seed), 3)
    strangers = total - len(parents) - len(picks["different"])
    parts, homes, lines = [], [], []
    if parents:
        parts.append(jax.vmap(mutate, in_axes=(0, 0, None))(jax.random.split(keys[0], len(parents)), jax.tree.map(lambda gene: gene[np.array(parents)], pool), config))
        homes.append(home[parents])
        lines.append(family[parents])
    if picks["different"]:
        parts.append(jax.tree.map(lambda gene: gene[np.array(picks["different"])], pool))
        homes.append(home[picks["different"]])
        lines.append(family[picks["different"]])
    if strangers:
        parts.append(random_genes(keys[1], strangers, config))
        homes.append(np.arange(strangers) % (config.regions_x * config.regions_y))
        lines.append(int(world.tally.next_family) + np.arange(strangers))
    genes = jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *parts)
    counts = {name: len(some) for name, some in picks.items()} | {"random": strangers, "families": len(used), "largest_family": max(used.values(), default=0)}
    return Founders(genes, *(jnp.asarray(np.concatenate(each), jnp.int32) for each in (homes, lines))), counts
