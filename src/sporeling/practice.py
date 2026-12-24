"""Five experiments that each teach one spore one base skill, on the GPU in about half an hour, or on the CPU with `python -m sporeling.practice`:

    wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/practice.sh ["swim fast" ...]

One spore, always with the same body and brain, is alone in a small world of still water. It practises in short rounds: each
starts afresh (rested, unhurt, facing a random way), but it keeps what it learnt in the rounds before. The laws of the world and its way of learning
are the usual ones. Only the reward differs: each drill pays for its own skill, where the open world pays only for energy.

Several pupils practise side by side, each in a world of its own: the same spore with other starts and other luck. Each has a twin that starts
every round the same way but never learns. After practice both are tested in new rounds with learning off, again from the same starts.
What is being taught, why, and what came of it: `docs/practice.md`.
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import sporeling.world as rules
from pydantic import BaseModel, ConfigDict

from sporeling.body import direction, half_axes
from sporeling.brain import Parts, newborn
from sporeling.config import WorldConfig
from sporeling.contact import apart
from sporeling.genes import Genes, digestion, random_genes
from sporeling.life import full_grown, present_body, reserve, settle
from sporeling.world import World, create

# ---- settings ----
RUNS = Path(__file__).resolve().parents[2] / "runs"
OUTPUT = RUNS / "practice"
CACHE = Path.home() / ".cache" / "sporeling-practice"  # compiled programs, so that only the first start is slow
SPORE = RUNS / "notable" / "20261222-225559-seed0-round-003-spore869.npz"  # the breaststroke spore, kept by `runs/notable/keep.py`
DRILLS: tuple[str, ...] = ("swim fast", "swim cheaply", "turn to a target", "find food", "eat a carcass")
SEED = 0
PUPILS = 6
ROUNDS = 100  # of practice
DECISIONS = 250  # in a round, about 45 strokes at full effort
TESTS = 10  # rounds before and after practice, with learning off
LEARN_RATE: float | None = None  # None keeps the one the spore inherited
WORLD = WorldConfig(
    nx=64, ny=64, n_spores=16, start_spores=1, rocks=0, current=0.0, start_flow=0.0, suns=1, sun_light=0.0, daylight=0.0,
    food_decay=0.0, food_drift_decay=0.0, carcass_decay=0.0,  # a target stays until it is reached
    build_rate=0.0, fake_smell=0.0, scent_release=0.0,  # nothing the spore gives off gets in the way
    birth_energy=1.0,  # it is kept below this, so it never splits
    forget=0.0,  # what it learnt does not fade from round to round
)  # fmt: skip

STROKE = 8  # decisions over which progress is measured, a little more than one stroke, so wobbling on the spot does not count
EVEN = False  # whether getting nearer to a target and turning to it are measured over a stroke too; every stroke swings the head to and fro
CENTRED = False  # whether the spore is told its pay less what it usually gets, so that ordinary pay teaches nothing
# TODO: neither of these two saved the skill of finding food; whether they help swimming was never tried. See `docs/practice.md`
USUAL = 0.002  # share of the way the usual pay moves to the latest per decision: it covers about two rounds
ENERGY = 0.7  # share of a full reserve it is kept at: practice never starves it, but stamina runs down as usual
PATCH = 3.0  # cells from the middle of a food patch to where it is 60% as thick
REMAINS = 0.12  # carcass in the thickest cell; the whole of it is about as much as a spore of radius 1 leaves


class Drill(NamedTuple):
    """What one experiment sets out and pays for. All numbers, so that one compiled program runs every drill."""

    # ---- pay ----
    travel: jax.Array  # for each cell travelled, measured over a stroke
    spending: jax.Array  # taken off for each unit of energy spent
    facing: jax.Array  # for each radian nearer to facing the target
    nearing: jax.Array  # for each cell the mouth gets nearer to it
    eating: jax.Array  # for each unit of energy eaten
    # ---- the target ----
    food: jax.Array  # 1 for a food patch, 0 for none
    carcass: jax.Array
    near: jax.Array  # least and most cells away that it appears
    far: jax.Array
    aside: jax.Array  # least angle from the heading, radians
    # ---- when it is done and the next one appears ----
    faced: jax.Array  # within this angle of the heading, radians
    reached: jax.Array  # or this near the mouth, cells
    eaten: jax.Array  # or this share of it gone
    lost: jax.Array  # or this far away, which does not count as done


class Usual(NamedTuple):
    """The pay a pupil has come to expect. It lasts from round to round."""

    pay: jax.Array
    decisions: jax.Array  # it is the average of


class Round(NamedTuple):
    """Everything that changes in a round."""

    world: World
    target: jax.Array  # (2,) whole cells
    path: jax.Array  # (STROKE + 1, 2) latest places, newest first, not wrapped round the box
    seen: jax.Array  # (STROKE + 1, 2) latest distances and angles to the target, newest first
    usual: Usual
    key: jax.Array


class Score(NamedTuple):
    """What happened in one decision, or summed over a round."""

    reward: jax.Array
    travelled: jax.Array  # cells, measured over a stroke
    spent: jax.Array  # energy, apart from what it ate
    done: jax.Array  # targets
    eaten: jax.Array  # energy


class Result(BaseModel):
    """What came of one drill. Every list starts with one entry per pupil."""

    model_config = ConfigDict(extra="forbid")

    drill: str
    measure: str
    pay: dict[str, float]  # the numbers of its `Drill`
    learn_rate: float
    before: list[float]  # average score of the twin that never learnt, over the tests
    after: list[float]  # and of the pupil, from the same starts
    better_in: list[int]  # test rounds in which the pupil beat its twin
    changed: list[float]  # average size of the change to a connection that exists
    practice: list[list[float]]  # score of every round of practice
    practice_twin: list[list[float]]
    tests: dict[str, list[list[float]]]  # every sum of every test round, see `Score`
    tests_twin: dict[str, list[list[float]]]


MEASURES: dict[str, str] = {
    "swim fast": "cells per 100 steps",
    "swim cheaply": "cells per unit of energy",
    "turn to a target": "targets faced per round",
    "find food": "patches reached per round",
    "eat a carcass": "energy eaten per round",
}


def drill_named(name: str, ratio: float = 0.0) -> Drill:
    """One of `DRILLS`. `ratio` is the cells per unit of energy that swimming cheaply has to beat to earn anything."""
    pay = {"travel": 0.0, "spending": 0.0, "facing": 0.0, "nearing": 0.0, "eating": 0.0}
    target = {"food": 0.0, "carcass": 0.0, "near": 5.0, "far": 5.0, "aside": 0.0}
    done = {"faced": -1.0, "reached": -1.0, "eaten": 2.0, "lost": 1e9}
    # TODO: the prices are guesses that make a good decision worth about 1; compare a few once the graphics card is free
    match name:
        case "swim fast":
            pay |= {"travel": 5.0}
        case "swim cheaply":
            pay |= {"travel": 5.0, "spending": 5.0 * ratio}
        case "turn to a target":  # it smells of flesh and can be seen
            pay |= {"facing": 3.0}
            target |= {"carcass": 1.0, "near": 6.0, "far": 6.0, "aside": 1.0}
            done |= {"faced": 0.3, "lost": 12.0}
        case "find food":
            pay |= {"nearing": 3.0, "eating": WORLD.reward_scale}
            target |= {"food": 1.0, "near": 9.0, "far": 13.0}
            done |= {"reached": 2.5}
        case "eat a carcass":
            pay |= {"nearing": 3.0, "eating": WORLD.reward_scale}
            target |= {"carcass": 1.0, "near": 6.0, "far": 9.0}
            done |= {"eaten": 0.5}
        case _:
            raise ValueError(f"no drill is called {name}; there are {', '.join(DRILLS)}")
    return Drill(**{key: jnp.asarray(value, jnp.float32) for key, value in (pay | target | done).items()})


def load_genes(path: Path) -> Genes:
    """The genes of one spore saved by `runs/notable/keep.py`, with a leading axis of 1."""
    shape = jax.eval_shape(lambda key: random_genes(key, 1, WORLD), jax.random.key(0))
    leaves: list[jax.Array] = []
    with np.load(path) as saved:
        for place, want in jax.tree_util.tree_leaves_with_path(shape):
            leaf = saved[f".genes{jax.tree_util.keystr(place)}"][None]
            if leaf.shape != want.shape:
                raise ValueError(f"{path.name} does not fit today's bodies and brains: {jax.tree_util.keystr(place)} is {leaf.shape}, not {want.shape}")
            leaves.append(jnp.asarray(leaf, want.dtype))
    return jax.tree.unflatten(jax.tree.structure(shape), leaves)


def blob(size: float, spread: float, config: WorldConfig = WORLD) -> tuple[jax.Array, jax.Array]:
    """A round patch at cell (0, 0), 1 in the middle, and the smell it has given off once that has settled in still water."""
    y, x = (jnp.minimum(jnp.arange(n), n - jnp.arange(n)) for n in (config.ny, config.nx))
    patch = jnp.exp(-(x[None] ** 2 + y[:, None] ** 2) / (2 * size**2))
    waves = [2 - 2 * jnp.cos(2 * jnp.pi * jnp.fft.fftfreq(n)) for n in (config.ny, config.nx)]
    lasting = config.smell_fade / (config.smell_fade + spread * (waves[0][:, None] + waves[1][None]))
    return patch, jnp.maximum(jnp.fft.ifft2(jnp.fft.fft2(patch) * lasting).real, 0)


@jax.jit
def quiet_world(genes: Genes) -> World:
    """Still, dark, empty water with one full-grown spore in it. The other places are empty."""
    world = create(jax.random.key(0), WORLD)
    n, empty = WORLD.n_spores, jnp.zeros_like(world.food)
    alone = jnp.arange(n) == 0
    copies = jax.tree.map(lambda gene: jnp.repeat(gene, n, axis=0), genes)
    spores = settle(jax.random.key(0), copies, jnp.full((n, 2), WORLD.nx / 2), jnp.zeros(n), jnp.zeros((), jnp.int32))
    spores = spores._replace(alive=alone, awake=alone)
    fields = ("food", "dark_food", "waste", "nutrients", "built", "carcass", "fat", "smell", "dark_smell", "rot", "scent")
    return refreshed(world._replace(spores=spores, light=empty, **dict.fromkeys(fields, empty)))


def refreshed(world: World, config: WorldConfig = WORLD) -> World:
    """The same world with its spore full-grown, unhurt, young and with energy to spare. Its stamina is left as it is."""
    spores = world.spores
    spores = spores._replace(
        flesh=full_grown(spores, config) * spores.alive, wound=jnp.zeros_like(spores.wound), age=jnp.zeros_like(spores.age), limb_wound=jnp.zeros_like(spores.limb_wound)
    )
    return world._replace(spores=spores._replace(energy=ENERGY * reserve(present_body(spores, config), config) * spores.alive))


def _mouth(world: World, config: WorldConfig) -> jax.Array:
    spores = world.spores
    return (spores.motion.position + half_axes(present_body(spores, config))[0][:, None] * direction(spores.motion.heading))[0]


def seen_from(world: World, target: jax.Array, config: WorldConfig = WORLD) -> tuple[jax.Array, jax.Array]:
    """Cells from the mouth to the target, and the angle between the heading and the way from the trunk to it, 0 to pi."""
    motion = world.spores.motion
    way = apart(target, motion.position[0], config)
    off = jnp.arctan2(way[1], way[0]) - motion.heading[0]
    return jnp.linalg.norm(apart(target, _mouth(world, config), config)), jnp.abs((off + jnp.pi) % (2 * jnp.pi) - jnp.pi)


def _new_target(key: jax.Array, world: World, drill: Drill) -> tuple[World, jax.Array]:
    """Put a target round the spore, with its smell, instead of any there was."""
    keys, motion = jax.random.split(key, 3), world.spores.motion
    turn = jax.random.uniform(keys[0], minval=drill.aside, maxval=jnp.pi) * jnp.where(jax.random.bernoulli(keys[1]), 1, -1)
    far = jax.random.uniform(keys[2], minval=drill.near, maxval=drill.far)
    target = jnp.round(motion.position[0] + far * direction(motion.heading[0] + turn))
    shift = target.astype(jnp.int32)[::-1]  # rows, then columns
    here = lambda field: jnp.roll(field, shift, (0, 1))  # noqa: E731
    (food, smell), (carcass, rot) = blob(PATCH, WORLD.smell_spread), blob(1.0, WORLD.smell_spread)
    amount = drill.carcass * REMAINS
    world = world._replace(
        food=here(food) * drill.food, smell=here(smell) * drill.food, carcass=here(carcass) * amount, rot=here(rot) * amount * WORLD.carcass_smell
    )
    return world, target


def begin(key: jax.Array, quiet: World, weights: Parts[jax.Array], drill: Drill, usual: Usual) -> Round:
    """A new round for a spore that has learnt these connection strengths, (n, ...)."""
    keys = jax.random.split(key, 5)
    spores = quiet.spores
    motion = spores.motion._replace(
        heading=jax.random.uniform(keys[0], spores.motion.heading.shape, maxval=2 * jnp.pi),
        beat=jax.random.uniform(keys[1], spores.motion.beat.shape, maxval=2 * jnp.pi),
    )
    world = quiet._replace(spores=spores._replace(motion=motion, mind=jax.vmap(newborn)(weights)), key=keys[2])
    world, target = _new_target(keys[3], world, drill)
    seen = jnp.tile(jnp.stack(seen_from(world, target)), (STROKE + 1, 1))
    return Round(world, target, jnp.zeros((STROKE + 1, 2)), seen, usual, keys[4])


def decision(world: World, config: WorldConfig = WORLD) -> World:
    """`world.advance` without births, which cannot happen here and would take a quarter of the time side by side."""
    bear = rules.reproduce
    rules.reproduce = lambda key, spores, tally, *_: (spores, tally)
    try:
        return rules.advance(world, config)
    finally:
        rules.reproduce = bear


def practise(now: Round, drill: Drill) -> tuple[Round, Score]:
    """One decision under the usual laws, and then the pay of the drill in place of the usual reward."""
    before, key = now.world, jax.random.fold_in(now.key, 0)
    world = decision(before)
    moved = apart(world.spores.motion.position[0], before.spores.motion.position[0], WORLD)
    path = jnp.concatenate([(now.path[0] + moved)[None], now.path[:-1]])
    travelled = jnp.linalg.norm(path[0] - path[-1]) / STROKE
    traded = world.tally.traded - before.tally.traded
    gained = world.spores.reward[0] / WORLD.reward_scale
    eaten = digestion(world.spores.genes.gut, WORLD)[0, 0] * WORLD.energy_per_food * traded[0] + WORLD.energy_per_carcass * traded[1]
    spent = eaten - gained

    far, off = seen_from(world, now.target)
    seen = jnp.concatenate([jnp.stack([far, off])[None], now.seen[:-1]])
    nearer, turned = (seen[-1] - seen[0]) / STROKE if EVEN else seen[1] - seen[0]
    pay = drill.travel * travelled - drill.spending * spent + drill.facing * turned + drill.nearing * nearer + drill.eating * eaten
    share = jnp.maximum(USUAL, 1 / (now.usual.decisions + 1))
    usual = Usual(now.usual.pay + share * (pay - now.usual.pay), now.usual.decisions + 1)

    whole = 2 * jnp.pi * REMAINS
    gone = drill.carcass * (1 - world.carcass.sum() / whole)
    done = (off < drill.faced) | (far < drill.reached) | (gone > drill.eaten)
    next_key, target_key = jax.random.split(key)
    world, target = jax.lax.cond(
        done | (far > drill.lost), lambda world: _new_target(target_key, world, drill), lambda world: (world, now.target), world
    )
    seen += jnp.stack(seen_from(world, target)) - seen[0]  # a new target is no progress, and no setback
    world = refreshed(world)
    world = world._replace(spores=world.spores._replace(reward=world.spores.reward.at[0].set(pay - CENTRED * usual.pay)))
    return Round(world, target, path, seen, usual, next_key), Score(pay, travelled, spent, done.astype(jnp.float32), eaten)


@partial(jax.jit, static_argnames="rounds")
def run_rounds(keys: jax.Array, quiet: World, weights: Parts[jax.Array], learn_rates: jax.Array, drill: Drill, rounds: int) -> tuple[Parts[jax.Array], Score]:
    """Rounds one after another, each carrying on with the connections the last one left, for many pupils side by side in worlds of their own.

    `keys` and `learn_rates` have one entry per pupil, and `weights` (pupils, ...). Returns what each learnt and the sums of every
    round, (rounds, pupils).
    """

    def one(key: jax.Array, weights: Parts[jax.Array], usual: Usual, learn_rate: jax.Array) -> tuple[Parts[jax.Array], Usual, Score]:
        genes = quiet.spores.genes._replace(learn_rate=jnp.full(WORLD.n_spores, learn_rate))
        everyone = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (WORLD.n_spores, *leaf.shape)), weights)
        now = begin(key, quiet._replace(spores=quiet.spores._replace(genes=genes)), everyone, drill, usual)
        end, scores = jax.lax.scan(lambda now, _: practise(now, drill), now, None, length=DECISIONS)
        learnt = jax.tree.map(lambda leaf: leaf[0], end.world.spores.mind.weights)
        return learnt, end.usual, jax.tree.map(lambda each: each.sum(axis=0), scores)

    def together(kept: tuple[Parts[jax.Array], Usual], keys: jax.Array) -> tuple[tuple[Parts[jax.Array], Usual], Score]:
        learnt, usual, sums = jax.vmap(one)(keys, *kept, learn_rates)
        return (learnt, usual), sums

    starts = jax.vmap(lambda key: jax.random.split(key, rounds), out_axes=1)(keys)
    nothing = jnp.zeros(len(keys))
    (weights, _), sums = jax.lax.scan(together, (weights, Usual(nothing, nothing)), starts)
    return weights, sums


def score_of(name: str, sums: Score) -> np.ndarray:
    """The measure of a drill, see `MEASURES`, for every round."""
    match name:
        case "swim fast":
            return np.asarray(sums.travelled) * 100 / (DECISIONS * WORLD.steps_per_decision)
        case "swim cheaply":
            return np.asarray(sums.travelled) / np.maximum(np.asarray(sums.spent), 1e-9)
        case "eat a carcass":
            return np.asarray(sums.eaten)
        case _:
            return np.asarray(sums.done)


def learn_drill(name: str, seed: int, pupils: int, quiet: World, learn_rate: float, rounds: int, tests: int) -> tuple[Result, Parts[jax.Array]]:
    """Let the pupils practise beside their twins, then test both. Also what the pupils learnt."""
    # practice and tests, and every drill, get their own random numbers, which a pupil shares with its twin
    practice_key, test_key = jax.random.split(jax.random.fold_in(jax.random.key(seed), DRILLS.index(name)))
    twice = lambda key: jnp.tile(jax.random.split(key, pupils), 2)  # noqa: E731
    born = jax.tree.map(lambda leaf: jnp.repeat(leaf[:1], 2 * pupils, axis=0), quiet.spores.genes.weights)
    still, drill = jnp.zeros(2 * pupils), drill_named(name)
    if name == "swim cheaply":  # it earns by beating what it manages as born
        _, first = run_rounds(twice(jax.random.fold_in(test_key, 1)), quiet, born, still, drill, tests)
        drill = drill_named(name, float(first.travelled.sum() / first.spent.sum()))
    rates = still.at[:pupils].set(learn_rate)
    learnt, during = run_rounds(twice(practice_key), quiet, born, rates, drill, rounds)
    _, tested = run_rounds(twice(test_key), quiet, learnt, still, drill, tests)
    if not all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves((learnt, during, tested))):
        raise FloatingPointError(f"a number is not finite in {name}")

    score, practice = score_of(name, tested).T, score_of(name, during).T  # (2 * pupils, rounds)
    links = [np.asarray(on[0]) for on in quiet.spores.genes.wiring.connected]
    change = np.concatenate([np.abs(np.asarray(new - old))[:pupils, on] for new, old, on in zip(learnt, born, links, strict=True)], axis=1)
    sums = {field: np.asarray(values).T for field, values in tested._asdict().items()}
    result = Result(
        drill=name, measure=MEASURES[name], pay={key: float(value) for key, value in drill._asdict().items()}, learn_rate=learn_rate,
        before=score[pupils:].mean(axis=1).tolist(), after=score[:pupils].mean(axis=1).tolist(), better_in=(score[:pupils] > score[pupils:]).sum(axis=1).tolist(),
        changed=change.mean(axis=1).tolist(), practice=practice[:pupils].tolist(), practice_twin=practice[pupils:].tolist(),
        tests={key: each[:pupils].tolist() for key, each in sums.items()}, tests_twin={key: each[pupils:].tolist() for key, each in sums.items()},
    )  # fmt: skip
    return result, jax.tree.map(lambda leaf: leaf[:pupils], learnt)


def _code() -> str:
    """The commit the code is at, and whether files differ from it."""
    git = lambda *words: subprocess.run(["git", *words], cwd=Path(__file__).parent, capture_output=True, text=True, check=False).stdout.strip()  # noqa: E731
    return git("rev-parse", "--short", "HEAD") + (", with uncommitted changes" if git("status", "--porcelain", ".") else "")


def run_practice(
    drills: tuple[str, ...] = DRILLS, seed: int = SEED, pupils: int = PUPILS, rounds: int = ROUNDS, tests: int = TESTS, learn_rate: float | None = LEARN_RATE
) -> list[Result]:
    """Every drill in turn, saving results and learnt connections as they finish."""
    jax.config.update("jax_compilation_cache_dir", str(CACHE))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    for name in drills:
        drill_named(name)  # a wrong name should fail now, not after the others have run
    folder = OUTPUT / f"{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True)
    genes = load_genes(SPORE)
    quiet = quiet_world(genes)
    rate = float(genes.learn_rate[0]) if learn_rate is None else learn_rate
    results: list[Result] = []
    for name in drills:
        begun = time.perf_counter()
        result, learnt = learn_drill(name, seed, pupils, quiet, rate, rounds, tests)
        results.append(result)
        np.savez_compressed(folder / f"{name.replace(' ', '-')}.npz", *(np.asarray(leaf) for leaf in learnt))  # in the order of `Parts`
        record = {
            "spore": SPORE.name, "seed": seed, "pupils": pupils, "rounds": rounds, "decisions": DECISIONS, "test_rounds": tests, "explore": float(genes.explore[0]), "even": EVEN, "centred": CENTRED,
            "device": jax.devices()[0].device_kind, "jax": jax.__version__, "code": _code(), "world": WORLD.model_dump(), "results": [each.model_dump() for each in results],
        }  # fmt: skip
        (folder / "results.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        shown = "  ".join(f"{old:.3g}>{new:.3g} ({wins})" for old, new, wins in zip(result.before, result.after, result.better_in, strict=True))
        print(f"{name}, {result.measure}: {np.mean(result.before):.3g} unpractised, {np.mean(result.after):.3g} practised ({time.perf_counter() - begun:.0f} s)")
        print(f"  each pupil, and in how many of {tests} tests it beat its twin: {shown}", flush=True)
    print(f"Kept in {folder}")
    return results


if __name__ == "__main__":
    run_practice(tuple(sys.argv[1:]) or DRILLS)
