"""Breed spores for one skill, swimming cheaply or fast, while each also practises it, or a skill with a target, see `targets.py`, or when to hurry, see `pacing.py`, or several skills at once (`skill=blend`), all without practice:

    wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh [name=value ...]

Many different spores share still, dark water, each with room of its own. In every generation each spore is tested, practises, and is tested
again with learning off. Those that then swim furthest, for the energy they spend or in the time they have, are the parents of the next generation: they live on, and
the other places go to their young, whose bodies and brains are mutated copies. Young are born with what their parent learnt.

The laws of water, bodies and muscles are the usual ones. Differences from the open world: spores pass through each other, nothing dies or splits,
energy is topped up, and learning is rewarded for distance, less the price of energy if they are to swim cheaply. Skills with a target are bred the same way,
but every spore has water of its own. What came of it: `docs/breeding.md`.
"""

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

import sporeling.pacing as pacing
import sporeling.targets as targets
import sporeling.world as rules
from sporeling.body import N_NERVES, Body, half_axes
from sporeling.brain import Parts, connections, newborn
from sporeling.config import WorldConfig
from sporeling.contact import apart
from sporeling.genes import Genes, mutate, random_genes
from sporeling.life import full_grown, present_body, reserve, settle
from sporeling.plan import grow_bodies
from sporeling.practice import CACHE, RUNS, SPORE, load_genes
from sporeling.world import World, create

# ---- settings ----
OUTPUT = RUNS / "breeding"
ROOM = 48  # cells each spore has to itself, each way, at the start of a round
DECISIONS = 250  # in a round, about 45 strokes at full effort
STROKE = 8  # decisions over which travel is paid for, a little more than a stroke
LEG = 50  # decisions between the places that the score is measured from, so that swimming in small circles earns little
USUAL = 0.002  # share of the way the usual pay moves to the latest per decision
ENERGY = 0.7  # share of a full reserve that spores are kept at
PAY = 5.0  # for each cell travelled
ALONE: tuple[str, ...] = (*targets.SKILLS, "pace", "blend")  # skills for which every spore has water of its own, and all meet the same luck

# Score in fresh rounds of the best spore bred for one skill alone, see `docs/breeding.md`. With a target it is what sensing it adds (food: `runs/breeding/champion_food.py`).
# TODO: carcass is the score with the target there. Its score with the target hidden was not kept; measure it before blending with carcass.
CHAMPIONS: dict[str, float] = {"cheap": 437.0, "fast": 10.6, "turn": 0.76, "food": 3.2, "carcass": 1.5}
WEAKEST = 0.75  # how much the weakest skill counts in a blend; the average of all counts for the rest, so that one without a skill can still be told from a worse one


class Plan(BaseModel):
    """What can be changed for one run, as `name=value` after the command."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skill: Literal["cheap", "fast", "turn", "food", "carcass", "pace", "blend"] = "cheap"  # most cells per unit of energy, or per step, one of `targets.SKILLS`, see `pacing.py`, or `blend`
    blend: str = "fast,food"  # the skills that skill=blend wants all at once, some of `CHAMPIONS`
    seed: int = 0
    side: int = Field(default=8, ge=4)  # spores along each side of the pool: 8 is 64 spores
    generations: int = 40
    practice: int = 10  # rounds of practice in each generation; 0 breeds without learning
    first_tests: int = 2  # rounds before practice, which set the price of energy
    tests: int = 4  # rounds after it, which decide who breeds
    parents: int = 16  # that live on
    family_most: int = 4  # parents from one family, so that different ways to swim last
    strangers: int = 512  # random spores looked at to find the first generation
    known: int = 4  # copies of spore 869 in it, all but the first mutated
    least: float = 30.0  # cells made good in a round, about what 869 does, below which the score for swimming cheaply shrinks: drifting cheaply is not swimming
    mutation: float = 1.0
    evolve: Literal["both", "body", "brain"] = "both"  # what mutates in the young; the rest is an exact copy of the parent's, though spores with a better one still win
    first_look: int = Field(default=1, ge=1)  # rounds the random spores are judged on
    bred: str = ""  # folders in `runs/breeding`, with commas between, whose last parents are judged with the random spores

    @model_validator(mode="after")
    def _practice_is_for_swimming(self) -> Self:
        if self.skill in ALONE and self.practice:
            raise ValueError(f"nothing teaches {self.skill} within a life; add practice=0")
        return self


def pool(side: int, room: int = ROOM) -> WorldConfig:
    """Still, dark, empty water for `side` x `side` spores that cannot touch or smell each other."""
    return WorldConfig(
        nx=side * room, ny=side * room, n_spores=max(side * side, 16), start_spores=1, rocks=0, current=0.0, start_flow=0.0, suns=1, sun_light=0.0, daylight=0.0,
        build_rate=0.0, fake_smell=0.0, scent_release=0.0, rest_smell=0.0, birth_energy=1.0, forget=0.0,
        stiffness=0.0, limb_push=0.0, stick_strength=0.0, bite_strength=0.0, stab_strength=0.0, sever=0.0,
    )  # fmt: skip


class Sums(NamedTuple):
    """What each spore did in a round."""

    travelled: jax.Array  # cells, measured over a stroke
    made_good: jax.Array  # cells, measured over a leg
    spent: jax.Array  # energy


class Lap(NamedTuple):
    """Everything that changes in a round."""

    world: World
    path: jax.Array  # (LEG + 1, n, 2) latest places, newest first, not wrapped round the box
    usual: jax.Array  # (n,) pay each has come to expect
    seen: jax.Array  # decisions that is the average of


@contextmanager
def _nothing_dissolved() -> Iterator[None]:
    """Leave out births and the drift of food and smells while a step is compiled: there are none here, and they take much of the time."""
    bear, move = rules.reproduce, rules.carry
    rules.reproduce, rules.carry = lambda key, spores, tally, *_: (spores, tally), lambda field, *_: field
    try:
        yield
    finally:
        rules.reproduce, rules.carry = bear, move


def refreshed(world: World, config: WorldConfig) -> World:
    """The same world with its spores full-grown, unhurt, young and with energy to spare. Their stamina is left as it is."""
    spores = world.spores
    spores = spores._replace(flesh=full_grown(spores, config) * spores.alive, wound=jnp.zeros_like(spores.wound), age=jnp.zeros_like(spores.age))
    return world._replace(spores=spores._replace(energy=ENERGY * reserve(present_body(spores, config), config) * spores.alive))


def _begin(key: jax.Array, quiet: World, genes: Genes, body: Body, weights: Parts[jax.Array], alive: jax.Array, config: WorldConfig) -> World:
    """Rested spores in still water, each near the middle of a room drawn by lot and facing any way."""
    keys, n, side = jax.random.split(key, 4), config.n_spores, config.nx // ROOM
    rooms = jnp.resize(jax.random.permutation(keys[0], side * side), n)  # in a small pool most places are empty and may share
    middle = (jnp.stack([rooms % side, rooms // side], axis=-1) + 0.5) * ROOM
    place = (middle + jax.random.uniform(keys[1], (n, 2), minval=-0.2, maxval=0.2) * ROOM) % config.nx
    spores = settle(keys[2], genes, place, jnp.zeros(n), jnp.zeros((), jnp.int32), body)
    spores = spores._replace(mind=jax.vmap(newborn)(weights), alive=alive, awake=alive)
    empty = jnp.zeros_like(quiet.food)
    fields = ("food", "dark_food", "waste", "nutrients", "built", "carcass", "fat", "smell", "dark_smell", "rot", "scent", "light")
    return refreshed(quiet._replace(spores=spores, key=keys[3], **dict.fromkeys(fields, empty)), config)


def swim_on(lap: Lap, price: jax.Array, config: WorldConfig) -> tuple[Lap, tuple[jax.Array, jax.Array]]:
    """One decision under the usual laws, and then pay for distance less `price` per unit of energy. Also distance and energy."""
    with _nothing_dissolved():
        world = rules.advance(lap.world, config)
    moved = apart(world.spores.motion.position, lap.world.spores.motion.position, config)
    path = jnp.concatenate([(lap.path[0] + moved)[None], lap.path[:-1]])
    travelled = jnp.linalg.norm(path[0] - path[STROKE], axis=-1) / STROKE
    spent = -world.spores.reward / config.reward_scale  # there is nothing to eat, so all it gains is a loss
    pay = PAY * travelled - price * spent
    share = jnp.maximum(USUAL, 1 / (lap.seen + 1))
    usual = lap.usual + share * (pay - lap.usual)
    world = refreshed(world, config)
    world = world._replace(spores=world.spores._replace(reward=(pay - usual) * world.spores.alive))
    return Lap(world, path, usual, lap.seen + 1), (travelled, spent)


@partial(jax.jit, static_argnames=("rounds", "config"))
def run_rounds(
    key: jax.Array, quiet: World, genes: Genes, body: Body, learn_rate: jax.Array, price: jax.Array, alive: jax.Array, rounds: int, config: WorldConfig
) -> tuple[Parts[jax.Array], Sums]:
    """Rounds one after another from `genes.weights`, each carrying on with what was learnt in the last. The sums are (rounds, n)."""
    genes, n = genes._replace(learn_rate=learn_rate), config.n_spores

    def one(kept: tuple[Parts[jax.Array], jax.Array, jax.Array], key: jax.Array) -> tuple[tuple[Parts[jax.Array], jax.Array, jax.Array], Sums]:
        weights, usual, seen = kept
        lap = Lap(_begin(key, quiet, genes, body, weights, alive, config), jnp.zeros((LEG + 1, n, 2)), usual, seen)

        def leg(lap: Lap, _: None) -> tuple[Lap, Sums]:
            lap, (travelled, spent) = jax.lax.scan(lambda lap, _: swim_on(lap, price, config), lap, None, length=LEG)
            return lap, Sums(travelled.sum(axis=0), jnp.linalg.norm(lap.path[0] - lap.path[LEG], axis=-1), spent.sum(axis=0))

        lap, legs = jax.lax.scan(leg, lap, None, length=DECISIONS // LEG)
        return (lap.world.spores.mind.weights, lap.usual, lap.seen), jax.tree.map(lambda each: each.sum(axis=0), legs)

    (weights, _, _), sums = jax.lax.scan(one, (genes.weights, jnp.zeros(n), jnp.zeros(())), jax.random.split(key, rounds))
    return weights, sums


def efficiency(sums: Sums) -> np.ndarray:
    """Cells made good per unit of energy, over all rounds together, for each spore."""
    return np.asarray(sums.made_good).sum(axis=0) / np.maximum(np.asarray(sums.spent).sum(axis=0), 1e-9)


UNSEEN = "_hidden"  # after the name of a skill with a target: the same rounds with its smell and sight taken away
type Blended = dict[str, Sums | targets.Sums]  # what each spore did, for each skill of a blend, and for those with a target also with it hidden


def measure(sums: Sums | targets.Sums | pacing.Sums | Blended, plan: Plan) -> np.ndarray:
    """How well each spore does the skill: cells made good per unit of energy, or per 100 steps, or see `targets.measure`."""
    if isinstance(sums, dict):
        return score_of(sums, plan)
    if isinstance(sums, pacing.Sums):
        return pacing.measure(sums)
    if isinstance(sums, targets.Sums):
        return targets.measure(sums, plan.skill)
    if plan.skill == "cheap":
        return efficiency(sums)
    return np.asarray(sums.made_good).mean(axis=0) * 100 / (DECISIONS * WorldConfig().steps_per_decision)


def blended(shares: np.ndarray) -> np.ndarray:
    """One score from (skills, n) shares of what the champion of each skill does. 1 is as good as every champion at its own skill."""
    return WEAKEST * shares.min(axis=0) + (1 - WEAKEST) * shares.mean(axis=0)


def shares_of(sums: Blended, plan: Plan) -> dict[str, np.ndarray]:
    """How well each spore does each skill, compared with its champion. With a target only what it gains by sensing it counts: a fast swimmer bumps into food now and then, and the luckiest of 64 would win by that."""
    shares = {}
    for skill in (name for name in sums if not name.endswith(UNSEEN)):
        its = plan.model_copy(update={"skill": skill})
        luck = score_of(sums[skill + UNSEEN], its) if skill + UNSEEN in sums else 0.0
        shares[skill] = (score_of(sums[skill], its) - luck) / CHAMPIONS[skill]
    return shares


def score_of(sums: Sums | targets.Sums | pacing.Sums | Blended, plan: Plan) -> np.ndarray:
    """What decides who breeds: the measure, less for cheap swimmers that make good fewer than `least` cells in a round, or see `targets.score_of` and `blended`."""
    if isinstance(sums, dict):
        return blended(np.stack(list(shares_of(sums, plan).values())))
    if isinstance(sums, pacing.Sums):
        return pacing.score_of(sums)
    if isinstance(sums, targets.Sums):
        return targets.score_of(sums, plan.skill)
    if plan.skill == "fast":
        return measure(sums, plan)
    return measure(sums, plan) * np.minimum(np.asarray(sums.made_good).mean(axis=0) / plan.least, 1.0)


def choose(score: np.ndarray, family: np.ndarray, count: int, most: int) -> np.ndarray:
    """Places of the best, best first, with at most `most` from one family. Fewer than `count` if there are too few families."""
    used: dict[int, int] = {}
    picked: list[int] = []
    for i in np.argsort(-score, kind="stable"):
        if len(picked) < count and used.get(int(family[i]), 0) < most:
            picked.append(int(i))
            used[int(family[i])] = used.get(int(family[i]), 0) + 1
    return np.array(picked)


def take(genes: Genes, places: np.ndarray) -> Genes:
    return jax.tree.map(lambda leaf: leaf[places], genes)


def join(*some: Genes) -> Genes:
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *some)


def with_brain_of(body: Genes, brain: Genes) -> Genes:
    """Spores with the body, gut and colour of one and the brain of another: its wiring, strengths, learning speed and random variation.

    Any brain fits any body: the same small network looks at every piece, eye and nose in turn, see `brain.think`.
    """
    return body._replace(wiring=brain.wiring, weights=brain.weights, learn_rate=brain.learn_rate, explore=brain.explore)


@partial(jax.jit, static_argnames=("config", "evolve"))
def young_of(key: jax.Array, parents: Genes, config: WorldConfig, evolve: str = "both") -> Genes:
    """One mutated copy of each, or one in which only the body or only the brain is mutated."""
    young = jax.vmap(mutate, in_axes=(0, 0, None))(jax.random.split(key, parents.hue.shape[0]), parents, config)
    return {"both": young, "body": with_brain_of(young, parents), "brain": with_brain_of(parents, young)}[evolve]


def shapes(genes: Genes, body: Body) -> dict[str, list[float]]:
    """What each body and brain is like, for the record."""
    long = jnp.maximum(body.size.sum(axis=1), 1e-6)
    used = (jax.nn.one_hot(body.nerve, N_NERVES) * (body.size > 0)[..., None]).any(axis=1).sum(axis=1)
    kinds = {
        "radius": body.radius, "slender": body.length, "half_length": half_axes(body)[0], "pieces": (body.size > 0).sum(axis=1), "limb_length": body.size.sum(axis=1), "nerves": used,
        **{name: (getattr(body, name) * body.size).sum(axis=1) / long for name in ("muscle", "hard", "fat", "soak", "width")}, "hairs": (jnp.abs(body.flap) * body.size).sum(axis=1) / long,
        "eyes": (body.eye_range > 0).sum(axis=1), "armour": body.armour, "neurons": genes.wiring.exists.sum(axis=1), "connections": connections(genes.wiring), "learn_rate": genes.learn_rate, "explore": genes.explore,
    }  # fmt: skip
    return {name: np.round(np.asarray(value, dtype=float), 6).tolist() for name, value in kinds.items()}


def save_genes(genes: Genes, path: Path) -> None:
    """Under the names `runs/notable` uses, but for many spores, so each array has a leading axis. `load_many` reads them."""
    np.savez_compressed(path, **{f".genes{jax.tree_util.keystr(place)}": np.asarray(leaf) for place, leaf in jax.tree_util.tree_leaves_with_path(genes)})


def load_many(path: Path) -> Genes:
    """All spores of a file written by `save_genes`."""
    shape = jax.eval_shape(lambda key: random_genes(key, 1, pool(4)), jax.random.key(0))
    with np.load(path) as saved:
        return jax.tree_util.tree_map_with_path(lambda place, want: jnp.asarray(saved[f".genes{jax.tree_util.keystr(place)}"], want.dtype), shape)


class Pond:
    """The pool with its settings, ready to test and train as many spores as it has room for."""

    def __init__(self, side: int) -> None:
        self.config = pool(side)
        self.quiet = create(jax.random.key(0), self.config)

    def rounds(self, key: jax.Array, genes: Genes, body: Body, count: int, learn: bool = False, price: np.ndarray | float = 0.0) -> tuple[Genes, Sums]:
        """The spores with what they learnt as their inborn strengths, and what they did."""
        n = self.config.n_spores
        rate = genes.learn_rate if learn else jnp.zeros(n)
        price = jnp.broadcast_to(jnp.asarray(price, jnp.float32), (n,))
        weights, sums = run_rounds(key, self.quiet, genes, body, rate, price, jnp.ones(n, bool), count, self.config)
        if not all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves((weights, sums))):
            raise FloatingPointError("a number is not finite")
        return genes._replace(weights=weights), sums


class Rooms(targets.Rooms):
    """Waters of their own for spores that need a target, used as a `Pond` is."""

    def rounds(self, key: jax.Array, genes: Genes, body: Body, count: int, learn: bool = False, price: np.ndarray | float = 0.0) -> tuple[Genes, targets.Sums]:
        return genes, super().rounds(key, genes, body, count)


class Blend:
    """The places for several skills, used one after another as a `Pond` is. Each spore starts afresh for every skill."""

    def __init__(self, plan: Plan) -> None:
        skills = plan.blend.split(",")
        if len(skills) < 2 or not set(skills) <= set(CHAMPIONS):
            raise ValueError(f"a blend needs two or more of {', '.join(CHAMPIONS)}")
        pond = Pond(plan.side)
        self.config = pond.config
        self.places: dict[str, Pond | Rooms] = {}
        for skill in skills:
            self.places |= {skill: Rooms(skill), skill + UNSEEN: Rooms(skill, hidden=True)} if skill in targets.SKILLS else {skill: pond}

    def rounds(self, key: jax.Array, genes: Genes, body: Body, count: int, learn: bool = False, price: np.ndarray | float = 0.0) -> tuple[Genes, Blended]:
        # speed hardly differs between rounds, so half as many do; the hidden rounds have the same starts and luck as the others
        return genes, {skill: place.rounds(key, genes, body, count if isinstance(place, Rooms) else (count + 1) // 2)[1] for skill, place in self.places.items()}


def summary(sums: Sums | targets.Sums | pacing.Sums | Blended, plan: Plan) -> dict[str, np.ndarray]:
    """What to keep of a test, for each spore."""
    if isinstance(sums, dict):
        return {f"{skill}_share": share for skill, share in shares_of(sums, plan).items()} | {f"{skill}_{name}": value for skill, done in sums.items() for name, value in summary(done, plan).items() if not skill.endswith(UNSEEN) or name in ("reached", "way")}
    if isinstance(sums, pacing.Sums):
        return pacing.summary(sums)
    return {name: np.asarray(each).mean(axis=0) for name, each in sums._asdict().items()}


def first_generation(key: jax.Array, pond: Pond | Rooms | pacing.Rooms | Blend, plan: Plan) -> tuple[Genes, np.ndarray, list[str]]:
    """The best of many random spores, and of any bred before, each its own family, and copies of spore 869, family 0. Also where each came from."""
    keys, n = jax.random.split(key, 4), plan.side**2
    known = load_genes(SPORE)
    ours = join(known, young_of(keys[0], take(known, np.zeros(plan.known - 1, int)), pond.config))
    alike = plan.skill in ALONE  # then all meet the same targets, to be judged fairly
    pools, scores = [], []
    before = [load_many(OUTPUT / name / "parents.npz") for name in plan.bred.split(",") if name]
    origin = [f"{name} {i}" for name, some in zip(plan.bred.split(","), before, strict=False) for i in range(some.hue.shape[0])]
    strangers = -(-(plan.strangers + len(origin)) // n) * n - len(origin)  # so that every pool is full
    origin += ["random"] * strangers
    everyone = join(*before, *(random_genes(jax.random.fold_in(keys[1], i), min(n, strangers - i * n), pond.config) for i in range(-(-strangers // n))))
    for i in range(len(origin) // n):
        some = take(everyone, np.arange(i * n, (i + 1) * n))
        _, sums = pond.rounds(jax.random.fold_in(keys[2], 0 if alike else i), some, grow_bodies(some.body), plan.first_look)
        pools.append(some)
        scores.append(score_of(sums, plan))
    score = np.concatenate(scores)
    best = np.argsort(-score, kind="stable")[: n - plan.known]
    print(f"{strangers} random spores and {score.size - strangers} bred before: score {np.median(score):.2f} in the middle, {score[best[-1]]:.2f} to {score.max():.2f} for the {best.size} kept", flush=True)
    return join(ours, take(join(*pools), best)), np.concatenate([np.zeros(plan.known, int), 1 + np.arange(best.size)]), ["869", *(origin[i] for i in best)]


def run_breeding(plan: Plan) -> Path:
    """Every generation in turn, saving as it goes: `generations.json`, the best spore of each, the first generation, and the last parents."""
    jax.config.update("jax_compilation_cache_dir", str(CACHE))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    folder = OUTPUT / f"{datetime.now():%Y%m%d-%H%M%S}-{plan.skill}-seed{plan.seed}{'' if plan.practice else '-no-practice'}{'' if plan.evolve == 'both' else f'-only-{plan.evolve}'}"
    folder.mkdir(parents=True)
    pond, key = pacing.Rooms() if plan.skill == "pace" else Blend(plan) if plan.skill == "blend" else Rooms(plan.skill) if plan.skill in targets.SKILLS else Pond(plan.side), jax.random.key(plan.seed)
    bodies = jax.jit(grow_bodies)
    config = pond.config.model_copy(update={"mutation": plan.mutation})
    n = plan.side**2
    genes, family, origin = first_generation(jax.random.fold_in(key, 0), pond, plan)
    save_genes(genes, folder / "first.npz")
    ids, parent, next_id = np.arange(n), np.full(n, -1), n
    records: list[dict[str, object]] = []
    for number in range(1, plan.generations + 1):
        begun, keys = time.perf_counter(), jax.random.split(jax.random.fold_in(key, number), 4)
        body = bodies(genes.body)
        practised, price = genes, np.zeros(n)
        if plan.practice:
            if plan.skill == "cheap":  # it earns by beating what it managed before
                price = PAY * efficiency(pond.rounds(keys[0], genes, body, plan.first_tests)[1])
            practised, _ = pond.rounds(keys[1], genes, body, plan.practice, learn=True, price=price)
        _, tested = pond.rounds(keys[2], practised, body, plan.tests)
        # the same water and luck without what was learnt, which says what practice was worth
        control = pond.rounds(keys[2], genes, body, plan.tests)[1] if plan.practice else tested
        score = score_of(tested, plan)
        chosen = choose(score, family, plan.parents, plan.family_most)
        done = summary(tested, plan)
        columns = {"id": ids, "parent": parent, "family": family, "score": score, "unpractised": measure(control, plan), **done}
        if isinstance(tested, Sums):
            columns["efficiency"] = efficiency(tested)
        records.append({"generation": number, "chosen": chosen.tolist(), **{name: np.round(value, 6).tolist() for name, value in columns.items()}, **shapes(genes, body)})
        save_genes(take(practised, chosen[:1]), folder / f"best-{number:03d}.npz")
        save_genes(take(practised, chosen), folder / "parents.npz")
        about = {"plan": plan.model_dump(), "origin": origin, "drill": pacing.settings() if plan.skill == "pace" else {}, "decisions": pacing.DECISIONS if plan.skill == "pace" else DECISIONS, "stroke": STROKE, "leg": LEG, "pay": PAY, "box": config.nx, "device": jax.devices()[0].device_kind, "jax": jax.__version__, "world": config.model_dump()}
        (folder / "generations.json").write_text(json.dumps(about | {"generations": records}), encoding="utf-8")
        top = chosen[0]
        gain = f", practice x{np.median(measure(tested, plan) / np.maximum(measure(control, plan), 1e-9)):.2f}" if plan.practice else ""
        print(
            f"{number:3d}: best {score[top]:.2f} (family {family[top]}, {', '.join(f'{name} {value[top]:.3g}' for name, value in done.items())}), parents {score[chosen].mean():.2f}, "
            f"middle {np.median(score):.2f}{gain}, {len(set(family[chosen].tolist()))} families ({time.perf_counter() - begun:.0f} s)",
            flush=True,
        )
        if number == plan.generations:
            break
        of = chosen[np.arange(n - chosen.size) % chosen.size]
        parents = take(practised, chosen)
        genes = join(parents, young_of(keys[3], take(practised, of), config, plan.evolve))
        born = next_id + np.arange(of.size)
        ids, parent, family = np.concatenate([ids[chosen], born]), np.concatenate([parent[chosen], ids[of]]), family[np.concatenate([chosen, of])]
        next_id += of.size
    print(f"Kept in {folder}")
    return folder


if __name__ == "__main__":
    run_breeding(Plan(**dict(pair.split("=", 1) for pair in sys.argv[1:])))
