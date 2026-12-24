"""One more skill for breeding: when to swim hard and when to save energy. `breeding.py` runs it as `skill=pace`.

Each spore is alone in still, dark water of its own, as in `targets.py`, but its energy is never topped up. Upkeep and strokes drain it under the usual laws, and only eating refills it.
One that runs out collapses, and as food only ever appears some way off, that is the end of its round.

Food comes now and then. A round has four spells of 125 decisions. In each, one patch appears after 1 to 50 of them, at any angle, and is gone 75 decisions later, eaten or not.
Two of the four are near and two far. Once the mouth has come within 2.5 cells there are
5 decisions to eat in. A meal is a small one: food gives a quarter of its usual energy here.

What counts is meals reached, and a little for the way to each, so that near misses are told apart. Pace itself is never scored: it is only recorded, apart for the time with food there to be reached and the time without.
All spores meet the same times, distances and angles in a round. `hidden=True` takes away the smell of the food, but it can still be reached, tasted
by a spore that is on it, and eaten.
What came of it: `docs/breeding.md`.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.body import N_NERVES, Body, direction
from sporeling.brain import newborn
from sporeling.contact import apart
from sporeling.genes import Genes, digestion
from sporeling.life import present_body, reserve, settle
from sporeling.practice import PATCH, blob, decision, refreshed, seen_from
from sporeling.targets import ALONE, BOX, REACHED, _share
from sporeling.world import World, create

# ---- settings ----
SPELL = 125  # decisions, with one patch in each
SPELLS = 4
STAYS = 75  # decisions a patch lasts
MEAL = 5  # decisions from reaching a patch until it is gone
NEAR = (6.0, 9.0)  # cells away that a patch appears
FAR = (10.0, 14.0)
WAY_WORTH = 0.25  # meals that coming all the way to a patch counts for, on top of the meal
START = 0.5  # share of a full reserve at the start of a round; stamina is full
POOR = 0.25  # energy in food compared with the open world
DECISIONS = SPELL * SPELLS
WATER = ALONE.model_copy(update={"energy_per_food": POOR * ALONE.energy_per_food})


class Pace(NamedTuple):
    """Sums over the decisions a spore was awake in one state: with food to be reached, or without."""

    time: jax.Array  # decisions
    spent: jax.Array  # energy
    moved: jax.Array  # cells, from decision to decision
    strokes: jax.Array  # of its average nerve in use


class Sums(NamedTuple):
    """What each spore did in a round."""

    meals: jax.Array  # patches its mouth came to
    far_meals: jax.Array  # those of them that were far
    way: jax.Array  # share of the way to each patch it covered at its closest, added up
    eaten: jax.Array  # energy
    awake: jax.Array  # share of the round
    food: Pace  # there, and not yet reached
    none: Pace


class Trip(NamedTuple):
    """Everything that changes in a round."""

    world: World
    target: jax.Array  # (2,) whole cells
    there: jax.Array  # whether a patch is out
    far: jax.Array  # whether it appeared far away
    age: jax.Array  # decisions since it appeared
    eating: jax.Array  # and since it was reached
    start: jax.Array  # cells from the mouth to it when it appeared
    closest: jax.Array  # and at best since
    sums: Sums
    key: jax.Array  # of the times and places in this round


def spell(key: jax.Array, number: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """When in its spell patch `number` of a round appears, at what angle from the heading, how many cells away, and whether that is far."""
    own = jax.random.split(jax.random.fold_in(key, number), 3)
    far = jax.random.permutation(jax.random.fold_in(key, 1_000_000), SPELLS)[number % SPELLS] < SPELLS // 2
    least, most = (jnp.where(far, *ends) for ends in zip(FAR, NEAR, strict=True))
    return jax.random.randint(own[0], (), 1, SPELL - STAYS + 1), jax.random.uniform(own[1], maxval=2 * jnp.pi), jax.random.uniform(own[2], minval=least, maxval=most), far


def begin(key: jax.Array, quiet: World, genes: Genes, body: Body) -> Trip:
    """A rested spore with half its energy in the middle of still, empty water. Genes and body have a leading axis of 1."""
    keys = jax.random.split(key, 3)
    spores = settle(keys[0], genes, jnp.full((1, 2), BOX / 2), jnp.zeros(1), jnp.zeros((), jnp.int32), body)
    spores = spores._replace(mind=jax.vmap(newborn)(genes.weights))
    fields = ("food", "dark_food", "waste", "nutrients", "built", "carcass", "fat", "smell", "dark_smell", "rot", "scent", "light")
    world = refreshed(quiet._replace(spores=spores, key=keys[1], **dict.fromkeys(fields, jnp.zeros_like(quiet.food))), WATER)
    world = world._replace(spores=world.spores._replace(energy=START * reserve(present_body(world.spores, WATER), WATER)))
    nothing, no, count = jnp.zeros(()), jnp.zeros((), bool), jnp.zeros((), jnp.int32)
    pace = Pace(*[nothing] * len(Pace._fields))
    return Trip(world, jnp.zeros(2), no, no, count, count, nothing + 1e3, nothing + 1e3, Sums(nothing, nothing, nothing, nothing, nothing, pace, pace), keys[2])


def go_on(trip: Trip, patch: tuple[jax.Array, jax.Array], hidden: bool) -> Trip:
    """One decision under the usual laws, and food that comes or goes if it is time. `patch` is a patch at cell (0, 0) and its smell."""
    before = trip.world
    world = decision(before, WATER)
    eaten = digestion(world.spores.genes.gut, WATER)[0, 0] * WATER.energy_per_food * (world.tally.traded - before.tally.traded)[0]
    spent = eaten - world.spores.reward[0] / WATER.reward_scale
    moved = jnp.linalg.norm(apart(world.spores.motion.position[0], before.spores.motion.position[0], WATER))
    used = (jax.nn.one_hot(world.spores.body.nerve[0], N_NERVES) * (world.spores.body.size[0] > 0)[:, None]).max(axis=0)
    beat = jnp.abs((world.spores.motion.beat - before.spores.motion.beat + jnp.pi) % (2 * jnp.pi) - jnp.pi)[0]
    strokes = (beat * used).sum() / jnp.maximum(used.sum(), 1) / (2 * jnp.pi)

    away, _ = seen_from(world, trip.target, WATER)
    closest = jnp.where(trip.there, jnp.minimum(trip.closest, away), trip.closest)
    awake, searching = before.spores.awake[0], trip.there & (trip.closest >= REACHED)
    new = trip.there & (closest < REACHED) & (trip.closest >= REACHED)

    def add(pace: Pace, counts: jax.Array) -> Pace:
        return Pace(*(total + counts * part for total, part in zip(pace, (1.0, spent, moved, strokes), strict=True)))

    sums = Sums(
        meals=trip.sums.meals + new,
        far_meals=trip.sums.far_meals + (new & trip.far),
        way=trip.sums.way + trip.there * (_share(closest, trip.start) - _share(trip.closest, trip.start)),
        eaten=trip.sums.eaten + eaten,
        awake=trip.sums.awake + awake / DECISIONS,
        food=add(trip.sums.food, awake & searching),
        none=add(trip.sums.none, awake & ~trip.there),
    )

    # ---- food goes, and food comes ----
    age, eating = trip.age + trip.there, trip.eating + (trip.there & (closest < REACHED))
    there = trip.there & (age < STAYS) & (eating < MEAL)
    time = world.time // WATER.steps_per_decision
    when, turn, cells, far = spell(trip.key, time // SPELL)
    comes = time % SPELL == when
    motion = world.spores.motion
    target = jnp.where(comes, jnp.round(motion.position[0] + cells * direction(motion.heading[0] + turn)), trip.target)
    fresh, smell = (jnp.roll(field, target.astype(jnp.int32)[::-1], (0, 1)) for field in patch)
    world = world._replace(food=jnp.where(comes, fresh, world.food * there), smell=jnp.where(comes, smell, world.smell * there) * (not hidden))
    now, _ = seen_from(world, target, WATER)
    start, closest = (jnp.where(comes, now, old) for old in (trip.start, closest))
    age, eating = (jnp.where(comes, 0, count) for count in (age, eating))
    return Trip(world, target, there | comes, jnp.where(comes, far, trip.far), age, eating, start, closest, sums, trip.key)


def settings() -> dict[str, object]:
    """The numbers of this drill, for the record."""
    return {"spell": SPELL, "spells": SPELLS, "stays": STAYS, "meal": MEAL, "near": NEAR, "far": FAR, "start": START, "poor": POOR, "way_worth": WAY_WORTH}


def food_patch() -> tuple[jax.Array, jax.Array]:
    """A patch at cell (0, 0) and its settled smell."""
    return blob(PATCH, WATER.smell_spread, WATER)


@partial(jax.jit, static_argnames=("rounds", "hidden"))
def run_rounds(key: jax.Array, quiet: World, genes: Genes, body: Body, rounds: int, hidden: bool) -> Sums:
    """Rounds one after another for many spores side by side, each in water of its own. The sums are (rounds, n)."""
    patch = food_patch()

    def one(key: jax.Array, genes: Genes, body: Body) -> Sums:
        genes, body = jax.tree.map(lambda leaf: leaf[None], (genes._replace(learn_rate=jnp.zeros(())), body))
        return jax.lax.scan(lambda trip, _: (go_on(trip, patch, hidden), None), begin(key, quiet, genes, body), None, length=DECISIONS)[0].sums

    return jax.lax.map(lambda key: jax.vmap(one, in_axes=(None, 0, 0))(key, genes, body), jax.random.split(key, rounds))


def score_of(sums: Sums) -> np.ndarray:
    """What decides who breeds, averaged over the rounds: meals reached, and a little for the way to each."""
    return measure(sums) + WAY_WORTH * np.asarray(sums.way).mean(axis=0)


def measure(sums: Sums) -> np.ndarray:
    """Meals reached in a round."""
    return np.asarray(sums.meals).mean(axis=0)


def summary(sums: Sums) -> dict[str, np.ndarray]:
    """Every sum as an average over the rounds, and energy, cells and strokes per decision with food to be reached and without."""
    plain = {name: np.asarray(value).mean(axis=0) for name, value in sums._asdict().items() if not isinstance(value, Pace)}
    for when, pace in (("food", sums.food), ("none", sums.none)):
        time = np.asarray(pace.time).sum(axis=0)
        plain |= {f"{when}_{name}": np.asarray(getattr(pace, name)).sum(axis=0) / np.maximum(time, 1) for name in ("spent", "moved", "strokes")}
    return plain


class Rooms:
    """As many separate waters as there are spores, ready to test them all."""

    config = WATER

    def __init__(self, hidden: bool = False) -> None:
        self.hidden = hidden
        self.quiet = create(jax.random.key(0), WATER)

    def rounds(self, key: jax.Array, genes: Genes, body: Body, count: int, learn: bool = False, price: np.ndarray | float = 0.0) -> tuple[Genes, Sums]:
        """The spores, who learn nothing here, and what they did. Takes what `breeding.Pond.rounds` does."""
        sums = run_rounds(key, self.quiet, genes, body, count, self.hidden)
        if not all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(sums)):
            raise FloatingPointError("a number is not finite")
        return genes, sums
