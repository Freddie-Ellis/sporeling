"""Three skills that need a target, for breeding: turning to it, finding food and eating a carcass. `breeding.py` runs them.

Each spore is alone in still, dark, periodic water of its own, so nobody can smell or eat what was set out for another. Water, bodies, senses, smells and
eating follow the usual laws. Energy is topped up after every decision, nothing dies, and learning is off.

What counts is what was achieved, never "getting closer" from one moment to the next, which every stroke of a wobbling head would earn:

- **turn**: how well it faces a carcass 6 cells away, the average cosine of the angle to it. The target jumps every 50 decisions, to angles spread evenly
  round the spore. In between it keeps pace with the spore, always in the same direction from it, so only turning brings it in front: a target that stayed put would come
  into view of anyone swimming backwards. So standing still, spinning, swimming off, or anything else that ignores the target scores 0.
- **food**: patches reached. For each target the closest its mouth ever came counts too, as a share of the way, so that near misses are told apart.
- **carcass**: energy eaten, and a little for the way, counted the same.

All spores meet the same targets at the same angles in a round. `hidden=True` takes away the smell and sight of the target, which shows what luck and speed alone would score.
What came of it: `docs/breeding.md`.
"""

from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.body import Body, direction
from sporeling.brain import newborn
from sporeling.config import WorldConfig
from sporeling.contact import apart
from sporeling.genes import Genes, digestion
from sporeling.life import settle
from sporeling.practice import DECISIONS, PATCH, REMAINS, WORLD, blob, decision, refreshed, seen_from
from sporeling.world import World, create

# ---- settings ----
type Skill = Literal["turn", "food", "carcass"]
SKILLS: tuple[Skill, ...] = ("turn", "food", "carcass")
BOX = 48  # cells each way, the room a spore has when breeding swimmers
STAYS = 50  # decisions before the target to turn to jumps
REACHED = 2.5  # cells from the mouth to the middle of a target that count as there
GONE = 0.5  # share of a carcass eaten before the next appears
WAY_WORTH = 0.1  # energy that coming all the way to a carcass counts for; half a carcass holds 0.38
DISTANCE: dict[Skill, tuple[float, float]] = {"turn": (6.0, 6.0), "food": (9.0, 13.0), "carcass": (6.0, 9.0)}  # least and most cells away it appears

# a world with one place: `WorldConfig` asks for 16, for the sake of open worlds, and `model_copy` does not check
ALONE = WORLD.model_copy(update={"nx": BOX, "ny": BOX, "n_spores": 1, "stiffness": 0.0, "limb_push": 0.0, "stick_strength": 0.0, "sever": 0.0})
UNSEEN = ALONE.model_copy(update={"carcass_smell": 0.0, "carcass_seen": 1e9})


class Sums(NamedTuple):
    """What each spore did in a round."""

    aim: jax.Array  # average cosine of the angle to the target
    facing: jax.Array  # share of the time within 45 degrees of it; 0.25 by chance
    reached: jax.Array  # targets its mouth came to
    way: jax.Array  # share of the way to each target it covered at its closest, added up
    eaten: jax.Array  # energy
    finished: jax.Array  # carcasses at least half eaten
    spent: jax.Array  # energy
    travelled: jax.Array  # cells, from decision to decision


class Trip(NamedTuple):
    """Everything that changes in a round."""

    world: World
    target: jax.Array  # (2,) whole cells
    bearing: jax.Array  # way from the spore to the target when it appeared, radians, not from the heading
    number: jax.Array  # of targets so far
    start: jax.Array  # cells from the mouth to the target when it appeared
    closest: jax.Array  # and at best since
    sums: Sums
    key: jax.Array  # places the targets of this round


def _place(key: jax.Array, world: World, number: jax.Array, skill: Skill, hidden: bool, config: WorldConfig) -> tuple[World, jax.Array, jax.Array]:
    """Set out target `number` of the round, with its smell, instead of the one before. Also where it is and its bearing."""
    keys = jax.random.split(jax.random.fold_in(key, number), 2)
    if skill == "turn":  # evenly spread round the spore in the course of a round, in random order
        count, once = DECISIONS // STAYS, jax.random.split(jax.random.fold_in(key, 1_000_000))
        turn = 2 * jnp.pi * (jax.random.uniform(once[0]) + jax.random.permutation(once[1], count)[number % count] / count)
    else:
        turn = jax.random.uniform(keys[0], maxval=2 * jnp.pi)
    motion, (near, far) = world.spores.motion, DISTANCE[skill]
    bearing = motion.heading[0] + turn
    world, target = _lay(world, bearing, jax.random.uniform(keys[1], minval=near, maxval=far), skill, hidden, config)
    return world, target, bearing


def _lay(world: World, bearing: jax.Array, far: jax.Array | float, skill: Skill, hidden: bool, config: WorldConfig) -> tuple[World, jax.Array]:
    """Put the target of a skill, with its settled smell, this way and this far from the spore."""
    target = jnp.round(world.spores.motion.position[0] + far * direction(bearing))
    shift = target.astype(jnp.int32)[::-1]  # rows, then columns
    patch, smell = (jnp.roll(field, shift, (0, 1)) for field in blob(PATCH if skill == "food" else 1.0, config.smell_spread, config))
    if skill == "food":
        return world._replace(food=patch * (not hidden), smell=smell * (not hidden)), target
    return world._replace(carcass=patch * REMAINS, rot=smell * REMAINS * config.carcass_smell), target


def begin(key: jax.Array, quiet: World, genes: Genes, body: Body, skill: Skill, hidden: bool, config: WorldConfig) -> Trip:
    """A rested spore in the middle of still water, facing any way, and its first target. Genes and body have a leading axis of 1."""
    keys = jax.random.split(key, 3)
    spores = settle(keys[0], genes, jnp.full((1, 2), BOX / 2), jnp.zeros(1), jnp.zeros((), jnp.int32), body)
    spores = spores._replace(mind=jax.vmap(newborn)(genes.weights))
    fields = ("food", "dark_food", "waste", "nutrients", "built", "carcass", "fat", "smell", "dark_smell", "rot", "scent", "light")
    world = refreshed(quiet._replace(spores=spores, key=keys[1], **dict.fromkeys(fields, jnp.zeros_like(quiet.food))), config)
    number = jnp.zeros((), jnp.int32)
    world, target, bearing = _place(keys[2], world, number, skill, hidden, config)
    far, _ = seen_from(world, target, config)
    return Trip(world, target, bearing, number, far, far, Sums(*[jnp.zeros(())] * len(Sums._fields)), keys[2])


def _share(closest: jax.Array, start: jax.Array) -> jax.Array:
    """How much of the way to a target was covered at best, 0 to 1."""
    return jnp.clip(1 - (closest - REACHED) / jnp.maximum(start - REACHED, 1e-3), 0, 1)


def go_on(trip: Trip, skill: Skill, hidden: bool, config: WorldConfig) -> Trip:
    """One decision under the usual laws, what it achieved, and a new target if it is time for one."""
    before = trip.world
    world = decision(before, config)
    traded = world.tally.traded - before.tally.traded
    eaten = config.energy_per_carcass * traded[1]
    gained = world.spores.reward[0] / config.reward_scale
    fed = eaten + digestion(world.spores.genes.gut, config)[0, 0] * config.energy_per_food * traded[0]

    far, off = seen_from(world, trip.target, config)
    if skill == "turn":
        off = jnp.abs((trip.bearing - world.spores.motion.heading[0] + jnp.pi) % (2 * jnp.pi) - jnp.pi)
    closest = jnp.minimum(trip.closest, far)
    gone = 1 - world.carcass.sum() / (2 * jnp.pi * REMAINS)
    if skill == "turn":
        done = world.time % (STAYS * config.steps_per_decision) == 0
    else:
        done = far < REACHED if skill == "food" else gone > GONE
    sums = Sums(
        aim=trip.sums.aim + jnp.cos(off) / DECISIONS,
        facing=trip.sums.facing + (off < jnp.pi / 4) / DECISIONS,
        reached=trip.sums.reached + ((closest < REACHED) & (trip.closest >= REACHED)),
        way=trip.sums.way + _share(closest, trip.start) - _share(trip.closest, trip.start),
        eaten=trip.sums.eaten + eaten,
        finished=trip.sums.finished + (done & (skill == "carcass")),
        spent=trip.sums.spent + fed - gained,
        travelled=trip.sums.travelled + jnp.linalg.norm(apart(world.spores.motion.position[0], before.spores.motion.position[0], config)),
    )
    number = trip.number + done

    def keep(world: World) -> tuple[World, jax.Array, jax.Array]:
        """The same target, which keeps pace with the spore if the skill is to turn to it."""
        here = _lay(world, trip.bearing, DISTANCE[skill][0], skill, hidden, config) if skill == "turn" else (world, trip.target)
        return *here, trip.bearing

    world, target, bearing = jax.lax.cond(done, lambda world: _place(trip.key, world, number, skill, hidden, config), keep, refreshed(world, config))
    now, _ = seen_from(world, target, config)
    return Trip(world, target, bearing, number, jnp.where(done, now, trip.start), jnp.where(done, now, closest), sums, trip.key)


@partial(jax.jit, static_argnames=("rounds", "skill", "hidden", "config"))
def run_rounds(key: jax.Array, quiet: World, genes: Genes, body: Body, rounds: int, skill: Skill, hidden: bool, config: WorldConfig) -> Sums:
    """Rounds one after another for many spores side by side, each in water of its own. The sums are (rounds, n)."""

    def one(key: jax.Array, genes: Genes, body: Body) -> Sums:
        genes, body = jax.tree.map(lambda leaf: leaf[None], (genes._replace(learn_rate=jnp.zeros(())), body))
        start = begin(key, quiet, genes, body, skill, hidden, config)
        return jax.lax.scan(lambda trip, _: (go_on(trip, skill, hidden, config), None), start, None, length=DECISIONS)[0].sums

    return jax.lax.map(lambda key: jax.vmap(one, in_axes=(None, 0, 0))(key, genes, body), jax.random.split(key, rounds))


def score_of(sums: Sums, skill: Skill) -> np.ndarray:
    """What decides who breeds, for each spore, averaged over the rounds."""
    aim, way, eaten = (np.asarray(each).mean(axis=0) for each in (sums.aim, sums.way, sums.eaten))
    return {"turn": aim, "food": way, "carcass": eaten + WAY_WORTH * way}[skill]


def measure(sums: Sums, skill: Skill) -> np.ndarray:
    """How well each spore does the skill, without credit for the way: average cosine of the angle, patches reached, or energy eaten, a round."""
    return np.asarray({"turn": sums.aim, "food": sums.reached, "carcass": sums.eaten}[skill]).mean(axis=0)


class Rooms:
    """As many separate waters as there are spores, ready to test them all."""

    def __init__(self, skill: Skill, hidden: bool = False) -> None:
        self.skill, self.hidden = skill, hidden
        self.config = UNSEEN if hidden else ALONE
        self.quiet = create(jax.random.key(0), self.config)

    def rounds(self, key: jax.Array, genes: Genes, body: Body, count: int) -> Sums:
        sums = run_rounds(key, self.quiet, genes, body, count, self.skill, self.hidden, self.config)
        if not all(bool(jnp.isfinite(leaf).all()) for leaf in sums):
            raise FloatingPointError("a number is not finite")
        return sums
