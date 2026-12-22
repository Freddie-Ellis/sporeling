"""Body plans: the recipe a spore inherits, and how a body grows from it.

A recipe is a trunk plus a few limb genes. One limb gene can make many parts: repeated round the trunk, repeated end to end
as a jointed limb, mirrored to the other side, and grown on the trunk or on the parts of another limb gene, so limbs can
branch. Genes that are never reached, for example because they grow on a limb that was lost, do nothing until a mutation
connects them again. Mutation can copy a whole limb gene, and the copy is then free to become something else.

No part has a name or a job. A piece has a length, a width and a tissue, a mixture of muscle, hard stuff, fat, soaking skin and glue, and the laws of
water and contact decide what that makes it good for: a wide muscular piece rows, a line of them ripples, a narrow hard one
stabs, a wide hard one is a keel, a fat one is a larder, one that soaks up food is a net and a sticky one an anchor or a trap.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import (
    MAX_ARMOUR, MAX_DEPTH, MAX_FIN, MAX_JAW, MAX_LENGTH, MAX_RADIUS, MAX_RANGE, MAX_REACH, MAX_WIDTH, MIN_JAW, MIN_LENGTH, MIN_PART,
    MIN_RADIUS, MIN_WIDTH, N_EYES, N_NERVES, N_PARTS, N_SENSORS, Body,
)  # fmt: skip
from sporeling.config import WorldConfig

N_LIMBS: int = 6  # limb genes; each can make many parts
MAX_REPEAT: int = 4  # parts one limb gene makes in a row or in a chain, on each side
START_NERVES: int = 2  # nerves in use at first: limbs that each get their own mostly pull against each other
MIN_FIN_START: float = 0.5  # shortest limb of an unrelated spore
TISSUES: tuple[str, ...] = ("Muscle", "Hard", "Fat", "Soak", "Glue", "Hollow")  # hollow pieces are jets, and only exist where `jets` is on


class Limbs(NamedTuple):
    """The limb genes of each spore, all (n, N_LIMBS, ...). Angles are for the left side; a mirrored copy turns them over."""

    size: jax.Array  # length of its first part; 0 is an unused gene
    onto: jax.Array  # limb gene it grows on, or -1 for the trunk
    place: jax.Array  # angle round the trunk, if it grows there
    lean: jax.Array  # angle between it and straight out from what it grows on
    repeat: jax.Array  # rounded: how many parts in a row
    chain: jax.Array  # above 0.5 each part grows on the tip of the one before, otherwise side by side
    step: jax.Array  # angle from one repeat to the next
    taper: jax.Array  # size of each repeat compared with the one before
    mirror: jax.Array  # above 0.5 it has a copy on the other side
    at_end: jax.Array  # above 0.5 it grows only on the last part of a chain, otherwise on every part
    width: jax.Array  # of each piece, 0 a needle and 1 a broad blade
    tissue: jax.Array  # (n, N_LIMBS, len(TISSUES)) how much of each, before they are made to add up to 1
    hinge: jax.Array  # -1 to 1: above 0 its hairs hold the water on the way to the tail, below 0 on the way to the nose
    lag: jax.Array  # how far each repeat beats behind the one before, radians
    steer: jax.Array  # how far, and which way, it bends when the spore steers
    nerves: jax.Array  # (n, N_LIMBS, 2) which nerve drives it on the left and on the right


class Recipe(NamedTuple):
    """The body genes of each spore. See `Body` for the trunk and the senses."""

    radius: jax.Array
    length: jax.Array
    jaw: jax.Array
    armour: jax.Array
    sensor_place: jax.Array
    nose: jax.Array
    nose_on: jax.Array  # (n, N_SENSORS) limb gene whose tip carries the nose, or -1 for the trunk
    eye_place: jax.Array
    eye_width: jax.Array
    eye_range: jax.Array
    limbs: Limbs


def _random_limbs(key: jax.Array, shape: tuple[int, ...], config: WorldConfig) -> Limbs:
    """Unrelated limbs on the trunk: mostly mirrored pairs, now and then a row or a chain, of any width and tissue."""
    keys = iter(jax.random.split(key, 18))
    uniform = lambda low=0.0, high=1.0: jax.random.uniform(next(keys), shape, minval=low, maxval=high)  # noqa: E731
    left = jax.random.randint(next(keys), shape, 0, START_NERVES)
    apart = jax.random.uniform(next(keys), shape) < 0.3  # otherwise one nerve drives both sides, so they beat together
    right = jnp.where(apart, jax.random.randint(next(keys), shape, 0, START_NERVES), left)
    return Limbs(
        size=uniform(MIN_FIN_START, 0.75 * MAX_FIN),
        onto=jnp.full(shape, -1, dtype=jnp.int32),
        place=uniform(0.3, jnp.pi),
        lean=0.4 * uniform(-1.0),
        repeat=1 + 2.5 * uniform() ** 2,
        chain=uniform(),
        step=uniform(0.2, 0.7),
        taper=uniform(0.6, 1.0),
        mirror=uniform(0.4),
        at_end=uniform(),
        width=uniform() ** 0.35,
        tissue=jax.random.uniform(next(keys), (*shape, len(TISSUES))) ** jnp.array([0.5, 3.0, 3.0, 5.0, 5.0, 2.0]) * _allowed(config),
        # all limbs of one spore hold the water on the same stroke at first: opposite ones would mostly undo each other
        hinge=uniform() * jnp.where(jax.random.bernoulli(next(keys), shape=(*shape[:-1], 1)), 1.0, -1.0),
        lag=uniform(-1.5, 1.5),
        steer=0.5 * uniform(-1.0),
        nerves=jnp.stack([left, right], axis=-1).astype(jnp.int32),
    )


def _allowed(config: WorldConfig) -> jax.Array:
    """1 for each tissue that can exist in this world."""
    return jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, float(config.jets)])


def random_recipes(key: jax.Array, n: int, config: WorldConfig) -> Recipe:
    """Body plans unrelated to each other, with up to three limb genes in use."""
    keys = jax.random.split(key, 11)
    limbs = _random_limbs(keys[0], (n, N_LIMBS), config)
    used = (jnp.arange(N_LIMBS) < 3) & (jax.random.uniform(keys[1], (n, N_LIMBS)) < 0.7)
    return Recipe(
        radius=jax.random.uniform(keys[2], (n,), minval=MIN_RADIUS, maxval=1.4),
        length=1 + 0.8 * jax.random.uniform(keys[3], (n,)),
        jaw=jnp.exp(0.3 * jax.random.normal(keys[4], (n,))).clip(MIN_JAW, MAX_JAW),
        armour=0.3 * jax.random.uniform(keys[5], (n,)),
        sensor_place=jnp.broadcast_to(2 * jnp.pi * jnp.arange(N_SENSORS) / N_SENSORS, (n, N_SENSORS)),
        nose=jax.random.uniform(keys[6], (n, N_SENSORS), minval=0.3),
        nose_on=jnp.full((n, N_SENSORS), -1, dtype=jnp.int32),
        eye_place=jnp.pi * jax.random.uniform(keys[7], (n, N_EYES), minval=-1),
        eye_width=jax.random.uniform(keys[8], (n, N_EYES), minval=0.3, maxval=1.0),
        eye_range=MAX_RANGE * jnp.maximum(jax.random.uniform(keys[9], (n, N_EYES), minval=-0.5), 0),
        limbs=limbs._replace(size=limbs.size * used),
    )


class Piece(NamedTuple):
    """One entry per place for a part in a body that is still growing."""

    gene: jax.Array  # which limb gene it came from, -1 for none
    number: jax.Array  # how many come before it in its row or chain
    depth: jax.Array  # parts between it and the trunk
    side: jax.Array  # 1 on the left, -1 on the right
    left: jax.Array  # how much further the limb may still reach
    parent: jax.Array  # the part it grows on, -1 for the trunk
    place: jax.Array  # angle round the trunk
    lean: jax.Array  # angle from the part it grows on
    size: jax.Array


def _grow_one(recipe: Recipe) -> Body:
    """The full-grown body of one recipe (without the leading axis).

    Parts are added breadth first: everything on the trunk, then everything on those, until the body has N_PARTS. A part
    is cut short where the limb would reach further than MAX_REACH from the middle of the trunk.
    """
    limbs, places = recipe.limbs, N_PARTS + 1  # place 0 stands for the trunk
    count = jnp.clip(jnp.round(limbs.repeat), 1, MAX_REPEAT).astype(jnp.int32)
    chained = limbs.chain > 0.5
    row = jnp.arange(MAX_REPEAT)[None, None]  # candidates are (limb gene, side, number in a side-by-side row)
    side_of = jnp.array([1.0, -1.0])[None, :, None]
    shape = (N_LIMBS, 2, MAX_REPEAT)
    gene = jnp.broadcast_to(jnp.arange(N_LIMBS)[:, None, None], shape)
    in_row = (row < jnp.where(chained, 1, count)[:, None, None]) & ((side_of > 0) | (limbs.mirror > 0.5)[:, None, None])

    def joined(joint: jax.Array | float, others: jax.Array) -> jax.Array:
        """The next joint of a chain, and then all other candidates."""
        return jnp.append(jnp.asarray(joint, others.dtype), jnp.broadcast_to(others, shape).reshape(-1))

    def visit(state: tuple[Piece, jax.Array], q: jax.Array) -> tuple[tuple[Piece, jax.Array], None]:
        """Add everything that grows on the part in place q."""
        made, total = state
        here = Piece(*(values[q] for values in made))
        own = jnp.maximum(here.gene, 0)
        there = (q == 0) | (here.size > 0)
        last = (q == 0) | ~chained[own] | (here.number + 1 >= count[own])
        grows = there & (here.depth < MAX_DEPTH) & (limbs.onto == here.gene) & ((limbs.at_end <= 0.5) | last)
        again = (limbs.onto == jnp.arange(N_LIMBS)) & (q > 0)  # a limb that grows on itself shrinks as it goes
        number = row + jnp.where(again, here.number + 1, 0)[:, None, None]
        side = here.side * side_of
        turn = limbs.step[:, None, None] * row
        # the next joint of a chain comes before anything that branches off it
        goes_on = (q > 0) & there & chained[own] & (here.number + 1 < count[own]) & (here.depth < MAX_DEPTH)
        size = joined(here.size * limbs.taper[own], limbs.size[:, None, None] * limbs.taper[:, None, None] ** number)
        size = jnp.minimum(jnp.minimum(size, MAX_FIN), here.left)
        wanted = jnp.append(goes_on, (grows[:, None, None] & in_row).reshape(-1)) & (size > MIN_PART)
        new = Piece(
            gene=joined(own, gene),
            number=joined(here.number + 1, number),
            depth=jnp.full(wanted.shape, here.depth + 1),
            side=joined(here.side, side),
            left=here.left - size,
            parent=jnp.full(wanted.shape, q - 1),
            place=joined(0.0, side * (limbs.place[:, None, None] + turn) * (q == 0)),
            lean=joined(here.side * limbs.step[own], side * (limbs.lean[:, None, None] + turn * (q > 0))),
            size=size,
        )
        slot = jnp.where(wanted, total + jnp.cumsum(wanted) - 1, places)
        made = Piece(*(old.at[slot].set(added.astype(old.dtype), mode="drop") for old, added in zip(made, new, strict=True)))
        return (made, jnp.minimum(total + wanted.sum(), places)), None

    trunk = Piece(
        gene=jnp.full(places, -1),
        number=jnp.zeros(places, int),
        depth=jnp.zeros(places, int),
        side=jnp.ones(places),
        left=jnp.full(places, MAX_REACH - recipe.radius * jnp.sqrt(recipe.length)),
        parent=jnp.full(places, -1),
        place=jnp.zeros(places),
        lean=jnp.zeros(places),
        size=jnp.zeros(places),
    )
    (made, _), _ = jax.lax.scan(visit, (trunk, jnp.ones((), int)), jnp.arange(places))
    parts = Piece(*(values[1:] for values in made))
    own, there = jnp.maximum(parts.gene, 0), parts.size > 0
    tissue = limbs.tissue + 1e-3 * (jnp.arange(len(TISSUES)) == 0)  # a piece with genes for nothing else is muscle
    share = tissue / tissue.sum(axis=-1, keepdims=True)
    muscle, hard, fat, soak, glue, hollow = (share[own] * there[:, None]).T
    width = limbs.width[own] * there
    # a nose on a limb sits on the furthest part it can find on its own side, or else on the other
    same_side = parts.side == jnp.where(jnp.sin(recipe.sensor_place) < -1e-3, -1.0, 1.0)[:, None]
    carries = there & (parts.gene == recipe.nose_on[:, None]) & (recipe.nose_on[:, None] >= 0)
    worth = carries * (1 + jnp.arange(N_PARTS) + N_PARTS * same_side)
    nose_on = jnp.where(carries.any(axis=1), jnp.argmax(worth, axis=1), -1)
    return Body(
        radius=recipe.radius, length=recipe.length, jaw=recipe.jaw, armour=recipe.armour,
        sensor_place=recipe.sensor_place, nose=recipe.nose, nose_on=nose_on.astype(jnp.int32),
        eye_place=recipe.eye_place, eye_width=recipe.eye_width, eye_range=recipe.eye_range,
        parent=parts.parent.astype(jnp.int32), place=parts.place, lean=parts.lean, size=parts.size,
        width=width, muscle=muscle, hard=hard, fat=fat, soak=soak, glue=glue, jet=hollow,
        flap=limbs.hinge[own] * parts.side * there, side=parts.side, lag=parts.number * limbs.lag[own], steer=limbs.steer[own],
        nerve=jnp.where(parts.side > 0, limbs.nerves[own, 0], limbs.nerves[own, 1]).astype(jnp.int32),
    )  # fmt: skip


def grow_bodies(recipe: Recipe) -> Body:
    """The full-grown body each recipe describes."""
    return jax.vmap(_grow_one)(recipe)


def mutate_recipe(key: jax.Array, recipe: Recipe, config: WorldConfig) -> Recipe:
    """A copy of one spore's body genes with random changes, small ones everywhere and now and then a change of plan."""
    keys = iter(jax.random.split(key, 64))
    amount = config.mutation

    def nudge(values: jax.Array, size: float, low: float = -jnp.inf, high: float = jnp.inf) -> jax.Array:
        return jnp.clip(values + size * amount * jax.random.normal(next(keys), values.shape), low, high)

    def chance(shape: tuple[int, ...] = ()) -> jax.Array:
        return jax.random.uniform(next(keys), shape) < config.plan_change * amount

    old = recipe.limbs
    limbs = Limbs(
        size=jnp.clip(old.size * jnp.exp(nudge(jnp.zeros(N_LIMBS), 0.08)), 0.0, MAX_FIN),
        onto=old.onto,
        place=nudge(old.place, 0.1),
        lean=nudge(old.lean, 0.1, -1.5, 1.5),
        repeat=nudge(old.repeat, 0.2, 1.0, MAX_REPEAT),
        chain=nudge(old.chain, 0.08, 0.0, 1.0),
        step=nudge(old.step, 0.08, -1.5, 1.5),
        taper=nudge(old.taper, 0.05, 0.4, 1.2),
        mirror=nudge(old.mirror, 0.08, 0.0, 1.0),
        at_end=nudge(old.at_end, 0.08, 0.0, 1.0),
        width=nudge(old.width, 0.08, 0.0, 1.0),
        tissue=nudge(old.tissue, 0.08, 0.0, 1.0) * _allowed(config),
        hinge=nudge(old.hinge, 0.08, -1.0, 1.0),
        lag=nudge(old.lag, 0.15, -jnp.pi, jnp.pi),
        steer=nudge(old.steer, 0.1, -1.0, 1.0),
        nerves=jnp.where(chance((N_LIMBS, 2)), jax.random.randint(next(keys), (N_LIMBS, 2), 0, N_NERVES), old.nerves),
    )
    limbs = limbs._replace(size=limbs.size * (limbs.size > MIN_PART))

    # ---- changes of plan ----
    pick = lambda which: jax.random.categorical(next(keys), jnp.where(which, 0.0, -jnp.inf))  # noqa: E731
    put = lambda into, at, one: jax.tree.map(lambda a, b: a.at[at].set(b, mode="drop"), into, one)  # noqa: E731
    used = limbs.size > 0
    model, spare = pick(used), jnp.argmax(~used)
    twin = jax.tree.map(lambda leaf: leaf[model], limbs)
    twin = twin._replace(  # smaller and a little further round, or growing on the limb it was copied from
        size=0.6 * twin.size,
        place=twin.place + 0.4 * jax.random.normal(next(keys)),
        onto=jnp.where(jax.random.uniform(next(keys)) < 0.4, model, twin.onto).astype(jnp.int32),
    )
    copies = chance() & used.any() & ~used.all()
    limbs = put(limbs, jnp.where(copies, spare, N_LIMBS), twin)

    used = limbs.size > 0
    sprout = jax.tree.map(lambda leaf: leaf[0], _random_limbs(next(keys), (1,), config))
    limbs = put(limbs, jnp.where(chance() & ~used.all(), jnp.argmax(~used), N_LIMBS), sprout._replace(size=0.3 * sprout.size + 0.1))
    limbs = limbs._replace(size=limbs.size.at[jnp.where(chance() & used.any(), pick(used), N_LIMBS)].set(0.0, mode="drop"))
    used = limbs.size > 0
    moved = jax.random.randint(next(keys), (), -1, N_LIMBS)
    limbs = limbs._replace(onto=limbs.onto.at[jnp.where(chance() & used.any(), pick(used), N_LIMBS)].set(moved, mode="drop"))

    seat = jax.random.randint(next(keys), (N_SENSORS,), -1, N_LIMBS)
    return Recipe(
        radius=nudge(recipe.radius, 0.05, MIN_RADIUS, MAX_RADIUS),
        length=nudge(recipe.length, 0.08, MIN_LENGTH, MAX_LENGTH),
        jaw=nudge(recipe.jaw, 0.1, MIN_JAW, MAX_JAW),
        armour=nudge(recipe.armour, 0.05, 0.0, MAX_ARMOUR),
        sensor_place=nudge(recipe.sensor_place, 0.1),
        nose=nudge(recipe.nose, 0.1, 0.0, 1.0),
        nose_on=jnp.where(chance((N_SENSORS,)), seat, recipe.nose_on).astype(jnp.int32),
        eye_place=nudge(recipe.eye_place, 0.1),
        eye_width=nudge(recipe.eye_width, 0.05, MIN_WIDTH, MAX_WIDTH),
        eye_range=nudge(recipe.eye_range, 0.4, 0.0, MAX_RANGE),
        limbs=limbs,
    )
