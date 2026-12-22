"""Spores touching each other: finding neighbours, pushing apart, biting, stabbing and sticking."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import MAX_FIN, MAX_LENGTH, MAX_RADIUS, MAX_REACH, N_PARTS, Body, Load, Motion, Pose, Push, cross, direction, half_axes, pose, push_at, sharpness
from sporeling.config import WorldConfig
from sporeling.grid import add_at

N_NEAR: int = 12  # closest neighbours each spore can touch at once
PER_BIN: int = 12  # spores noticed in one search bin; more than this in one spot are missed
GLUE_REACH: float = 1.5  # cells: a gap that glue still pulls across
BIN: float = MAX_REACH + MAX_RADIUS * MAX_LENGTH**0.5 + 1.8  # cells: the longest limb, the trunk it stabs and one decision's movement


class Near(NamedTuple):
    """The closest neighbours of each spore."""

    index: jax.Array  # (n, N_NEAR)
    real: jax.Array  # (n, N_NEAR) False where there are fewer neighbours


class Touch(NamedTuple):
    """What a spore feels of the others touching it."""

    side: jax.Array  # (n, 2) direction of the contact in the spore's own frame (ahead, left), by depth
    size: jax.Array  # (n,) how much bigger the one at its mouth is, 0 if none
    bitten: jax.Array  # (n,) strength of the bites on it over the last decision
    mouth_on: jax.Array  # (n,) place of the spore at its mouth
    mouthful: jax.Array  # (n,) strength of its bite on that spore
    mauling: jax.Array  # (n,) strength of its bite on a resting spore, in the same units
    mauled: jax.Array  # (n,) total of such bites on this spore, and of stabs
    stabbing: jax.Array  # (n,) wounds its spikes gave
    at_mouth: jax.Array  # (n,) whether anyone is within reach of its mouth
    held: jax.Array  # (n,) how firmly others stick to it, added up
    torn: jax.Array  # (n,) new wounds from stabs and bites, in the energy they will take to heal


def apart(a: jax.Array, b: jax.Array, config: WorldConfig) -> jax.Array:
    """Shortest vector from b to a in the periodic box."""
    box = jnp.array([config.nx, config.ny], jnp.float32)
    return (a - b + box / 2) % box - box / 2


def find_near(position: jax.Array, alive: jax.Array, config: WorldConfig) -> Near:
    """Closest neighbours by sorting spores into bins, so the cost grows with the population and not its square."""
    n = config.n_spores
    columns, rows = int(config.nx // BIN), int(config.ny // BIN)
    column = jnp.minimum((position[:, 0] * columns / config.nx).astype(jnp.int32), columns - 1)
    row = jnp.minimum((position[:, 1] * rows / config.ny).astype(jnp.int32), rows - 1)
    bins = jnp.where(alive, row * columns + column, rows * columns)  # empty places go to a bin nobody searches
    order = jnp.argsort(bins, stable=True)
    ordered = bins[order]
    rank = jnp.arange(n) - jnp.searchsorted(ordered, ordered)
    slot = jnp.where((rank < PER_BIN) & (ordered < rows * columns), ordered * PER_BIN + rank, rows * columns * PER_BIN)
    table = jnp.full(rows * columns * PER_BIN, n).at[slot].set(order, mode="drop").reshape(rows, columns, PER_BIN)

    shifts = jnp.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    around = table[(row[:, None] + shifts[:, 0]) % rows, (column[:, None] + shifts[:, 1]) % columns].reshape(n, -1)
    real = (around < n) & (around != jnp.arange(n)[:, None]) & alive[:, None]
    gap = apart(position[:, None], position[jnp.minimum(around, n - 1)], config)
    distance = jnp.where(real, jnp.linalg.norm(gap, axis=-1), jnp.inf)
    closest, chosen = jax.lax.top_k(-distance, N_NEAR)
    index = jnp.minimum(jnp.take_along_axis(around, chosen, axis=1), n - 1)
    return Near(index, jnp.isfinite(closest))


def reach_towards(body: Body, heading: jax.Array, way: jax.Array) -> jax.Array:
    """How far each trunk extends towards unit vectors of shape (n, k, 2)."""
    a, b = (axis[:, None] for axis in half_axes(body))
    ahead = (way * direction(heading)[:, None]).sum(axis=-1)
    left = (way * direction(heading + jnp.pi / 2)[:, None]).sum(axis=-1)
    return a * b / jnp.sqrt((b * ahead) ** 2 + (a * left) ** 2 + 1e-9)


def _edge(body: Body, heading: jax.Array, index: jax.Array, way: jax.Array) -> jax.Array:
    """How far the trunks of the spores at `index`, of any shape, extend towards unit vectors of that shape and (2,)."""
    a, b = (axis[index] for axis in half_axes(body))
    ahead = (way * direction(heading[index])).sum(axis=-1)
    left = (way * direction(heading[index] + jnp.pi / 2)).sum(axis=-1)
    return a * b / jnp.sqrt((b * ahead) ** 2 + (a * left) ** 2 + 1e-9)


def _facing(body: Body, heading: jax.Array, index: jax.Array, way: jax.Array) -> jax.Array:
    """Which way the edge of the trunks at `index` faces where unit vectors from their middles cross it, as unit vectors.

    On a long trunk that is not the way from its middle, so a push on its side, away from the middle, turns it.
    """
    a, b = (axis[index][..., None] for axis in half_axes(body))
    ahead, left = direction(heading[index]), direction(heading[index] + jnp.pi / 2)
    out = (way * ahead).sum(axis=-1, keepdims=True) / a**2 * ahead + (way * left).sum(axis=-1, keepdims=True) / b**2 * left
    return out / jnp.maximum(jnp.linalg.norm(out, axis=-1, keepdims=True), 1e-9)


def _pick(tree: Body, index: jax.Array) -> Body:
    return jax.tree.map(lambda leaf: leaf[index], tree)


def touching_distance(body: Body, heading: jax.Array, near: Near, way: jax.Array) -> jax.Array:
    """Distance between centres at which two trunks meet, for each neighbour in the unit direction `way`."""
    other = near.index.reshape(-1)
    theirs = reach_towards(_pick(body, other), heading[other], -way.reshape(-1, 1, 2)).reshape(near.index.shape)
    return reach_towards(body, heading, way) + theirs


def push_apart(body: Body, position: jax.Array, heading: jax.Array, near: Near, config: WorldConfig) -> Push:
    """Push on each spore from the trunks overlapping its own; each pair pushes equally and oppositely at the same place."""
    gap = apart(position[:, None], position[near.index], config)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    way = gap / distance[..., None]
    own = jnp.broadcast_to(jnp.arange(config.n_spores)[:, None], near.index.shape)
    reach = _edge(body, heading, own, -way)
    overlap = jnp.maximum(reach + _edge(body, heading, near.index, way) - distance, 0) * near.real
    away = _facing(body, heading, near.index, way) - _facing(body, heading, own, -way)  # halfway between how both edges face
    away /= jnp.maximum(jnp.linalg.norm(away, axis=-1, keepdims=True), 1e-9)
    return push_at(config.stiffness * overlap[..., None] * away, -(reach - overlap / 2)[..., None] * way)


def gap_to(body: Body, position: jax.Array, heading: jax.Array, index: jax.Array, points: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Distance from each point to the edge of the trunk of the spore at `index`, below 0 inside it, and the way to its middle."""
    gap = apart(position[index], points, config)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    way = gap / distance[..., None]
    return distance - _edge(body, heading, index, -way), way


def against(
    body: Body, motion: Motion, tips: jax.Array, rock: jax.Array, near: Near, before: jax.Array, sticking: jax.Array, alive: jax.Array, config: WorldConfig
) -> jax.Array:
    """What the tip of each part touches, (n, N_PARTS): the place of another spore, n for rock or built matter, or -1 for nothing.

    `tips` are places, `rock` is where they are in something solid, and `before` is what they touched a decision ago. A part that is
    `sticking` does not let go of a spore until a gap opens that glue cannot bridge.
    """
    n = config.n_spores
    others = jnp.broadcast_to(near.index[:, None], (*tips.shape[:2], N_NEAR))
    past = jnp.where(near.real[:, None], gap_to(body, motion.position, motion.heading, others, tips[:, :, None], config)[0], jnp.inf)
    closest = jnp.argmin(past, axis=-1)
    touched = jnp.where(jnp.min(past, axis=-1) < 0, jnp.take_along_axis(others, closest[..., None], axis=-1)[..., 0], jnp.where(rock, n, -1))
    held = jnp.clip(before, 0, n - 1)
    still = sticking & (before >= 0) & (before < n) & alive[held] & (gap_to(body, motion.position, motion.heading, held, tips, config)[0] < GLUE_REACH)
    return jnp.where(body.size > 0, jnp.where(still, before, touched), -1).astype(jnp.int32)


def hold_on(
    body: Body, position: jax.Array, heading: jax.Array, offsets: jax.Array, held: jax.Array, grip: jax.Array, config: WorldConfig
) -> tuple[Load, Push]:
    """Pull of glue on every tip, and the push on the trunks held: they are pulled together once a gap opens
    between them, equally both ways. `offsets` are the tips from the middle of their trunk, `held` is as `against` gives it.

    The pull is on the line through the middle of the trunk held, so it turns only the holder."""
    other = jnp.clip(held, 0, config.n_spores - 1)
    past, way = gap_to(body, position, heading, other, position[:, None] + offsets, config)
    firm = config.stick_strength * grip * ((held >= 0) & (held < config.n_spores))
    pull = (firm * jnp.clip(past, 0, GLUE_REACH))[..., None] * way
    none = jnp.zeros_like(firm)
    load = Load(jnp.concatenate([jnp.zeros_like(pull), pull], axis=1), jnp.concatenate([none, firm * (past > 0)], axis=1), jnp.zeros((none.shape[0], 2 * N_PARTS)))
    return load, Push(-add_at((config.n_spores, 2), other, pull), jnp.zeros(config.n_spores))


def limbs_apart(body: Body, position: jax.Array, heading: jax.Array, limbs: Pose, near: Near, config: WorldConfig) -> tuple[Load, Push]:
    """What the middle and then the tip of every part bear from trunks and other limbs in its way, and the
    push on those trunks, equal and opposite.

    The middle and tip of each part push on trunks they are in, unless they are sharp and slide in. Two parts push on each other
    as discs round their middles.
    """
    n, sharp = config.n_spores, sharpness(body)
    points = position[:, None] + jnp.concatenate([limbs.middle, limbs.tip], axis=1)
    firm = jnp.tile((body.size > 0) * (1 - sharp), 2)
    others = jnp.broadcast_to(near.index[:, None], (*points.shape[:2], N_NEAR))
    past, way = gap_to(body, position, heading, others, points[:, :, None], config)
    shove = -(jnp.maximum(-past, 0) * near.real[:, None] * firm[..., None])[..., None] * _facing(body, heading, others, -way)
    places = apart(points[:, :, None], position[others], config)  # from the middle of the trunk pushed
    on_trunks = Push(config.limb_push * add_at((n, 2), others, shove), config.limb_push * add_at((n,), others, cross(places, shove)))
    on_limbs = -shove.sum(axis=2)

    middles = points[:, :N_PARTS]
    gap = apart(middles[:, :, None, None], middles[near.index][:, None], config)  # (n, N_PARTS, N_NEAR, N_PARTS, 2)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    room = 0.25 * (body.size[:, :, None, None] + body.size[near.index][:, None])
    both = (body.size[:, :, None, None] > 0) & (body.size[near.index][:, None] > 0) & near.real[:, None, :, None]
    meet = (jnp.maximum(room - distance, 0) * both / distance)[..., None] * gap
    # along the line between two middles, so it turns both spores by opposite amounts
    force = config.limb_push * on_limbs.at[:, :N_PARTS].add(meet.sum(axis=(2, 3)))
    pressed = ((past < 0) * near.real[:, None] * firm[..., None]).sum(axis=2).at[:, :N_PARTS].add((both & (room > distance)).sum(axis=(2, 3)))
    return Load(force, config.limb_push * pressed, jnp.zeros_like(pressed)), on_trunks


def _stabs(body: Body, motion: Motion, near: Near, config: WorldConfig) -> jax.Array:
    """Wounds each spore's spikes give each neighbour over one decision, shape (n, N_NEAR).

    A spike wounds while its tip is inside another's trunk, whoever moved into whom, and harder the bigger the body behind
    it and the faster the two are moving together. Nobody gains what the wounded will spend on healing.
    """
    tips = motion.position[:, None] + pose(body, motion, config).tip
    gap = apart(tips[:, :, None], motion.position[near.index][:, None], config)  # (n, N_PARTS, N_NEAR, 2)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    n, parts, others = distance.shape
    flat = near.index.reshape(-1)
    way = (gap / distance[..., None]).transpose(0, 2, 1, 3).reshape(n * others, parts, 2)
    theirs = reach_towards(_pick(body, flat), motion.heading[flat], way).reshape(n, others, parts).transpose(0, 2, 1)
    towards = apart(motion.position[near.index], motion.position[:, None], config)
    towards = towards / jnp.maximum(jnp.linalg.norm(towards, axis=-1, keepdims=True), 1e-3)
    closing = ((motion.velocity[:, None] - motion.velocity[near.index]) * towards).sum(axis=-1)
    force = jnp.clip(0.25 + closing / config.charge_speed, 0.25, 2.0)
    strength = config.stab_strength * config.steps_per_decision * sharpness(body) * body.size / MAX_FIN * body.radius[:, None] ** 2
    return (strength[..., None] * (distance < theirs)).sum(axis=1) * force * near.real * (1 - body.armour[near.index])


def bite_and_stab(body: Body, motion: Motion, awake: jax.Array, bite: jax.Array, near: Near, config: WorldConfig) -> tuple[Touch, jax.Array]:
    """What everyone does to each other over one decision, and feels of it.

    `bite`, from 0 to 1, is how hard each bites the spore at its mouth. A bite only wounds: it takes no energy, so what the
    victim has stored is still in its carcass if it dies. Bigger spores bite harder and can take more. A resting spore is
    easy prey: every bite or stab goes deeper and hurries its death. A limb that is closer than the trunk is bitten instead, if
    limbs can be bitten off. Also returns the new wounds of each part, (n, N_PARTS).
    """
    n = config.n_spores
    position, other = motion.position, near.index
    ahead = direction(motion.heading)
    lips = position + half_axes(body)[0][:, None] * ahead
    to_lips = apart(lips[:, None], position[other], config)
    far = jnp.maximum(jnp.linalg.norm(to_lips, axis=-1), 1e-3)
    flat = other.reshape(-1)
    theirs = reach_towards(_pick(body, flat), motion.heading[flat], (to_lips / far[..., None]).reshape(-1, 1, 2))
    reach = far - theirs.reshape(far.shape)
    reach = jnp.where(near.real, reach, jnp.inf)
    nearest = jnp.argmin(reach, axis=1)
    touching = jnp.min(reach, axis=1) < config.mouth_reach
    target = jnp.take_along_axis(other, nearest[:, None], axis=1)[:, 0]

    on_limb, part = jnp.zeros(n, dtype=bool), jnp.zeros(n, dtype=jnp.int32)
    if config.sever > 0:
        middles = position[:, None] + pose(body, motion, config).middle
        to_parts = jnp.linalg.norm(apart(lips[:, None, None], middles[other], config), axis=-1) - 0.25 * body.size[other]
        to_parts = jnp.where((body.size[other] > 0) & near.real[..., None], to_parts, jnp.inf).reshape(n, -1)
        first, closest = jnp.argmin(to_parts, axis=1), jnp.min(to_parts, axis=1)
        on_limb = (closest < config.mouth_reach) & (closest < jnp.min(reach, axis=1))
        part = jnp.where(on_limb, first % N_PARTS, 0)
        target = jnp.where(on_limb, jnp.take_along_axis(other, (first // N_PARTS)[:, None], axis=1)[:, 0], target)
        touching |= on_limb

    most = config.bite_strength * config.steps_per_decision * body.radius**2
    advantage = body.jaw * (1 - body.armour[target])
    bitten = most * jnp.maximum(bite, 0) * advantage * (touching & awake)
    mauling = bitten * ~awake[target]
    wounds = add_at((n,), target, bitten * ~on_limb)
    limbs_torn = config.bite_tear * add_at((n, N_PARTS), (target, part), bitten * on_limb)
    stabs = _stabs(body, motion, near, config)
    stabbed = add_at((n,), other, stabs)

    gap = apart(position[other], position[:, None], config)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    depth = touching_distance(body, motion.heading, near, gap / distance[..., None]) - distance
    pull = (gap / distance[..., None] * (jnp.maximum(depth, 0) * near.real)[..., None]).sum(axis=1)
    left = direction(motion.heading + jnp.pi / 2)
    side = jnp.stack([(pull * ahead).sum(axis=1), (pull * left).sum(axis=1)], axis=1)
    size = jnp.where(touching, body.radius[target] - body.radius, 0.0)
    mauled = add_at((n,), target, mauling) + stabbed * ~awake
    torn = (stabbed + config.bite_tear * wounds) * jnp.where(awake, 1.0, config.rest_tear)
    return Touch(side, size, wounds + limbs_torn.sum(axis=1) / max(config.bite_tear, 1e-9), target.astype(jnp.int32), bitten, mauling, mauled, stabs.sum(axis=1), touching, jnp.zeros(n), torn), limbs_torn
