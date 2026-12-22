"""Spores touching each other: finding neighbours, pushing apart, stabbing, and passing energy by mouth."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import MAX_FIN, MAX_LENGTH, MAX_RADIUS, MAX_REACH, Body, Motion, direction, half_axes, pose, sharpness
from sporeling.config import WorldConfig
from sporeling.grid import add_at

N_NEAR: int = 12  # closest neighbours each spore can touch at once
PER_BIN: int = 12  # spores noticed in one search bin; more than this in one spot are missed
BIN: float = MAX_REACH + MAX_RADIUS * MAX_LENGTH**0.5 + 1.8  # cells: the longest limb, the trunk it stabs and one decision's movement


class Near(NamedTuple):
    """The closest neighbours of each spore."""

    index: jax.Array  # (n, N_NEAR)
    real: jax.Array  # (n, N_NEAR) False where there are fewer neighbours


class Touch(NamedTuple):
    """What a spore feels of the others touching it."""

    side: jax.Array  # (n, 2) direction of the contact in the spore's own frame (ahead, left), by depth
    size: jax.Array  # (n,) how much bigger the one at its mouth is, 0 if none
    bitten: jax.Array  # (n,) strength of the bites on it, less the energy it was given, over the last decision
    mouth_on: jax.Array  # (n,) place of the spore at its mouth
    mouthful: jax.Array  # (n,) strength of its bite on that spore, or the energy it gave to it if negative
    mauling: jax.Array  # (n,) strength of its bite on a resting spore, in the same units
    mauled: jax.Array  # (n,) total of such bites on this spore, and of stabs
    stabbing: jax.Array  # (n,) wounds its spikes gave
    at_mouth: jax.Array  # (n,) whether anyone is within reach of its mouth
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


def _pick(tree: Body, index: jax.Array) -> Body:
    return jax.tree.map(lambda leaf: leaf[index], tree)


def touching_distance(body: Body, heading: jax.Array, near: Near, way: jax.Array) -> jax.Array:
    """Distance between centres at which two trunks meet, for each neighbour in the unit direction `way`."""
    other = near.index.reshape(-1)
    theirs = reach_towards(_pick(body, other), heading[other], -way.reshape(-1, 1, 2)).reshape(near.index.shape)
    return reach_towards(body, heading, way) + theirs


def push_apart(body: Body, position: jax.Array, heading: jax.Array, near: Near, config: WorldConfig) -> jax.Array:
    """Force on each spore from the trunks overlapping its own; each pair pushes equally and oppositely."""
    gap = apart(position[:, None], position[near.index], config)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    way = gap / distance[..., None]
    overlap = jnp.maximum(touching_distance(body, heading, near, -way) - distance, 0) * near.real
    return (config.stiffness * overlap[..., None] * way).sum(axis=1)


def hold_on(
    body: Body, position: jax.Array, heading: jax.Array, target: jax.Array, grip: jax.Array, config: WorldConfig
) -> jax.Array:
    """Force on each spore from grabs and bites that hold: the mouth of one and the edge of the other are pulled together
    once a gap opens between them. The hold is at the mouth, so what is held cannot slip round to the side."""
    lips = position + half_axes(body)[0][:, None] * direction(heading)
    gap = apart(position[target], lips, config)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    way = gap / distance[:, None]
    edge = reach_towards(_pick(body, target), heading[target], -way[:, None])[:, 0]
    pull = (config.grab_strength * grip * jnp.clip(distance - edge, 0, 1.5))[:, None] * way
    return pull - add_at(pull.shape, target, pull)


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


def trade_energy(
    body: Body, motion: Motion, energy: jax.Array, awake: jax.Array, mouth: jax.Array, near: Near, config: WorldConfig
) -> tuple[jax.Array, Touch]:
    """Bites and gifts over one decision: the change in each spore's energy, and what everyone feels.

    `mouth` is in [-1, 1]: positive bites the spore at the mouth, negative gives it energy. A bite only wounds: it takes no energy, so what the
    victim has stored is still in its carcass if it dies. Bigger spores bite harder and can take more. A resting spore is
    easy prey: every bite or stab also hurries its death. It can be fed too.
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

    most = config.bite_strength * config.steps_per_decision * body.radius**2
    advantage = body.jaw * (1 - body.armour[target])
    bite = most * jnp.maximum(mouth, 0) * advantage * (touching & awake)
    mauling = most * jnp.maximum(mouth, 0) * advantage * (touching & awake & ~awake[target])
    gift = jnp.minimum(most * jnp.maximum(-mouth, 0) * (touching & awake), energy)
    wanted = add_at((n,), target, bite)
    received = add_at((n,), target, gift)
    change = received - gift  # only a carcass feeds the biter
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
    mouthful = bite - gift
    return change, Touch(side, size, wanted - received, target.astype(jnp.int32), mouthful, mauling, mauled, stabs.sum(axis=1), touching, stabbed + config.bite_tear * wanted)
