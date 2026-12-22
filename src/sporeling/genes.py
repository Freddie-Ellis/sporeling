"""What a spore inherits, and how copies go wrong.

Genes hold the recipe of the body (`plan.py`), the architecture of the brain, the connection strengths it is born with, and how it
learns. What a parent learnt in its life is not in its genes, unless `inherit_learnt` is raised.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from sporeling.brain import CLUSTERS, CORE, DRAWS, FELT, SHAPES, SIZE, SLOWEST, WEIGHT_LIMIT, Parts, Wiring, allowed, random_weights, random_wiring
from sporeling.config import WorldConfig
from sporeling.plan import Recipe, mutate_recipe, random_recipes

FOODS: tuple[str, ...] = ("Light food", "Dark food", "Flesh")
SENSE_PARTS: tuple[str, ...] = ("eye", "nose", "piece", "levels", "touch", "inner")  # parts of a brain that fit any other
LEARN_LIMIT: float = 0.03
EXPLORE_LIMITS: tuple[float, float] = (0.02, 1.0)
type PyTree = Any


class Genes(NamedTuple):
    """One entry per spore."""

    body: Recipe
    wiring: Wiring
    weights: Parts[jax.Array]  # connection strengths at birth
    learn_rate: jax.Array
    explore: jax.Array  # size of the random variation in its actions
    gut: jax.Array  # (n, 3) what it digests: shares for each of `FOODS`, adding up to 1, see `digestion`
    tolerance: jax.Array  # share of the harm of scent it is spared, 0 to 1
    hue: jax.Array  # colour at birth; drifts from parent to child, so relatives look alike


def random_genes(key: jax.Array, n: int, config: WorldConfig) -> Genes:
    """Spores unrelated to each other."""
    keys = jax.random.split(key, 6)
    wiring = jax.vmap(random_wiring)(jax.random.split(keys[1], n))
    return Genes(
        body=random_recipes(keys[0], n, config),
        wiring=wiring,
        weights=jax.vmap(random_weights)(jax.random.split(keys[2], n), wiring),
        learn_rate=config.learn_rate * jnp.exp(jax.random.normal(keys[3], (n,))),
        explore=jnp.clip(config.explore * jnp.exp(0.5 * jax.random.normal(keys[4], (n,))), *EXPLORE_LIMITS),
        gut=_any_gut(jax.random.fold_in(key, 1), (n,)),
        tolerance=0.3 * jax.random.uniform(jax.random.fold_in(key, 2), (n,)),
        hue=jax.random.uniform(keys[5], (n,)),
    )


def digestion(gut: jax.Array, config: WorldConfig) -> jax.Array:
    """How well a gut handles each of `FOODS`, 0 to 1: the share of the energy it gets out, or for flesh how fast it takes it in."""
    return gut**config.diet_trade


def _any_gut(key: jax.Array, shape: tuple[int, ...] = ()) -> jax.Array:
    """Shares for each food, adding up to 1, spread evenly over every way to divide them."""
    return jax.random.dirichlet(key, jnp.ones(len(FOODS)), shape)


def mutate_brain(key: jax.Array, wiring: Wiring, weights: Parts[jax.Array], config: WorldConfig) -> tuple[Wiring, Parts[jax.Array]]:
    """Random changes to single connections and neurons, and now and then a whole core cluster copied or lost."""
    keys, amount = jax.random.split(key, 9), config.mutation
    connected, exists, speed = wiring.connected, wiring.exists, wiring.log_speed

    # ---- copy a cluster into an empty place; both copies then speak at half strength, so little changes at first ----
    live, rows = exists.reshape(CLUSTERS, SIZE).any(axis=1), jnp.arange(CORE)
    source, place = jax.random.categorical(keys[0], jnp.where(live, 0.0, -jnp.inf)), jnp.argmin(live)
    copies = (jax.random.uniform(keys[1]) < config.cluster_change * amount) & ~live.all() & live.any()
    of = jnp.where((rows // SIZE == place) & copies, source * SIZE + rows % SIZE, rows)
    twin = copies & ((rows // SIZE == place) | (rows // SIZE == source))
    exists, speed = exists[of], speed[of]
    # the core, the action clusters and the value listen to the same sources, the core among them
    column = jnp.arange(SHAPES.core[1]).at[FELT : FELT + CORE].set(FELT + of)
    half = jnp.ones(SHAPES.core[1]).at[FELT : FELT + CORE].set(jnp.where(twin, 0.5, 1.0))
    weights = weights._replace(core=(weights.core[:, column] * half)[of], act=weights.act[:, column] * half, value=weights.value[:, column] * half)
    connected = connected._replace(core=connected.core[:, column][of], act=connected.act[:, column], value=connected.value[:, column])

    # ---- lose a cluster, or gain or lose one neuron of a living cluster ----
    lost = (jax.random.uniform(keys[2]) < config.cluster_change * amount) & (rows // SIZE == jax.random.randint(keys[3], (), 0, CLUSTERS))
    exists &= ~lost
    flips = (rows == jax.random.randint(keys[4], (), 0, CORE)) & (jax.random.uniform(keys[5]) < config.neuron_change * amount)
    exists ^= flips & jnp.repeat(exists.reshape(CLUSTERS, SIZE).any(axis=1), SIZE)

    # ---- connections ----
    chance = config.connection_change * amount

    def change(number: int, strength: jax.Array, exist: jax.Array, allow: jax.Array, plastic: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """New strengths, connections and readiness to learn of one part."""
        draw_key, share_key, nudge_key, new_key, plastic_key = jax.random.split(jax.random.fold_in(keys[6], number), 5)
        shape = strength.shape
        draw = jax.random.uniform(draw_key, shape)
        added = ~exist & allow & (draw < chance)
        exist = (exist & allow & (draw >= chance)) | added
        nudged = strength + 0.3 * amount * (jax.random.uniform(share_key, shape) < 0.1) * jax.random.normal(nudge_key, shape)
        strength = jnp.where(added, 0.5 * jax.random.normal(new_key, shape), nudged)
        strength = jnp.clip(strength, -WEIGHT_LIMIT, WEIGHT_LIMIT) * exist
        return strength, exist, jnp.clip(plastic + 0.1 * amount * jax.random.normal(plastic_key, shape[:1]), 0, 1)

    changed = [change(*part) for part in zip(DRAWS, weights, connected, allowed(exists), wiring.plastic, strict=True)]
    weights, connected, plastic = (Parts(*parts) for parts in zip(*changed, strict=True))
    speed = jnp.clip(speed + 0.2 * amount * jax.random.normal(keys[7], (CORE,)), SLOWEST, 0.0)
    return Wiring(exists, connected, speed, plastic), weights


def _new_gut(key: jax.Array, gut: jax.Array, config: WorldConfig) -> jax.Array:
    """A child's gut: nearly its parent's, or now and then any at all, since the way from one diet to another leads
    through guts that are poorer at both."""
    keys = jax.random.split(key, 3)
    near = jnp.maximum(gut + 0.05 * config.mutation * jax.random.normal(keys[0], gut.shape), 0)
    near = near / jnp.maximum(near.sum(), 1e-6)
    return jnp.where(jax.random.uniform(keys[1]) < config.diet_change * config.mutation, _any_gut(keys[2]), near)


def mix(key: jax.Array, one: Genes, other: Genes, config: WorldConfig) -> Genes:
    """Genes put together from two spores, block by block: the trunk and its senses, each limb gene, each sense network, the
    rest of the brain, and each single trait. `mix` 1 gives both spores the same chance at every block."""
    keys = iter(jax.random.split(key, 20))

    def pick(a: PyTree, b: PyTree, shape: tuple[int, ...] = ()) -> PyTree:
        """All of these from the same spore, or for each entry of the first axis if a shape is given."""
        swap = jax.random.uniform(next(keys), shape) < 0.5 * config.mix
        return jax.tree.map(lambda x, y: jnp.where(swap.reshape(*shape, *[1] * (x.ndim - len(shape))), y, x), a, b)

    limbs = pick(one.body.limbs, other.body.limbs, one.body.limbs.size.shape)
    body = pick(one.body._replace(limbs=()), other.body._replace(limbs=()))._replace(limbs=limbs)
    parts = [Parts(*zip(g.weights, g.wiring.connected, g.wiring.plastic, strict=True)) for g in (one, other)]
    core, theirs = ((p._replace(**dict.fromkeys(SENSE_PARTS, ())), g.wiring.exists, g.wiring.log_speed) for p, g in zip(parts, (one, other), strict=True))
    rest, exists, log_speed = pick(core, theirs)
    whole = rest._replace(**{name: pick(*(getattr(p, name) for p in parts)) for name in SENSE_PARTS})
    weights, connected, plastic = (Parts(*values) for values in zip(*whole, strict=True))
    singles = {name: pick(getattr(one, name), getattr(other, name)) for name in ("learn_rate", "explore", "gut", "tolerance", "hue")}
    return Genes(body=body, wiring=Wiring(exists, connected, log_speed, plastic), weights=weights, **singles)


def mutate(key: jax.Array, genes: Genes, config: WorldConfig) -> Genes:
    """A copy of one spore's genes with random changes. `mutation` scales how many and how large they are."""
    keys = iter(jax.random.split(key, 10))
    amount = config.mutation

    def nudge(values: jax.Array, size: float, share: float = 1.0) -> jax.Array:
        changed = jax.random.uniform(next(keys), values.shape) < share
        return values + size * amount * changed * jax.random.normal(next(keys), values.shape)

    body = mutate_recipe(next(keys), genes.body, config)

    wiring, weights = mutate_brain(next(keys), genes.wiring, genes.weights, config)
    return Genes(
        body=body,
        wiring=wiring,
        weights=weights,
        learn_rate=jnp.minimum(genes.learn_rate * jnp.exp(nudge(jnp.zeros(()), 0.2)), LEARN_LIMIT),
        explore=jnp.clip(genes.explore * jnp.exp(nudge(jnp.zeros(()), 0.1)), *EXPLORE_LIMITS),
        gut=_new_gut(jax.random.fold_in(key, 1), genes.gut, config),
        tolerance=jnp.clip(genes.tolerance + 0.05 * amount * jax.random.normal(jax.random.fold_in(key, 2)), 0, 1),
        hue=nudge(genes.hue, 0.01) % 1.0,
    )
