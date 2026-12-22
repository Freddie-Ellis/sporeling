"""What a spore inherits, and how copies go wrong.

Genes hold the recipe of the body (`plan.py`), the architecture of the brain, the connection strengths it is born with, and how it
learns. What a parent learnt in its life is not in its genes, unless `inherit_learnt` is raised.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.brain import CLUSTERS, CORE, FELT, SHAPES, SIZE, SLOWEST, WEIGHT_LIMIT, Parts, Wiring, allowed, random_weights, random_wiring
from sporeling.config import WorldConfig
from sporeling.plan import Recipe, mutate_recipe, random_recipes

LEARN_LIMIT: float = 0.03
EXPLORE_LIMITS: tuple[float, float] = (0.02, 1.0)


class Genes(NamedTuple):
    """One entry per spore."""

    body: Recipe
    wiring: Wiring
    weights: Parts  # connection strengths at birth
    learn_rate: jax.Array
    explore: jax.Array  # size of the random variation in its actions
    gut: jax.Array  # what it digests: 0 only plants, 1 only the dead, see `digestion`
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
        gut=jax.random.uniform(jax.random.fold_in(key, 1), (n,)),
        hue=jax.random.uniform(keys[5], (n,)),
    )


def digestion(gut: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Share of the energy in plants that a gut gets out of them, and how fast it takes in the dead compared with a gut made for them."""
    return (1 - gut) ** config.diet_trade, gut**config.diet_trade


def mutate_brain(key: jax.Array, wiring: Wiring, weights: Parts, config: WorldConfig) -> tuple[Wiring, Parts]:
    """Random changes to single connections and neurons, and now and then a whole core cluster copied or lost."""
    keys, amount = jax.random.split(key, 9), config.mutation
    weights, connected, exists, speed = dict(weights), dict(wiring.connected), wiring.exists, wiring.log_speed

    # ---- copy a cluster into an empty place; both copies then speak at half strength, so little changes at first ----
    live, rows = exists.reshape(CLUSTERS, SIZE).any(axis=1), jnp.arange(CORE)
    source, place = jax.random.categorical(keys[0], jnp.where(live, 0.0, -jnp.inf)), jnp.argmin(live)
    copies = (jax.random.uniform(keys[1]) < config.cluster_change * amount) & ~live.all() & live.any()
    of = jnp.where((rows // SIZE == place) & copies, source * SIZE + rows % SIZE, rows)
    twin = copies & ((rows // SIZE == place) | (rows // SIZE == source))
    exists, speed = exists[of], speed[of]
    for name in ("core", "act", "value"):  # the parts that listen to the core
        column = jnp.arange(SHAPES[name][1]).at[FELT : FELT + CORE].set(FELT + of)
        half = jnp.ones(SHAPES[name][1]).at[FELT : FELT + CORE].set(jnp.where(twin, 0.5, 1.0))
        weights[name], connected[name] = weights[name][:, column] * half, connected[name][:, column]
    weights["core"], connected["core"] = weights["core"][of], connected["core"][of]

    # ---- lose a cluster, or gain or lose one neuron of a living cluster ----
    lost = (jax.random.uniform(keys[2]) < config.cluster_change * amount) & (rows // SIZE == jax.random.randint(keys[3], (), 0, CLUSTERS))
    exists &= ~lost
    flips = (rows == jax.random.randint(keys[4], (), 0, CORE)) & (jax.random.uniform(keys[5]) < config.neuron_change * amount)
    exists ^= flips & jnp.repeat(exists.reshape(CLUSTERS, SIZE).any(axis=1), SIZE)

    # ---- connections ----
    allow, plastic, chance = allowed(exists), {}, config.connection_change * amount
    for i, (name, shape) in enumerate(SHAPES.items()):
        draw_key, share_key, nudge_key, new_key, plastic_key = jax.random.split(jax.random.fold_in(keys[6], i), 5)
        draw = jax.random.uniform(draw_key, shape)
        added = ~connected[name] & allow[name] & (draw < chance)
        connected[name] = (connected[name] & allow[name] & (draw >= chance)) | added
        nudged = weights[name] + 0.3 * amount * (jax.random.uniform(share_key, shape) < 0.1) * jax.random.normal(nudge_key, shape)
        weights[name] = jnp.where(added, 0.5 * jax.random.normal(new_key, shape), nudged)
        weights[name] = jnp.clip(weights[name], -WEIGHT_LIMIT, WEIGHT_LIMIT) * connected[name]
        plastic[name] = jnp.clip(wiring.plastic[name] + 0.1 * amount * jax.random.normal(plastic_key, shape[:1]), 0, 1)
    speed = jnp.clip(speed + 0.2 * amount * jax.random.normal(keys[7], (CORE,)), SLOWEST, 0.0)
    return Wiring(exists, connected, speed, plastic), weights


def _new_gut(key: jax.Array, gut: jax.Array, config: WorldConfig) -> jax.Array:
    """A child's gut: nearly its parent's, or now and then any at all, since the way from one diet to the other leads
    through guts that are poor at both."""
    keys = jax.random.split(key, 3)
    near = jnp.clip(gut + 0.05 * config.mutation * jax.random.normal(keys[0]), 0, 1)
    return jnp.where(jax.random.uniform(keys[1]) < config.diet_change * config.mutation, jax.random.uniform(keys[2]), near)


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
        hue=nudge(genes.hue, 0.01) % 1.0,
    )
