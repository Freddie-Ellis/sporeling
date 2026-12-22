"""Brains: small clustered recurrent networks that learn from the energy their spore gains.

    each eye, each nose, each piece of the body -> one shared network per list --\\
    smell levels, touch, body state -> own parts ---------------------------------+-> core clusters -> action clusters
                                                                                   \\-------- (reflexes) --------^

Every eye, nose and piece runs through the network of its list, which is told where it sits and, for pieces, what it is made
of. So a body can have any number of them, and a new one works from birth. Core neurons each have their own memory speed.
The layout has a fixed amount of room, so thousands run side by side on a GPU, but which core neurons and connections exist
is part of each spore's genes (`Wiring`). Evolution changes the wiring; learning only changes the strength of connections
that exist, and genes say how readily each neuron's connections learn.

Learning is online actor-critic with eligibility traces: no replay and no shared policy, each spore uses only its own
experience. Gradients go back one decision; the state of the core is treated as an input.

Strengths are a dict of matrices, each with a mask of the connections that exist. Rows are targets, columns sources.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import N_NERVES, N_PARTS
from sporeling.config import WorldConfig
from sporeling.senses import SEEN, Tables

OTHERS: tuple[str, ...] = ("Scent", "Mouth", "Divide", "Colour", "Pattern", "Grab", "Carry", "Steer")
ACTIONS: tuple[str, ...] = (*(f"Nerve {i}" for i in range(1, N_NERVES + 1)), *OTHERS)  # pieces on one nerve are averaged
N_OUTPUTS: int = len(ACTIONS) + 1  # the last one predicts future reward
WEIGHT_LIMIT: float = 4.0
MAX_CHANGE: float = 0.05  # largest change of one connection in one decision
SLOWEST: float = -5.0  # least `log_speed`: remembers for about 150 decisions; 0 forgets at once

# ---- what each list of `Tables` holds per row ----
PIECE_IN: int = 16
EYE_IN: int = len(SEEN) + 2
NOSE_IN: int = 6
WHOLE: tuple[int, int, int] = (5, 5, 6)  # smell levels and tastes; touch and pain; body state

# ---- room in each part ----
EYE, NOSE, PIECE, LEVELS, TOUCH, INNER = 5, 4, 4, 3, 3, 4
CLUSTERS, SIZE = 4, 6
CORE: int = CLUSTERS * SIZE
CLUSTER_ACTIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (8, ("Steer",)),  # swim, which also drives the pieces
    (4, ("Mouth", "Grab", "Carry")),
    (4, ("Scent", "Colour", "Pattern")),
    (2, ("Divide",)),
)
SWIM: int = CLUSTER_ACTIONS[0][0]
ACTING: int = sum(size for size, _ in CLUSTER_ACTIONS)
FELT: int = 3 * (EYE + NOSE + PIECE) + LEVELS + TOUCH + INNER
MOTOR: int = 8
SHAPES: dict[str, tuple[int, int]] = {
    "eye": (EYE, EYE_IN + 1),
    "nose": (NOSE, NOSE_IN + 1),
    "piece": (PIECE, PIECE_IN + 1),
    "levels": (LEVELS, WHOLE[0] + 1),
    "touch": (TOUCH, WHOLE[1] + 1),
    "inner": (INNER, WHOLE[2] + 1),
    "core": (CORE, FELT + CORE + 1),
    "act": (ACTING, FELT + CORE + 1),
    "motor": (MOTOR, SWIM + PIECE_IN + 1),  # shared by all pieces
    "beat": (1, MOTOR + 3 * SWIM + 1),  # the swim cluster also speaks directly: more, more in front, more on the left
    "out": (len(OTHERS), ACTING + FELT + sum(WHOLE) + 1),  # own action cluster, and reflexes
    "value": (1, FELT + CORE + 1),
}

Parts = dict[str, jax.Array]  # one entry per name in SHAPES


class Wiring(NamedTuple):
    """Which core neurons and connections exist, and what kind of neurons they are."""

    exists: jax.Array  # bool, (CORE,)
    connected: Parts  # bool
    log_speed: jax.Array  # (CORE,) how fast each core neuron forgets, from SLOWEST to 0
    plastic: Parts  # (targets,) 0 to 1: how readily each neuron's connections learn


class Mind(NamedTuple):
    """What changes during a life."""

    weights: Parts
    trace: Parts  # credit each connection holds for recent actions
    hidden: jax.Array  # state of the core
    value: jax.Array  # last predicted future reward


def allowed(exists: jax.Array) -> Parts:
    """Connections that make sense: none to or from missing core neurons, and each action listens to its own cluster."""
    allow = {name: jnp.ones(shape, bool) for name, shape in SHAPES.items()}
    sources = jnp.concatenate([jnp.ones(FELT, bool), exists, jnp.ones(1, bool)])
    out, first = jnp.zeros(SHAPES["out"], bool).at[:, ACTING:].set(True), 0
    for size, names in CLUSTER_ACTIONS:
        out = out.at[jnp.array([OTHERS.index(name) for name in names]), first : first + size].set(True)
        first += size
    return allow | {
        "core": exists[:, None] & sources, "act": allow["act"] & sources, "value": allow["value"] & sources, "out": out,
    }  # fmt: skip


def random_wiring(key: jax.Array) -> Wiring:
    """A brain with one or two core clusters and a random share of the possible connections."""
    count_key, density_key, link_key, plastic_key, speed_key = jax.random.split(key, 5)
    exists = jnp.arange(CORE) < SIZE * jax.random.randint(count_key, (), 1, 3)
    density = jax.random.uniform(density_key, (), minval=0.1, maxval=0.5)
    connected, plastic = allowed(exists), {}
    for i, (name, shape) in enumerate(SHAPES.items()):
        share = density if name in ("core", "act", "value", "out") else 0.6
        connected[name] &= jax.random.uniform(jax.random.fold_in(link_key, i), shape) < share
        plastic[name] = jax.random.uniform(jax.random.fold_in(plastic_key, i), shape[:1])
    return Wiring(exists, connected, jax.random.uniform(speed_key, (CORE,), minval=-3.0, maxval=0.0), plastic)


def random_weights(key: jax.Array, wiring: Wiring) -> Parts:
    """Random strengths, scaled so that well-connected neurons do not start saturated."""
    return {
        name: jax.random.normal(jax.random.fold_in(key, i), links.shape) / jnp.sqrt(jnp.maximum(links.sum(1, keepdims=True), 1)) * links
        for i, (name, links) in enumerate(sorted(wiring.connected.items()))
    }


def newborn(weights: Parts) -> Mind:
    """A mind with the strengths it was born with and nothing on it."""
    return Mind(weights, jax.tree.map(jnp.zeros_like, weights), jnp.zeros(CORE), jnp.zeros(()))


def connections(wiring: Wiring) -> jax.Array:
    """How many connections each of many brains has."""
    return sum((links.sum(axis=(1, 2)) for links in wiring.connected.values()), jnp.zeros((), jnp.int32))


def think(weights: Parts, log_speed: jax.Array, hidden: jax.Array, felt: Tables) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """New state of the core, preferred effort of every piece and preferred `OTHERS` in [-1, 1], and predicted future reward."""
    one = jnp.ones(1)
    levels, touch, inner = jnp.split(felt.whole, [WHOLE[0], WHOLE[0] + WHOLE[1]])

    def each(name: str, table: jax.Array, cos: int) -> jax.Array:
        """The shared network of a list, run on every row, then added up: how much, how far in front, how far left."""
        way = table[:, cos : cos + 2]
        there = (jnp.abs(way).sum(1) > 0)[:, None]
        found = jnp.tanh(jnp.column_stack([table, jnp.ones(len(table))]) @ weights[name].T) * there
        return jnp.tanh(jnp.column_stack([jnp.ones(len(table)), way]).T @ found).reshape(-1)

    found = jnp.concatenate(
        [
            each("eye", felt.eyes, EYE_IN - 2),
            each("nose", felt.noses, NOSE_IN - 2),
            each("piece", felt.pieces, 1),
            *(jnp.tanh(weights[name] @ jnp.append(part, 1.0)) for name, part in (("levels", levels), ("touch", touch), ("inner", inner))),
        ]
    )
    speed = jnp.exp(log_speed)
    hidden = (1 - speed) * hidden + speed * jnp.tanh(weights["core"] @ jnp.concatenate([found, hidden, one]))
    known = jnp.concatenate([found, hidden, one])
    acting = jnp.tanh(weights["act"] @ known)
    # every piece hears the same order from the swim cluster and works out its own share from what and where it is
    order, n = acting[:SWIM], len(felt.pieces)
    heard = jnp.column_stack([jnp.tile(order, (n, 1)), felt.pieces, jnp.ones(n)])
    leaning = [order * way[:, None] for way in (jnp.ones(n), felt.pieces[:, 1], felt.pieces[:, 2])]
    effort = jnp.column_stack([jnp.tanh(heard @ weights["motor"].T), *leaning, jnp.ones(n)]) @ weights["beat"][0]
    others = weights["out"] @ jnp.concatenate([acting, found, felt.whole, one])
    return hidden, jnp.tanh(effort) * felt.pieces[:, 0], jnp.tanh(others), (weights["value"] @ known)[0]


def decide(
    mind: Mind,
    wiring: Wiring,
    born: Parts,
    learn_rate: jax.Array,
    explore: jax.Array,
    felt: Tables,
    reward: jax.Array,
    key: jax.Array,
    config: WorldConfig,
) -> tuple[Mind, jax.Array]:
    """Learn from the reward since the last decision, then choose the effort of every piece and `OTHERS`.

    `born` is the strengths at birth. Missing pieces neither act nor teach.
    """
    noise = explore * jax.random.normal(key, (N_PARTS + len(OTHERS),))
    real = jnp.append(felt.pieces[:, 0], jnp.ones(len(OTHERS)))

    def score(weights: Parts) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        hidden, effort, others, value = think(weights, wiring.log_speed, mind.hidden, felt)
        preferred = jnp.append(effort, others)
        action = (jax.lax.stop_gradient(preferred) + noise) * real
        log_probability = -0.5 * jnp.sum(((action - preferred) / explore) ** 2)
        return log_probability + value, (hidden, action, value)

    gradient, (hidden, action, value) = jax.grad(score, has_aux=True)(mind.weights)
    surprise = reward + config.discount * value - mind.value

    def learn(weights: jax.Array, instinct: jax.Array, trace: jax.Array, plastic: jax.Array) -> jax.Array:
        rate = (learn_rate * plastic)[:, None]
        change = jnp.clip(rate * surprise * trace, -MAX_CHANGE, MAX_CHANGE)
        back = rate * config.forget * (instinct - weights)  # what is not kept up fades into instinct, not into nothing
        return jnp.clip(weights + back + change, -WEIGHT_LIMIT, WEIGHT_LIMIT)

    weights = jax.tree.map(learn, mind.weights, born, mind.trace, wiring.plastic)
    fade = config.discount * config.trace_decay
    trace = jax.tree.map(lambda old, new, links: fade * old + new * links, mind.trace, gradient, wiring.connected)
    return Mind(weights, trace, hidden, value), jnp.clip(action, -1, 1)
