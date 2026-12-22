"""Learning on a task with a known answer."""

import jax
import jax.numpy as jnp

from sporeling.body import N_EYES, N_PARTS, N_SENSORS
from sporeling.brain import CORE, EYE_IN, NOSE_IN, OTHERS, PIECE_IN, SLOWEST, WHOLE, Parts, decide, newborn, random_weights, random_wiring, think
from sporeling.config import WorldConfig
from sporeling.senses import Tables

BITE: int = OTHERS.index("Bite")


def feeling(first: jax.Array) -> Tables:
    """A spore without eyes, noses or limbs that only senses the first of its smell levels."""
    whole = jnp.zeros(sum(WHOLE)).at[0].set(first)
    return Tables(pieces=jnp.zeros((N_PARTS, PIECE_IN)), eyes=jnp.zeros((N_EYES, EYE_IN)), noses=jnp.zeros((N_SENSORS, NOSE_IN)), whole=whole)


def test_learns_when_to_bite_from_reward_alone() -> None:
    """Reward for biting with the sign of the first sense; every brain has different random wiring."""
    config = WorldConfig(discount=0.0)

    def life(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        wiring_key, birth_key, run_key = jax.random.split(key, 3)
        wiring = random_wiring(wiring_key)
        born = random_weights(birth_key, wiring)

        def score(weights: Parts[jax.Array]) -> jax.Array:
            bites = [think(weights, wiring.log_speed, jnp.zeros(CORE), feeling(jnp.array(s)))[2][BITE] for s in (1.0, -1.0)]
            return (bites[0] - bites[1]) / 2

        def one(state: tuple, key: jax.Array) -> tuple[tuple, None]:
            mind, reward = state
            sense_key, act_key = jax.random.split(key)
            sign = jax.random.rademacher(sense_key, (), dtype=jnp.float32)
            mind, action = decide(mind, wiring, born, jnp.array(3e-3), jnp.array(0.3), feeling(sign), reward, act_key, config)
            return (mind, sign * action[N_PARTS + BITE]), None

        (end, _), _ = jax.lax.scan(one, (newborn(born), jnp.zeros(())), jax.random.split(run_key, 5000))
        return score(born), score(end.weights)

    before, after = jax.vmap(life)(jax.random.split(jax.random.key(0), 64))
    assert float(after.mean()) > float(before.mean()) + 0.3


def test_what_is_learnt_and_not_kept_up_fades_back_to_instinct() -> None:
    config = WorldConfig(forget=10.0)
    wiring = random_wiring(jax.random.key(0))
    wiring = wiring._replace(plastic=jax.tree.map(jnp.ones_like, wiring.plastic))
    born = random_weights(jax.random.key(1), wiring)
    mind = newborn(jax.tree.map(lambda strength, links: strength + 0.5 * links, born, wiring.connected))
    for key in jax.random.split(jax.random.key(2), 300):  # nothing happens that could teach it anything
        still = mind._replace(trace=jax.tree.map(jnp.zeros_like, mind.trace))
        mind, _ = decide(still, wiring, born, jnp.array(3e-3), jnp.array(0.3), feeling(jnp.zeros(())), jnp.zeros(()), key, config)
    assert max(float(jnp.abs(now - first).max()) for now, first in zip(mind.weights, born, strict=True)) < 0.01


def test_a_slow_core_neuron_remembers() -> None:
    wiring = random_wiring(jax.random.key(0))
    silent = jax.tree.map(jnp.zeros_like, random_weights(jax.random.key(1), wiring))
    for log_speed, kept in ((SLOWEST, 0.99), (0.0, 0.0)):
        hidden, *_ = think(silent, jnp.full(CORE, log_speed), jnp.ones(CORE), feeling(jnp.zeros(())))
        assert abs(float(hidden[0]) - kept) < 0.01
