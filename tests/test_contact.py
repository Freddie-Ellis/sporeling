"""Spores touching each other."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sporeling.body import N_NERVES, N_PARTS, Body, Motion
from sporeling.config import WorldConfig
from sporeling.contact import find_near, hold_on, push_apart, trade_energy
from sporeling.plan import grow_bodies, random_recipes


def pair(gap: float, radii: tuple[float, float] = (1.0, 1.0)) -> tuple[Body, Motion, WorldConfig]:
    """Spore 0 faces spore 1 across the edge of the box."""
    none, still = jnp.zeros((2, N_PARTS)), jnp.zeros((2, N_NERVES))
    body = grow_bodies(random_recipes(jax.random.key(0), 2, WorldConfig()))._replace(
        radius=jnp.array(radii), length=jnp.ones(2), size=none, width=none, hard=none, muscle=none, steer=none, place=none, lean=none, parent=none.astype(int) - 1, jaw=jnp.ones(2), armour=jnp.zeros(2)
    )
    position = jnp.array([[31.0, 8.0], [(31.0 + gap) % 32, 8.0]])
    return body, Motion(position, jnp.zeros((2, 2)), jnp.zeros(2), jnp.zeros(2), still, still, jnp.zeros(2)), WorldConfig(regions_x=1, regions_y=1, nx=32, ny=32).model_copy(update={"n_spores": 2})


def trade(mouth: float, gap: float = 2.2, radii: tuple[float, float] = (1.0, 1.0), **state: list) -> tuple[np.ndarray, np.ndarray]:
    """Energy changes, in full gifts, and new wounds, in full bites."""
    body, motion, config = pair(gap, radii)
    energy, awake = jnp.array(state.get("energy", [0.5, 0.5])), jnp.array(state.get("awake", [True, True]))
    near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
    change, touch = trade_energy(body, motion, energy, awake, jnp.array([mouth, 0.0]), near, config)
    unit = config.bite_strength * config.steps_per_decision
    return np.asarray(change) / unit, np.asarray(touch.torn) / (config.bite_tear * unit)


def test_near_matches_a_full_search() -> None:
    config = WorldConfig(regions_x=1, regions_y=1, nx=64, ny=48, n_spores=120)
    position = jax.random.uniform(jax.random.key(0), (120, 2)) * jnp.array([64.0, 48.0])
    near = find_near(position, jnp.ones(120, dtype=bool), config)
    box = np.array([64, 48])
    gap = (np.asarray(position)[:, None] - np.asarray(position)[None] + box / 2) % box - box / 2
    distance = np.linalg.norm(gap, axis=-1)
    for i in range(120):
        want = {j for j in range(120) if j != i and distance[i, j] < 4.0}
        assert want <= set(np.asarray(near.index[i])[np.asarray(near.real[i])].tolist())


def test_empty_places_are_never_neighbours() -> None:
    _, motion, config = pair(1.5)
    assert not find_near(motion.position, jnp.array([True, False]), config).real.any()


def test_overlapping_spores_push_apart_equally() -> None:
    body, motion, config = pair(1.5)
    force = push_apart(body, motion.position, motion.heading, find_near(motion.position, jnp.ones(2, dtype=bool), config), config)
    np.testing.assert_allclose(force, [[-0.5 * config.stiffness, 0], [0.5 * config.stiffness, 0]], atol=1e-6)


def test_a_bite_wounds_and_takes_no_energy() -> None:
    change, torn = trade(1.0)
    np.testing.assert_allclose(change, 0)
    np.testing.assert_allclose(torn, [0, 1.0], rtol=1e-4)
    np.testing.assert_allclose(trade(1.0, gap=4.0)[1], 0)  # out of reach
    assert trade(1.0, radii=(1.4, 0.7), gap=2.2)[1][1] == pytest.approx(1.4**2, rel=1e-4)  # a big one bites harder
    np.testing.assert_allclose(trade(1.0, energy=[0.5, 0.0])[1], [0, 1.0], rtol=1e-4)  # a starved victim is no safer


def test_resting_spores_can_be_wounded_or_fed() -> None:
    np.testing.assert_allclose(trade(1.0, awake=[True, False])[1], [0, 1.0], rtol=1e-4)
    np.testing.assert_allclose(trade(-1.0, awake=[True, False])[0], [-1.0, 1.0], rtol=1e-4)
    np.testing.assert_allclose(trade(-1.0, energy=[0.0008, 0.5])[0], [-0.2, 0.2], rtol=1e-3)  # nobody gives more than they have


def stab(armour: float = 0.0, speed: float = 0.0, sharp: float = 1.0, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Energy changes and new wounds when spore 0 has a spike reaching spore 1, whose trunk is a cell away."""
    body, motion, config = pair(2.0 + radius, (radius, 1.0))
    body = body._replace(
        size=body.size.at[0, 0].set(1.5), hard=body.hard.at[0, 0].set(sharp), armour=jnp.array([0.0, armour])
    )
    motion = motion._replace(velocity=motion.velocity.at[0, 0].set(speed))
    near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
    change, touch = trade_energy(body, motion, jnp.full(2, 0.5), jnp.ones(2, dtype=bool), jnp.zeros(2), near, config)
    return np.asarray(change), np.asarray(touch.torn)


def test_spikes_leave_wounds_at_a_distance() -> None:
    change, torn = stab()
    np.testing.assert_allclose(change, 0)  # a stab takes nothing at once
    assert torn[0] == 0 and torn[1] > 0
    np.testing.assert_allclose(stab(armour=0.5)[1][1], torn[1] / 2, rtol=1e-4)
    assert stab(speed=0.04)[1][1] > 4 * torn[1]  # a charge does far more
    np.testing.assert_allclose(stab(radius=1.5)[1][1], 1.5**2 * torn[1], rtol=1e-4)  # so does a bigger body behind it


def test_a_charging_spike_hurts_more_than_the_strongest_ordinary_bite() -> None:
    config = pair(3.0)[2]
    assert stab(speed=0.04)[1][1] > 3 * config.bite_strength * config.steps_per_decision


def test_a_grab_pulls_both_together_equally_once_they_part() -> None:
    body, motion, config = pair(3.0)
    target, grip = jnp.array([1, 0]), jnp.array([1.0, 0.0])
    pull = hold_on(body, motion.position, motion.heading, target, grip, config)
    np.testing.assert_allclose(pull, [[config.grab_strength, 0], [-config.grab_strength, 0]], atol=1e-5)
    body, motion, _ = pair(1.9)
    np.testing.assert_allclose(hold_on(body, motion.position, motion.heading, target, grip, config), 0, atol=1e-6)
