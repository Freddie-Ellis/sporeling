"""Spores touching each other."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sporeling.body import N_NERVES, N_PARTS, Body, Load, Motion, Push, cross, pose, push_at
from sporeling.config import WorldConfig
from sporeling.contact import against, bite_and_stab, find_near, hold_on, limbs_apart, push_apart
from sporeling.plan import grow_bodies, random_recipes


def pair(gap: float, radii: tuple[float, float] = (1.0, 1.0)) -> tuple[Body, Motion, WorldConfig]:
    """Spore 0 faces spore 1 across the edge of the box."""
    none, still = jnp.zeros((2, N_PARTS)), jnp.zeros((2, N_NERVES))
    body = grow_bodies(random_recipes(jax.random.key(0), 2, WorldConfig()))._replace(
        radius=jnp.array(radii), length=jnp.ones(2), size=none, width=none, hard=none, muscle=none, glue=none, soak=none, fat=none, steer=none, place=none, lean=none, parent=none.astype(int) - 1, jaw=jnp.ones(2), armour=jnp.zeros(2)
    )
    position = jnp.array([[31.0, 8.0], [(31.0 + gap) % 32, 8.0]])
    return body, Motion(position, jnp.zeros((2, 2)), jnp.zeros(2), jnp.zeros(2), still, still, jnp.zeros(2), none, none), WorldConfig(regions_x=1, regions_y=1, nx=32, ny=32).model_copy(update={"n_spores": 2})


def bitten(bite: float, gap: float = 2.2, radii: tuple[float, float] = (1.0, 1.0), awake: tuple[bool, bool] = (True, True)) -> np.ndarray:
    """New wounds, in full bites, when spore 0 bites this hard."""
    body, motion, config = pair(gap, radii)
    near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
    touch, _ = bite_and_stab(body, motion, jnp.array(awake), jnp.array([bite, 0.0]), near, config)
    return np.asarray(touch.torn) / (config.bite_tear * config.bite_strength * config.steps_per_decision)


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
    force, torque = push_apart(body, motion.position, motion.heading, find_near(motion.position, jnp.ones(2, dtype=bool), config), config)
    np.testing.assert_allclose(force, [[-0.5 * config.stiffness, 0], [0.5 * config.stiffness, 0]], atol=1e-6)
    np.testing.assert_allclose(torque, 0, atol=1e-6)  # round trunks have no side to be pushed on


def whole(load: Load, on_trunks: Push, places: jax.Array) -> Push:
    """Everything that contact does to each spore."""
    own = push_at(load.force, places)
    return Push(own.force + on_trunks.force, own.torque + on_trunks.torque)


def test_touching_can_turn_spores_but_creates_no_motion_or_spin() -> None:
    """Random pairs with limbs, close together: whatever one gets the other loses, turning about any fixed point included."""
    config = pair(1.0)[2].model_copy(update={"stick_strength": 0.05, "limb_push": 0.02})
    turns = {"trunks": 0.0, "limbs": 0.0, "glue": 0.0}
    for seed in range(8):
        keys = jax.random.split(jax.random.key(seed), 3)
        body = grow_bodies(random_recipes(keys[0], 2, WorldConfig()))._replace(radius=jnp.array([1.6, 1.2]), length=jnp.array([2.5, 1.8]))
        position = 16 + 2.0 * jax.random.uniform(keys[1], (2, 2))
        motion = pair(1.0)[1]._replace(position=position, heading=6.28 * jax.random.uniform(keys[2], (2,)))
        near, limbs = find_near(position, jnp.ones(2, dtype=bool), config), pose(body, motion, config)
        both = jnp.concatenate([limbs.middle, limbs.tip], axis=1)
        held = jnp.full((2, N_PARTS), -1).at[0, 0].set(1)
        glue = hold_on(body, position, motion.heading, limbs.tip, held, jnp.zeros((2, N_PARTS)).at[0, 0].set(1.0), config)
        pushes = {
            "trunks": push_apart(body, position, motion.heading, near, config),
            "limbs": whole(*limbs_apart(body, position, motion.heading, limbs, near, config), both),
            "glue": whole(*glue, both),
        }
        for name, push in pushes.items():
            np.testing.assert_allclose(push.force.sum(axis=0), 0, atol=1e-5)
            np.testing.assert_allclose((push.torque + cross(position, push.force)).sum(), 0, atol=2e-4)
            turns[name] = max(turns[name], float(jnp.abs(push.torque).max()))
    assert min(turns.values()) > 1e-3, turns


def test_a_bite_wounds() -> None:
    np.testing.assert_allclose(bitten(1.0), [0, 1.0], rtol=1e-4)
    np.testing.assert_allclose(bitten(1.0, gap=4.0), 0)  # out of reach
    assert bitten(1.0, radii=(1.4, 0.7), gap=2.2)[1] == pytest.approx(1.4**2, rel=1e-4)  # a big one bites harder


def test_resting_spores_are_wounded_deeper() -> None:
    np.testing.assert_allclose(bitten(1.0, awake=(True, False)), [0, WorldConfig().rest_tear], rtol=1e-4)


def stab(armour: float = 0.0, speed: float = 0.0, sharp: float = 1.0, radius: float = 1.0) -> np.ndarray:
    """New wounds when spore 0 has a spike reaching spore 1, whose trunk is a cell away."""
    body, motion, config = pair(2.0 + radius, (radius, 1.0))
    body = body._replace(
        size=body.size.at[0, 0].set(1.5), hard=body.hard.at[0, 0].set(sharp), armour=jnp.array([0.0, armour])
    )
    motion = motion._replace(velocity=motion.velocity.at[0, 0].set(speed))
    near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
    touch, _ = bite_and_stab(body, motion, jnp.ones(2, dtype=bool), jnp.zeros(2), near, config)
    return np.asarray(touch.torn)


def test_spikes_leave_wounds_at_a_distance() -> None:
    torn = stab()
    assert torn[0] == 0 and torn[1] > 0
    np.testing.assert_allclose(stab(armour=0.5)[1], torn[1] / 2, rtol=1e-4)
    assert stab(speed=0.04)[1] > 4 * torn[1]  # a charge does far more
    np.testing.assert_allclose(stab(radius=1.5)[1], 1.5**2 * torn[1], rtol=1e-4)  # so does a bigger body behind it


def test_a_charging_spike_hurts_more_than_the_strongest_ordinary_bite() -> None:
    config = pair(3.0)[2]
    assert stab(speed=0.04)[1] > 3 * config.bite_strength * config.steps_per_decision


def limb(gap: float, **tissue: float) -> tuple[Body, Motion, WorldConfig]:
    """The same pair, where spore 0 has one limb of 1 cell straight ahead of it."""
    body, motion, config = pair(gap)
    given = {name: getattr(body, name).at[0, 0].set(value) for name, value in ({"size": 1.0, "width": 0.5} | tissue).items()}
    return body._replace(**given), motion, config


def test_glue_pulls_both_together_equally_once_a_gap_opens() -> None:
    for gap, want in ((3.5, 0.5), (2.9, 0.0)):  # its tip is 2 cells ahead, and the other's edge half a cell further on, or behind the tip
        body, motion, config = limb(gap, glue=1.0)
        config = config.model_copy(update={"stick_strength": 0.05})
        tips = pose(body, motion, config).tip
        none = jnp.full((2, N_PARTS), -1)
        load, held = hold_on(body, motion.position, motion.heading, tips, none.at[0, 0].set(1), jnp.zeros((2, N_PARTS)).at[0, 0].set(1.0), config)
        np.testing.assert_allclose(load.force.sum(axis=1) + held.force, [[0.05 * want, 0], [-0.05 * want, 0]], atol=1e-5)


def test_a_tip_knows_what_it_touches_and_only_glue_keeps_hold() -> None:
    nobody, all_alive = jnp.zeros((2, N_PARTS), dtype=bool), jnp.ones(2, dtype=bool)

    def touched(gap: float, before: int, sticking: bool, rock: bool = False) -> int:
        body, motion, config = limb(gap, glue=1.0)
        near = find_near(motion.position, all_alive, config)
        tips = motion.position[:, None] + pose(body, motion, config).tip
        was = jnp.full((2, N_PARTS), -1).at[0, 0].set(before)
        on = against(body, motion, tips, nobody | rock, near, was, nobody.at[0, 0].set(sticking), all_alive, config)
        assert (np.asarray(on)[0, 1:] == -1).all()  # parts that are not there touch nothing
        return int(on[0, 0])

    assert touched(2.9, -1, False) == 1  # inside the other's trunk
    assert touched(3.5, -1, True) == -1 == touched(3.5, 1, False)
    assert touched(3.5, 1, True) == 1  # it held on while the gap opened
    assert touched(5.5, 1, True) == -1  # but not this far
    assert touched(3.5, -1, False, rock=True) == 2  # rock, which has the number of spores


def test_limbs_push_equally_and_sharp_ones_slide_in() -> None:
    for hard, pushes in ((0.0, True), (1.0, False)):
        body, motion, config = limb(2.5, hard=hard, width=0.0)
        config = config.model_copy(update={"limb_push": 0.02})
        near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
        load, on_trunks = limbs_apart(body, motion.position, motion.heading, pose(body, motion, config), near, config)
        push = np.asarray(load.force.sum(axis=1) + on_trunks.force)
        np.testing.assert_allclose(push[0], -push[1], atol=1e-6)
        assert (push[0, 0] < -1e-3) == pushes


def test_a_mouth_bites_the_limb_in_its_way_only_if_limbs_can_be_lost() -> None:
    body, motion, config = limb(3.2)
    motion = motion._replace(heading=jnp.array([0.0, jnp.pi]))  # face to face, with the limb between them
    near = find_near(motion.position, jnp.ones(2, dtype=bool), config)
    for sever, on_limb in ((0.0, False), (0.05, True)):
        touch, torn = bite_and_stab(body, motion, jnp.ones(2, dtype=bool), jnp.array([0.0, 1.0]), near, config.model_copy(update={"sever": sever}))
        assert (float(torn[0, 0]) > 0) == on_limb and float(touch.torn.sum()) == 0
