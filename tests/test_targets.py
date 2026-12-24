"""Breeding for skills with a target: ignoring the target earns nothing for turning, and only what was achieved counts."""

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.genes import random_genes
from sporeling.plan import grow_bodies
from sporeling.targets import ALONE, REACHED, UNSEEN, Rooms, Sums, _share, begin, score_of

GENES = random_genes(jax.random.key(3), 1, ALONE)
BODY = grow_bodies(GENES.body)


def test_whatever_ignores_the_target_scores_nothing_for_turning() -> None:
    """Also swimmers, forwards and backwards: a target that stays behind is soon in front of one swimming backwards."""
    many = random_genes(jax.random.key(4), 6, ALONE)
    many = many._replace(explore=jnp.full(6, 1e-3))
    body = grow_bodies(many.body)
    blind = Rooms("turn", hidden=True).rounds(jax.random.key(5), many, body, 1)
    assert np.asarray(blind.travelled).max() > 10
    assert np.abs(np.asarray(blind.aim)).max() < 0.1
    trip = begin(jax.random.key(1), Rooms("turn").quiet, GENES, BODY, "turn", False, ALONE)
    assert np.isclose(float(jnp.linalg.norm(trip.target - trip.world.spores.motion.position[0])), 6, atol=0.8)


def test_targets_are_set_out_as_said_and_can_be_hidden() -> None:
    for skill, field, smell, near, far in (("food", "food", "smell", 9, 13), ("carcass", "carcass", "rot", 6, 9)):
        trip = begin(jax.random.key(2), Rooms(skill).quiet, GENES, BODY, skill, False, ALONE)
        away = float(jnp.linalg.norm(trip.target - trip.world.spores.motion.position[0]))
        assert near - 1 < away < far + 1
        placed = np.asarray(getattr(trip.world, field))
        row, column = np.unravel_index(placed.argmax(), placed.shape)
        assert (column, row) == tuple(np.asarray(trip.target).astype(int) % ALONE.nx)
        assert np.asarray(getattr(trip.world, smell)).max() > 0
        blind = begin(jax.random.key(2), Rooms(skill, True).quiet, GENES, BODY, skill, True, UNSEEN)
        assert np.array_equal(blind.target, trip.target)
        assert not np.asarray(getattr(blind.world, smell)).any()


def test_wobbling_earns_no_more_than_the_closest_it_came() -> None:
    closest = np.minimum.accumulate(np.array([10.0, 9.0, 10.0, 9.0, 10.0, 9.0]))
    shares = np.asarray(_share(jnp.array(closest), jnp.array(10.0)))
    assert np.isclose(shares[-1], 1 / (10 - REACHED)) and np.isclose(np.diff(shares).sum(), shares[-1])
    sums = Sums(*[jnp.ones((2, 1))] * len(Sums._fields))
    assert np.allclose([score_of(sums, skill)[0] for skill in ("turn", "food", "carcass")], [1, 1, 1.1])
