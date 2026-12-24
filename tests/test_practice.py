"""The five practice experiments set out what they say, and only a spore that learns takes anything with it to the next round."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sporeling.genes import random_genes
from sporeling.practice import WORLD, Usual, begin, drill_named, quiet_world, run_rounds, seen_from
from sporeling.world import World

NEW = Usual(jnp.zeros(()), jnp.zeros(()))


@pytest.fixture(scope="module")
def quiet() -> World:
    """Still water with one random spore, so that the test needs no saved run."""
    return quiet_world(random_genes(jax.random.key(3), 1, WORLD))


def test_targets_appear_where_the_drill_says(quiet: World) -> None:
    for name, field, near, far, aside in (("turn to a target", "carcass", 6, 6, 1.0), ("find food", "food", 9, 13, 0.0), ("eat a carcass", "carcass", 6, 9, 0.0)):
        for seed in range(5):
            now = begin(jax.random.key(seed), quiet, quiet.spores.genes.weights, drill_named(name), NEW)
            placed = np.asarray(getattr(now.world, field))
            row, column = np.unravel_index(placed.argmax(), placed.shape)
            assert (column, row) == tuple(np.asarray(now.target).astype(int) % [WORLD.nx, WORLD.ny])
            away = np.linalg.norm(np.asarray(now.target - now.world.spores.motion.position[0]))
            assert near - 1 < away < far + 1  # it sits on a whole cell
            assert seen_from(now.world, now.target)[1] > aside - 0.15
    swimming = begin(jax.random.key(0), quiet, quiet.spores.genes.weights, drill_named("swim fast"), NEW).world
    assert not any(np.asarray(getattr(swimming, field)).any() for field in ("food", "smell", "carcass", "rot"))


def test_only_a_learner_changes_and_its_twin_starts_the_same(quiet: World) -> None:
    born = jax.tree.map(lambda leaf: jnp.repeat(leaf[:1], 2, axis=0), quiet.spores.genes.weights)
    keys = jnp.tile(jax.random.split(jax.random.key(1), 1), 2)
    learnt, sums = run_rounds(keys, quiet, born, jnp.array([0.01, 0.0]), drill_named("find food"), 2)
    assert all(np.array_equal(new[1], old[1]) for new, old in zip(learnt, born, strict=True))
    assert any(not np.array_equal(new[0], old[0]) for new, old in zip(learnt, born, strict=True))
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves((learnt, sums)))
    assert (np.asarray(sums.spent) > 0).all()
