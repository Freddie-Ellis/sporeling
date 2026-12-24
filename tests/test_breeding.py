"""Breeding swimmers: the shortcuts do not change how anyone swims, only learners change, and parents are chosen as described."""

import jax
import jax.numpy as jnp
import numpy as np

import sporeling.targets as targets
import sporeling.world as rules
from sporeling.breeding import LEG, ROOM, Lap, Plan, Pond, Sums, _begin, blended, choose, score_of, shares_of, swim_on, young_of
from sporeling.genes import random_genes
from sporeling.plan import grow_bodies


def test_leaving_out_what_is_not_there_changes_nothing() -> None:
    pond = Pond(4)
    n, config = pond.config.n_spores, pond.config
    genes = random_genes(jax.random.key(1), n, config)
    start = _begin(jax.random.key(2), pond.quiet, genes, grow_bodies(genes.body), genes.weights, jnp.ones(n, bool), config)
    assert len(np.unique(np.asarray(start.spores.motion.position) // ROOM, axis=0)) == n  # each has a room of its own
    lap = Lap(start, jnp.zeros((LEG + 1, n, 2)), jnp.zeros(n), jnp.zeros(()))
    short, (_, spent) = jax.jit(lambda lap: swim_on(lap, jnp.zeros(n), config))(lap)
    whole = jax.jit(lambda world: rules.advance(world, config))(start)
    assert np.allclose(short.world.spores.motion.position, whole.spores.motion.position, atol=1e-4)
    assert np.allclose(short.world.f, whole.f, atol=1e-6)
    assert (np.asarray(spent) > 0).all()


def test_parents_are_the_best_with_room_for_other_families() -> None:
    assert choose(np.array([5.0, 4.0, 3.0, 2.0, 1.0]), np.array([0, 0, 0, 1, 2]), 4, 2).tolist() == [0, 1, 3, 4]


def test_hardly_moving_does_not_pay() -> None:
    sums = Sums(*(jnp.array([each]) for each in ([40.0, 4.0], [40.0, 4.0], [1.0, 0.1])))
    assert np.allclose(score_of(sums, Plan(least=20.0)), [40.0, 8.0])
    assert np.allclose(score_of(sums, Plan(skill="fast")), [2.0, 0.2])  # cells per 100 steps, in rounds of 2,000


def test_only_what_should_evolve_mutates() -> None:
    config = Pond(4).config
    parents = random_genes(jax.random.key(1), 4, config)

    def same(one: object, other: object) -> bool:
        return all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(other), strict=True))

    for evolve, body, brain in (("both", False, False), ("body", False, True), ("brain", True, False)):
        young = young_of(jax.random.key(2), parents, config, evolve)
        assert same(young.body, parents.body) == body and same(young.gut, parents.gut) == body
        assert same(young.weights, parents.weights) == brain and same(young.wiring, parents.wiring) == brain and same(young.explore, parents.explore) == brain


def test_in_a_blend_a_half_good_all_rounder_beats_a_champion_of_one_skill() -> None:
    champion, all_rounder, better_champion, best = blended(np.array([[1.0, 0.5, 1.2, 1.0], [0.0, 0.5, 0.0, 1.0]]))
    assert champion < better_champion < all_rounder < best == 1


def test_in_a_blend_food_met_by_luck_counts_for_nothing() -> None:
    def food(way: list[float]) -> targets.Sums:
        nothing = jnp.zeros((1, len(way)))
        return targets.Sums(*(jnp.array([way]) if name == "way" else nothing for name in targets.Sums._fields))

    swum = Sums(jnp.full((1, 2), 200.0), jnp.full((1, 2), 200.0), jnp.ones((1, 2)))
    shares = shares_of({"fast": swum, "food": food([2.0, 2.0]), "food_hidden": food([2.0, 0.0])}, Plan(skill="blend", practice=0))
    assert set(shares) == {"fast", "food"}
    assert shares["food"][0] == 0 < shares["food"][1]
