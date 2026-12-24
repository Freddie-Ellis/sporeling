"""The drill for pace: food comes and goes as said, energy only drains until something is eaten, and hiding food hides nothing else."""

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.genes import random_genes
from sporeling.life import present_body, reserve
from sporeling.pacing import FAR, NEAR, SPELL, SPELLS, START, STAYS, WATER, Rooms, begin, food_patch, go_on, spell
from sporeling.plan import grow_bodies


def test_every_round_has_near_and_far_food_that_fits_in_its_spell() -> None:
    keys = jax.random.split(jax.random.key(0), 200)
    when, _, cells, far = (np.asarray(each) for each in jax.vmap(lambda key: jax.vmap(lambda i: spell(key, i))(jnp.arange(SPELLS)))(keys))
    assert when.min() >= 1 and when.max() + STAYS <= SPELL
    assert (far.sum(axis=1) == SPELLS // 2).all()
    assert (cells[far] >= FAR[0]).all() and (cells[far] <= FAR[1]).all() and (cells[~far] >= NEAR[0]).all() and (cells[~far] <= NEAR[1]).all()


def test_food_comes_and_goes_and_energy_is_not_topped_up() -> None:
    """A spore that never reaches the food gets poorer all the time. With food hidden, the same patch is there without its smell."""
    genes = random_genes(jax.random.key(3), 1, WATER)._replace(learn_rate=jnp.zeros(1))
    first, patch = begin(jax.random.key(1), Rooms().quiet, genes, grow_bodies(genes.body)), food_patch()
    full = float(reserve(present_body(first.world.spores, WATER), WATER)[0])
    assert np.isclose(float(first.world.spores.energy[0]), START * full)
    when = int(spell(first.key, jnp.array(0))[0])

    def play(hidden: bool) -> list[tuple[float, float, float]]:
        trip, seen, onward = first, [], jax.jit(lambda trip: go_on(trip, patch, hidden))
        for _ in range(when + STAYS):
            trip = onward(trip)
            seen.append((float(trip.world.food.sum()), float(trip.world.smell.max()), float(trip.world.spores.energy[0])))
        assert float(trip.sums.meals) == 0
        assert np.isclose(float(trip.sums.none.time + trip.sums.food.time), when + STAYS)
        return seen

    shown, hidden = np.array(play(False)), np.array(play(True))
    for seen in (shown, hidden):
        assert (seen[: when - 1, 0] == 0).all() and (seen[when - 1 : -1, 0] > 10).all() and seen[-1, 0] == 0
        assert (np.diff(seen[: when - 1, 2]) < 0).all()
    assert shown[when, 1] > 0 and (hidden[:, 1] == 0).all()
