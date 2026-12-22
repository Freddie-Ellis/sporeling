"""The low-level ingredients of `docs/ingredients.md`, each checked with its rule switched on. Glue and pushing limbs are in `test_contact`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sporeling.body import N_PARTS, mass
from sporeling.brain import OTHERS, allowed
from sporeling.config import WorldConfig
from sporeling.founding import next_founders
from sporeling.genes import mix, random_genes
from sporeling.life import full_grown, limb_matter, lose_limbs, present_body, remember, reproduce, reserve
from sporeling.world import World, _build, _eat, advance, create, skin, summer

ON = WorldConfig(
    regions_x=1, regions_y=1, nx=64, ny=48, n_spores=16, start_spores=6, start_energy=0.8, start_growth=1.0, rocks=0, current=0.0,
    trickle=0.1, child_least=0.1, child_most=0.9, birth_energy=0.3, birth_growth=0.4, useful_waste=1.0, dark_growth=3e-3, fake_smell=0.005,
    harm=1.5e-3, season=0.5, slowest=0.15, mix=1.0, build_rate=2e-4, sever=0.05,
)  # fmt: skip
STILL = jnp.zeros((ON.n_spores, N_PARTS + 1))
ONE = jnp.ones(ON.n_spores)
STEP = jax.jit(lambda world: advance(world, ON))


def matter(world: World) -> float:
    return float((world.food + world.dark_food + world.waste + world.nutrients + world.built + world.carcass).sum() + world.spores.flesh.sum())


def with_body(world: World, **parts: jax.Array) -> World:
    """The same spores, full-grown, with some of their body replaced."""
    spores = world.spores._replace(body=world.spores.body._replace(**parts))
    return world._replace(spores=spores._replace(flesh=full_grown(spores, ON) * spores.alive))


def leaning(world: World, name: str, way: float) -> World:
    """The same spores with a strong reflex for or against one action, limbs that rest, no wish to divide, and hardly any random variation."""
    genes, mind = world.spores.genes, world.spores.mind
    weights = jax.tree.map(jnp.zeros_like, mind.weights)
    weights = weights._replace(out=weights.out.at[:, OTHERS.index("Divide"), -1].set(-4.0).at[:, OTHERS.index(name), -1].set(4 * way))
    return world._replace(spores=world.spores._replace(genes=genes._replace(explore=0 * genes.explore + 1e-2), mind=mind._replace(weights=weights)))


def test_water_that_passes_brings_food_and_armour_keeps_it_out() -> None:
    world = create(jax.random.key(0), ON)
    still, slow, fast = (np.asarray(skin(world, STILL + speed, ON)[1][:6]) for speed in (0.0, 0.02, 2.0))
    np.testing.assert_allclose(still[:, :7].sum(axis=1) / fast[:, :7].sum(axis=1), 0.1 / 0.991, rtol=1e-3)
    np.testing.assert_allclose(slow[:, :7].sum(axis=1) / fast[:, :7].sum(axis=1), 0.55 / 0.991, rtol=1e-3)  # it levels off
    body = world.spores.body
    bare, clad = (with_body(world, armour=0 * body.armour + a) for a in (0.0, 0.5))
    trunks = [np.asarray(skin(w, STILL + 2.0, ON)[1][:6, :7].sum(axis=1)) for w in (bare, clad)]
    np.testing.assert_allclose(trunks[1], trunks[0] / 2, rtol=1e-5)
    nets = [np.asarray(skin(with_body(world, soak=0 * body.soak + a), STILL + 2.0, ON)[1][:6, 7:]) for a in (0.0, 1.0)]
    assert nets[0].sum() == 0 and nets[1].sum() > 0


def test_a_stronger_wish_to_divide_gives_the_child_more() -> None:
    world = create(jax.random.key(0), ON)
    before = world.spores
    for wish, part in ((1e-6, 0.1), (0.5, 0.5), (1.0, 0.9)):
        after, tally = reproduce(jax.random.key(1), before, world.tally, wish * ONE, jnp.arange(ON.n_spores), ON)
        assert int(tally.births) == 6
        np.testing.assert_allclose(after.energy[:6], (1 - part) * before.energy[:6], rtol=1e-4)
        np.testing.assert_allclose(after.flesh[:6], (1 - part) * before.flesh[:6], rtol=1e-4)
        assert float(after.flesh.sum()) == pytest.approx(float(before.flesh.sum()), rel=1e-5)


def test_light_food_leaves_waste_and_dark_food_leaves_nutrients() -> None:
    world = create(jax.random.key(0), ON)
    grown = world._replace(spores=world.spores._replace(energy=0 * world.spores.energy))
    for name, other in (("food", "dark_food"), ("dark_food", "food")):
        fed = grown._replace(**{name: jnp.ones_like(world.food), other: jnp.zeros_like(world.food)})
        after, meal = _eat(fed, STILL + 1.0, ONE, 0 * ONE, ON)
        got = float((meal.light if name == "food" else meal.dark).sum())
        assert got > 0
        assert float((after.waste - fed.waste).sum()) == pytest.approx(got if name == "food" else 0.0, abs=1e-3)
        assert float((after.nutrients - fed.nutrients).sum()) == pytest.approx(0.0 if name == "food" else got, abs=1e-3 + 1e-4 * got)
        assert matter(after) == pytest.approx(matter(fed), rel=1e-5)


def test_dark_food_grows_from_waste_only_in_deep_dark_water() -> None:
    world = create(jax.random.key(0), ON)
    half = world.nutrients / 2
    start = world._replace(nutrients=half, waste=half, spores=world.spores._replace(alive=0 * ONE > 0, awake=0 * ONE > 0, flesh=0 * ONE, energy=0 * ONE))
    end = start
    for _ in range(20):
        end = STEP(end)
    assert float(end.dark_food.sum()) > 1 and matter(end) == pytest.approx(matter(start), rel=1e-4)
    deep, lit = np.asarray(world.depth) > 0.8, np.asarray(world.light) > 0.3
    dark_food = np.asarray(end.dark_food)
    assert dark_food[deep & ~lit].mean() > 20 * dark_food[np.asarray(world.depth) < 0.4].mean()


def test_thick_scent_harms_those_without_tolerance() -> None:
    world = create(jax.random.key(0), ON)
    world = world._replace(scent=jnp.full_like(world.scent, 1.0), spores=world.spores._replace(genes=world.spores.genes._replace(tolerance=jnp.arange(16) % 2.0)))
    wound = np.asarray(STEP(leaning(world, "Bite", -1.0)).spores.wound[:6])
    assert (wound[::2] > 0).all()
    np.testing.assert_allclose(wound[1::2], 0, atol=1e-7)


def test_the_year_brings_less_light() -> None:
    light = [float(summer(jnp.array(step), ON)) for step in (0, ON.year // 4, ON.year // 2, ON.year)]
    np.testing.assert_allclose(light, [1.0, 0.75, 0.5, 1.0], atol=1e-5)


def test_slowing_down_saves_upkeep() -> None:
    world = create(jax.random.key(0), ON)
    world = world._replace(food=0 * world.food, spores=world.spores._replace(tired=0 * ONE, mind=world.spores.mind))
    lost = [np.asarray(world.spores.energy - STEP(leaning(world, "Slow", way)).spores.energy)[:6] for way in (-1.0, 1.0)]
    np.testing.assert_allclose(lost[1] / lost[0], ON.slowest, atol=0.03)


def test_genes_of_a_child_come_from_both_and_fit_together() -> None:
    genes = random_genes(jax.random.key(0), 2, ON)
    one, other = (jax.tree.map(lambda leaf: leaf[i], genes) for i in range(2))
    keys = jax.random.split(jax.random.key(1), 200)
    many = jax.vmap(lambda key: mix(key, one, other, ON))(keys)
    from_other = np.asarray(many.hue == other.hue)
    assert ((np.asarray(many.hue) == np.asarray(one.hue)) | from_other).all() and 0.35 < from_other.mean() < 0.65
    assert 0.1 < (from_other & np.asarray(many.explore == one.explore)).mean() < 0.4  # each trait on its own
    allow = jax.vmap(allowed)(many.wiring.exists)
    for links, may, strength in zip(many.wiring.connected, allow, many.weights, strict=True):
        assert not np.asarray(links & ~may).any()  # no connections to neurons that are not there
        assert np.isfinite(np.asarray(strength)).all()
    alone = mix(keys[0], one, other, ON.model_copy(update={"mix": 0.0}))
    jax.tree.map(np.testing.assert_array_equal, alone, one)


def test_building_uses_up_the_body_and_can_be_eaten() -> None:
    assert ON.energy_per_built < ON.growth_energy  # or eating what it built would pay
    start = end = create(jax.random.key(0), ON)
    build = jax.jit(lambda world: _build(world, ONE, ON))
    for _ in range(2000):
        end = build(end)
    assert float(end.built.sum()) > 0.1 and matter(end) == pytest.approx(matter(start), rel=1e-4)
    np.testing.assert_allclose(end.spores.flesh[:6], ON.build_least * full_grown(end.spores, ON)[:6], rtol=1e-3)  # it stops in time
    hungry = end._replace(built=jnp.ones_like(end.built), spores=end.spores._replace(energy=0 * ONE))
    after, meal = _eat(hungry, STILL, ONE, 0 * ONE, ON)
    assert (np.asarray(meal.built[:6]) > 0).all() and matter(after) == pytest.approx(matter(hungry), rel=1e-5)


def test_a_deep_wound_takes_off_a_limb_and_all_that_grows_on_it() -> None:
    size, parent = jnp.zeros((16, N_PARTS)).at[:, :4].set(1.0), jnp.full((16, N_PARTS), -1).at[:, 1].set(0).at[:, 2].set(1)
    spores = with_body(create(jax.random.key(0), ON), size=size, parent=parent).spores
    torn = jnp.zeros((16, N_PARTS)).at[0, 1].set(1.0).at[1, 1].set(1e-3)
    after, left = lose_limbs(spores, torn, ON)
    np.testing.assert_array_equal(np.asarray(after.whole[0, :4]), [1, 0, 0, 1])
    assert (np.asarray(after.whole[1]) == 1).all() and float(left[1]) == 0
    assert float(left[0]) == pytest.approx(float(limb_matter(spores.body, ON)[0, 1:3].sum()), rel=1e-4)
    assert float(after.flesh[0] + left[0]) == pytest.approx(float(spores.flesh[0]), rel=1e-6)
    later = after
    for _ in range(50):
        later, _ = lose_limbs(later, 0 * torn, ON)
    whole = np.asarray(later.whole[0])
    assert 0 < whole[2] <= whole[1] < 1  # it grows back slowly, from the trunk out
    assert float(reserve(present_body(after, ON), ON)[0]) <= float(reserve(present_body(spores, ON), ON)[0]) and float(mass(spores.body)[0]) > 0


def test_the_next_world_is_founded_by_a_mix_and_no_family_takes_over() -> None:
    config = ON.model_copy(update={"n_spores": 40, "start_spores": 20, "family_most": 0.25})
    world = create(jax.random.key(0), config)
    # one family holds 14 of the 20 living, 6 spores are the last of theirs
    world = world._replace(spores=world.spores._replace(family=jnp.where(jnp.arange(40) < 14, 0, jnp.arange(40))))
    founders, counts = next_founders(world, config, 0)
    assert counts == {"alive": 8, "longest": 4, "different": 4, "random": 4, "families": counts["families"], "largest_family": 5} and counts["families"] >= 4
    hue = np.asarray(world.spores.genes.hue)
    copies = [int(np.flatnonzero(hue == value)[0]) for value in np.asarray(founders.genes.hue[12:16])]
    assert len(set(copies)) == 4  # the different ones are exact copies of different spores
    assert founders.home.shape == (20,)
    alone = world._replace(spores=world.spores._replace(family=jnp.zeros(40, dtype=jnp.int32)))
    assert next_founders(alone, config, 0)[1] == {"alive": 5, "longest": 0, "different": 0, "random": 15, "families": 1, "largest_family": 5}
    dead = world._replace(hall=remember(world.hall, world.spores, world.spores.alive, config, 32), spores=world.spores._replace(alive=0 * hue > 0))
    assert next_founders(dead, config, 0)[1]["longest"] == 12


def test_a_family_is_followed_from_world_to_world() -> None:
    """One line wins every world, and still gets no more than its share of the next, while the others keep their numbers."""
    config = ON.model_copy(update={"n_spores": 40, "start_spores": 20, "family_most": 0.25})
    make = jax.jit(lambda key, founders: create(key, config, founders))
    world, seen = create(jax.random.key(0), config), set(range(40))
    for number in range(4):
        # 17 of the 20 living are of line 0, wherever in the world its founders were put
        line = world.spores.family.at[:17].set(0)
        world = world._replace(spores=world.spores._replace(family=line))
        founders, counts = next_founders(world, config, number)
        family = np.asarray(founders.family)
        assert (family == 0).sum() == 5 == np.bincount(family).max() == counts["largest_family"]
        strangers = family[-counts["random"] :]
        assert not seen & set(strangers.tolist()) and len(set(strangers.tolist())) == counts["random"] >= 4
        seen |= set(family.tolist())
        world = make(jax.random.key(number + 1), founders)
        assert np.bincount(np.asarray(world.spores.family)[:20], minlength=1)[0] == 5
        assert int(world.tally.next_family) == family.max() + 1


def test_children_belong_to_the_family_of_the_spore_that_divided() -> None:
    world = create(jax.random.key(0), ON)
    after, _ = reproduce(jax.random.key(1), world.spores, world.tally, ONE, jnp.arange(ON.n_spores), ON)
    family, parent = np.asarray(after.family), np.asarray(after.parent)
    assert sorted(family[:12].tolist()) == sorted([*range(6)] * 2) and (family[6:12] == parent[6:12]).all()
