"""Birth, inheritance, and the longest-lived spores founding a new world."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from plain import PLAIN
from sporeling.body import N_PARTS, half_axes, mass
from sporeling.brain import allowed
from sporeling.config import WorldConfig
from sporeling.contact import bite_and_stab, find_near
from sporeling.genes import Genes, mutate, random_genes
from sporeling.history import load_founders, longest_lived, save_founders
from sporeling.life import Founders, die, growth, longevity, present_body, region_of, reproduce, reserve, stamina_left, toughness
from sporeling.world import World, _eat, advance, create

CONFIG = WorldConfig(**(PLAIN | dict(regions_x=1, regions_y=1, nx=64, ny=48, n_spores=32, start_spores=5, start_energy=0.8, min_spores=0, start_growth=1.0)))
WISH = jnp.ones(CONFIG.n_spores)
SELF = jnp.arange(CONFIG.n_spores)  # nobody is stuck to anyone
STILL = jnp.zeros((CONFIG.n_spores, N_PARTS + 1))  # water that does not pass


def test_a_birth_splits_the_energy_and_records_the_family() -> None:
    world = create(jax.random.key(0), CONFIG)
    before = world.spores
    after, tally = reproduce(jax.random.key(1), before, world.tally, WISH, SELF, CONFIG)
    assert int(tally.births) == 5 and int(after.alive.sum()) == 10
    children = np.flatnonzero(np.asarray(after.generation) == 1)
    assert sorted(np.asarray(after.parent)[children].tolist()) == [0, 1, 2, 3, 4]
    assert sorted(np.asarray(after.id)[children].tolist()) == [5, 6, 7, 8, 9]
    np.testing.assert_allclose(after.energy[:5], before.energy[:5] / 2, rtol=1e-5)
    of = np.asarray(after.parent)[children]
    stamina, left = stamina_left(before, CONFIG), stamina_left(after, CONFIG)
    np.testing.assert_allclose(left[:5], stamina[:5] / 2, rtol=1e-4)
    assert (np.asarray(left)[children] <= np.asarray(stamina)[of] / 2 + 1e-6).all()  # a child with less room for it gets less
    np.testing.assert_allclose(np.asarray(after.energy)[children], before.energy[of] / 2 * CONFIG.birth_kept, rtol=1e-5)


def total_matter(world: World) -> float:
    return float((world.food + world.dark_food + world.waste + world.nutrients + world.built + world.carcass).sum() + world.spores.flesh.sum())


def test_the_dead_leave_carcasses_and_matter_is_kept_through_birth_death_and_feasting() -> None:
    config = CONFIG.model_copy(update={"lifespan": 1500, "start_spores": 20})
    world = create(jax.random.key(0), config)
    before = total_matter(world)
    seen, eaten = 0.0, 0.0
    step = jax.jit(lambda w: advance(w, config))
    for _ in range(250):
        world = step(world)
        seen, eaten = max(seen, float(world.carcass.sum())), eaten + float(world.spores.scavenged.sum())
    assert int(world.tally.births) > 0 and int(world.tally.aged) > 0
    assert seen > 0.5 and eaten > 0
    assert total_matter(world) == pytest.approx(before, rel=1e-3)


def test_a_young_spore_grows_only_as_it_eats_and_pays_for_it() -> None:
    config = CONFIG.model_copy(update={"start_energy": 0.3, "birth_energy": 1.0, "food_growth": 0.0, "start_growth": 0.3})
    world = create(jax.random.key(0), config)
    hungry = jax.lax.fori_loop(0, 10, lambda _, w: advance(w, config), world._replace(food=0 * world.food))
    np.testing.assert_allclose(hungry.spores.flesh[:5], world.spores.flesh[:5])
    for name in ("food", "carcass"):
        fed = world._replace(food=0 * world.food)._replace(**{name: jnp.ones_like(world.food)})
        fed = jax.lax.fori_loop(0, 10, lambda _, w: advance(w, config), fed)
        assert (fed.spores.flesh[:5] > world.spores.flesh[:5]).all()
        assert (growth(fed.spores, config)[:5] < 1).all()
        assert (mass(present_body(fed.spores, config))[:5] > mass(present_body(world.spores, config))[:5]).all()


def test_living_on_the_dead_alone_cannot_create_energy() -> None:
    config = WorldConfig()  # to build one unit of body a spore eats 1 / meat_growth units
    assert config.growth_energy > config.energy_per_carcass * config.meat_growth


def test_wounds_drain_energy_as_they_heal() -> None:
    config = CONFIG.model_copy(update={"birth_energy": 1.0, "bite": 0.0, "bite_strength": 0.0, "stab_strength": 0.0})
    world = create(jax.random.key(0), config)
    some = 0.3 * float(reserve(present_body(world.spores, config), config)[0])
    hurt = world._replace(spores=world.spores._replace(wound=world.spores.wound.at[0].set(some)))
    run = jax.jit(lambda w: jax.lax.fori_loop(0, 60, lambda _, v: advance(v, config), w))
    well, hurt = run(world), run(hurt)
    healed = some - float(hurt.spores.wound[0])
    assert 0.3 * some < healed < some
    assert float(well.spores.energy[0] - hurt.spores.energy[0]) == pytest.approx(healed, abs=0.03)


def test_only_a_grown_spore_can_split() -> None:
    config = CONFIG.model_copy(update={"start_growth": 0.5})
    world = create(jax.random.key(0), config)
    _, tally = reproduce(jax.random.key(1), world.spores, world.tally, WISH, SELF, config)
    assert int(tally.births) == 0


def test_biting_a_resting_spore_hurries_its_death() -> None:
    config = CONFIG.model_copy(update={"start_spores": 2, "rest_limit": 2000, "bite": 0.0})
    world = create(jax.random.key(0), config)
    motion = world.spores.motion
    position = motion.position.at[0].set(jnp.array([20.0, 16.0])).at[1].set(jnp.array([22.0, 16.0]))
    spores = world.spores._replace(
        motion=motion._replace(position=position, heading=0 * motion.heading),
        body=world.spores.body._replace(
            radius=jnp.ones(config.n_spores),
            jaw=jnp.ones(config.n_spores),
            armour=jnp.zeros(config.n_spores),
            hard=jnp.zeros((config.n_spores, N_PARTS)),
            length=jnp.ones(config.n_spores),
        ),
        energy=world.spores.energy.at[1].set(0.0),
        awake=world.spores.awake.at[1].set(False),
    )
    everyone = spores.alive
    near = find_near(position, everyone, config)
    mouth = jnp.zeros(config.n_spores).at[0].set(1.0)
    touch, _ = bite_and_stab(spores.body, spores.motion, spores.awake, mouth, near, config)
    full_bite = config.bite_strength * config.steps_per_decision
    np.testing.assert_allclose(touch.mauled[:2], [0.0, full_bite], rtol=1e-4)


def test_a_resting_spore_that_is_bitten_dies_much_sooner() -> None:
    config = CONFIG.model_copy(update={"rest_limit": 2000})
    world = create(jax.random.key(0), config)
    spores = world.spores._replace(resting=world.spores.resting.at[:2].set(2001))
    spores = spores._replace(touch=spores.touch._replace(mauled=spores.touch.mauled.at[0].set(1e-3)))
    _, tally, _, _, _ = die(spores, world.tally, world.hall, config)
    assert int(tally.killed) == 1 and int(tally.starved) == 1  # bitten to death, and starved alone


def test_only_a_deep_wound_kills_and_the_energy_left_goes_to_the_carcass() -> None:
    world = create(jax.random.key(0), CONFIG)
    full = reserve(present_body(world.spores, CONFIG), CONFIG)
    tough = toughness(present_body(world.spores, CONFIG), CONFIG)
    deep, scratch = 1.1 * CONFIG.lethal_wound * tough[0], 0.9 * CONFIG.lethal_wound * tough[1]
    spores = world.spores._replace(wound=world.spores.wound.at[0].set(deep).at[1].set(scratch))
    after, tally, _, left, fat = die(spores, world.tally, world.hall, CONFIG)
    assert after.alive[:3].tolist() == [False, True, True]
    assert int(tally.killed) == 1 and int(tally.starved) == 0
    assert float(left[0]) > 0 and float(left[1:].sum()) == 0
    np.testing.assert_allclose(fat[0], CONFIG.fat_kept * (world.spores.energy + stamina_left(world.spores, CONFIG))[0], rtol=1e-5)
    assert float(fat[1:].sum()) == 0


def test_a_scratched_spore_that_runs_out_of_energy_rests() -> None:
    config = CONFIG.model_copy(update={"bite": 0.0, "bite_strength": 0.0, "stab_strength": 0.0})
    world = create(jax.random.key(0), config)
    spores = world.spores._replace(energy=0 * world.spores.energy + 1e-6, tired=1.0 * world.spores.alive, wound=0.03 * world.spores.alive)
    later = jax.lax.fori_loop(0, 20, lambda _, w: advance(w, config), world._replace(spores=spores))
    assert int(later.spores.alive.sum()) == 5 and not later.spores.awake.any()
    np.testing.assert_allclose(later.spores.wound[:5], 0.03, rtol=0.02)  # and does not bleed to death


def test_a_fat_carcass_feeds_more_than_a_thin_one() -> None:
    world = with_gut(create(jax.random.key(0), CONFIG), 1.0)
    world = world._replace(food=0 * world.food, carcass=jnp.full_like(world.food, 0.2))
    energy = [float(advance(w, CONFIG).spores.energy[:5].sum()) for w in (world, world._replace(fat=jnp.full_like(world.food, 0.05)))]
    assert energy[1] > energy[0] + 1e-3


def with_gut(world: World, gut: float) -> World:
    genes = world.spores.genes
    return world._replace(spores=world.spores._replace(genes=genes._replace(gut=jnp.zeros_like(genes.gut).at[:, 0].set(1 - gut).at[:, 2].set(gut))))


def test_a_gut_that_suits_one_food_gets_little_from_the_other() -> None:
    config = CONFIG.model_copy(update={"start_energy": 0.4, "birth_energy": 1.0})
    start = create(jax.random.key(0), config)
    fields = {name: jnp.zeros_like(start.food) for name in ("food", "carcass")}
    gains = {}
    for name in fields:
        for gut in (0.0, 1.0):
            world = with_gut(start._replace(**fields | {name: jnp.full_like(start.food, 0.2)}), gut)
            gains[name, gut] = float(advance(world, config).spores.energy[:5].sum())
    assert gains["food", 0.0] > gains["food", 1.0] + 1e-3 and gains["carcass", 1.0] > gains["carcass", 0.0] + 1e-3


def test_a_full_spore_leaves_a_carcass_for_later() -> None:
    world = create(jax.random.key(0), CONFIG)
    world = world._replace(carcass=jnp.full_like(world.food, 0.2))
    full = world._replace(spores=world.spores._replace(energy=reserve(present_body(world.spores, CONFIG), CONFIG)))
    assert float(_eat(full, STILL, WISH, 0 * WISH, CONFIG)[1].flesh[:5].sum()) == 0 < float(_eat(world, STILL, WISH, 0 * WISH, CONFIG)[1].flesh[:5].min())


def test_carcasses_are_eaten_at_the_mouth_and_plants_under_the_body() -> None:
    world = with_gut(create(jax.random.key(0), CONFIG), 1.0)
    alone = world.spores.alive.at[1:].set(False)
    motion = world.spores.motion._replace(position=world.spores.motion.position.at[0].set(jnp.array([20.0, 20.0])), heading=0 * world.spores.motion.heading)
    world = world._replace(spores=world.spores._replace(alive=alone, motion=motion, energy=0.1 * world.spores.energy))
    ahead = 20.0 + float(half_axes(present_body(world.spores, CONFIG))[0][0])
    across = jnp.arange(CONFIG.nx)[None, :] * jnp.ones((CONFIG.ny, 1))
    fields = [jnp.where(near, 0.2, 0.0) for near in (across > ahead, across < 20.0)]  # past the lips, and behind the middle
    meals = [_eat(world._replace(food=field, carcass=field), STILL, WISH, 0 * WISH, CONFIG)[1] for field in fields]
    plants, meat = ([float(getattr(meal, kind)[0]) for meal in meals] for kind in ("light", "flesh"))
    assert meat[0] > 0 == meat[1] and plants[1] > 0


def test_a_chosen_bite_reaches_a_carcass_that_the_mouth_is_not_on() -> None:
    """One hungry spore, a carcass almost 3 cells in front of its mouth: only a bite gets any of it, and nothing is made or lost."""
    config = CONFIG.model_copy(update={"carcass_decay": 0.0, "built_decay": 0.0})
    world = with_gut(create(jax.random.key(0), config), 1.0)
    motion = world.spores.motion._replace(position=world.spores.motion.position.at[0].set(jnp.array([20.0, 20.0])), heading=0 * world.spores.motion.heading)
    world = world._replace(spores=world.spores._replace(alive=world.spores.alive.at[1:].set(False), motion=motion, energy=0.1 * world.spores.energy))
    y, x = jnp.mgrid[: config.ny, : config.nx]
    mouth = 20.0 + float(half_axes(present_body(world.spores, config))[0][0])
    ahead = lambda gap: world._replace(carcass=jnp.where(jnp.hypot(x - mouth - gap, y - 20) < 0.9, 0.2, 0.0), fat=0 * world.food)  # noqa: E731
    eats = lambda start, bite: _eat(start, STILL, WISH, bite * WISH, config)  # noqa: E731
    near, far = ahead(2.8), ahead(5.5)
    after, meal = eats(near, 1.0)
    # what can seep in without biting, through the averaging over cells, is next to nothing
    assert float(meal.flesh[0]) > 0.02 and float(meal.flesh[0]) > 20 * float(eats(near, 0.0)[1].flesh[0])
    assert float(eats(far, 1.0)[1].flesh[0]) == 0 == float(eats(ahead(-5.0), 1.0)[1].flesh[0])
    held = lambda w: float((w.food + w.dark_food + w.waste + w.nutrients + w.built + w.carcass).sum() + w.spores.flesh[0])  # noqa: E731
    assert held(after) == pytest.approx(held(near), rel=1e-5)
    # with a carcass at the mouth it is more than twice as fast, and a gut for plants gets less
    under = ahead(1.0)
    assert float(eats(under, 1.0)[1].flesh[0]) > 2 * float(eats(under, 0.0)[1].flesh[0])
    assert float(eats(with_gut(near, 0.0), 1.0)[1].flesh[0]) < 0.5 * float(meal.flesh[0])


def test_a_wound_smells_and_slows_the_beat() -> None:
    world = create(jax.random.key(0), CONFIG)
    world = world._replace(carcass=0 * world.carcass, rot=0 * world.rot)
    hurt = world._replace(spores=world.spores._replace(wound=world.spores.wound.at[0].set(0.01)))
    assert float(advance(world, CONFIG).rot.max()) == 0 < float(advance(hurt, CONFIG).rot.max())
    numb = CONFIG.model_copy(update={"wound_slow": 0.0, "blood_smell": 0.0})
    slowed, free = advance(hurt, CONFIG.model_copy(update={"blood_smell": 0.0})), advance(hurt, numb)
    assert not np.allclose(slowed.spores.motion.position[0], free.spores.motion.position[0], atol=1e-7)


def test_a_resting_spore_smells_of_flesh_and_an_awake_one_does_not() -> None:
    config = CONFIG.model_copy(update={"bite": 0.0, "bite_strength": 0.0, "stab_strength": 0.0})
    world = create(jax.random.key(0), config)
    asleep = world._replace(spores=world.spores._replace(energy=world.spores.energy.at[0].set(0.0), awake=world.spores.awake.at[0].set(False)))
    awake, resting = advance(world, config).rot, advance(asleep, config).rot
    assert float(awake.max()) == 0
    flesh = float(world.spores.flesh[0])
    np.testing.assert_allclose(resting.sum(), config.steps_per_decision * config.smell_fade * config.rest_smell * flesh, rtol=0.01)


def test_a_child_nearly_always_has_its_parents_diet_but_can_be_born_with_another() -> None:
    config = CONFIG.model_copy(update={"mutation": 1.0})
    parent = jax.tree.map(lambda leaf: leaf[0], random_genes(jax.random.key(0), 1, config))._replace(gut=jnp.array([1.0, 0.0, 0.0]))
    guts = np.asarray(jax.vmap(lambda key: mutate(key, parent, config).gut)(jax.random.split(jax.random.key(1), 1000)))
    np.testing.assert_allclose(guts.sum(axis=1), 1, atol=1e-5)
    assert guts.min() >= 0 and 0.01 < (guts[:, 0] < 0.7).mean() < 0.05


def test_starting_old_earns_no_credit() -> None:
    spores = create(jax.random.key(0), CONFIG).spores
    old = spores._replace(born_at_age=0 * spores.age + 30_000, age=0 * spores.age + 38_000, children=0 * spores.age)
    young = old._replace(born_at_age=0 * spores.age, age=0 * spores.age + 9_000)
    assert (longevity(young, CONFIG) > longevity(old, CONFIG)).all()


def test_no_birth_without_energy_wish_or_room() -> None:
    world = create(jax.random.key(0), CONFIG)
    births = lambda spores, wish: int(  # noqa: E731
        reproduce(jax.random.key(1), spores, world.tally, wish, SELF, CONFIG)[1].births
    )
    assert births(world.spores._replace(energy=0.5 * world.spores.energy), WISH) == 0
    assert births(world.spores, -WISH) == 0
    full = create(jax.random.key(0), CONFIG.model_copy(update={"start_spores": CONFIG.n_spores}))
    assert births(full.spores, WISH) == 0


def test_strangers_drift_in_only_when_asked_for() -> None:
    world = create(jax.random.key(0), CONFIG)
    spores, tally = reproduce(
        jax.random.key(1), world.spores, world.tally, -WISH, SELF, CONFIG.model_copy(update={"min_spores": 8})
    )
    assert int(tally.arrivals) == 1 and int(spores.alive.sum()) == 6


def descend(config: WorldConfig, generations: int) -> tuple[Genes, Genes]:
    first = random_genes(jax.random.key(0), 20, config)
    genes = first
    for key in jax.random.split(jax.random.key(1), generations):
        genes = jax.vmap(mutate, in_axes=(0, 0, None))(jax.random.split(key, 20), genes, config)
    return first, genes


def test_architecture_evolves_and_stays_consistent() -> None:
    first, last = descend(CONFIG, 60)
    size = lambda genes: np.asarray(genes.wiring.exists.sum(axis=1))  # noqa: E731
    assert (size(last) > size(first)).any() and (size(last) < size(first)).any()
    for links, exist, strength in zip(jax.vmap(allowed)(last.wiring.exists), last.wiring.connected, last.weights, strict=True):
        connected = np.asarray(exist)
        assert not (connected & ~np.asarray(links)).any()
        assert not np.asarray(strength)[~connected].any()


def test_without_mutation_children_are_exact_copies() -> None:
    first, last = descend(CONFIG.model_copy(update={"mutation": 0.0}), 3)
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(last), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_longest_lived_found_the_next_world(tmp_path: Path) -> None:
    world = jax.lax.fori_loop(0, 20, lambda _, w: advance(w, CONFIG), create(jax.random.key(0), CONFIG))
    founders = longest_lived(world, CONFIG)
    assert founders.home.shape[0] == int(world.spores.alive.sum())
    save_founders(founders, tmp_path / "genes.npz")
    loaded = load_founders(tmp_path / "genes.npz", CONFIG)
    new = create(jax.random.key(5), CONFIG, loaded)
    np.testing.assert_allclose(new.spores.genes.weights.core[0], founders.genes.weights.core[0], rtol=1e-6)
    smaller = founders._replace(genes=founders.genes._replace(wiring=founders.genes.wiring._replace(exists=founders.genes.wiring.exists[:, :12])))
    save_founders(smaller, tmp_path / "other.npz")
    with pytest.raises(ValueError, match="needs"):
        load_founders(tmp_path / "other.npz", CONFIG)


REGIONS = WorldConfig(**(PLAIN | dict(regions_x=2, regions_y=2, nx=128, ny=128, n_spores=64, start_spores=40, start_growth=1.0)))


def test_survivors_return_to_the_region_they_came_from() -> None:
    genes = random_genes(jax.random.key(0), 6, REGIONS)
    genes = genes._replace(hue=jnp.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]))
    founders = Founders(genes, jnp.array([2, 0, 2, 1, 0, 0]), jnp.arange(6))  # nobody comes from region 3
    world = create(jax.random.key(1), REGIONS.model_copy(update={"mutation": 0.0}), founders)
    region = np.asarray(region_of(world.spores.motion.position, REGIONS))
    hue = np.asarray(world.spores.genes.hue).round(1)
    want = {0: {0.1, 0.4, 0.5}, 1: {0.3}, 2: {0.0, 0.2}, 3: {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}}
    assert {r: set(hue[region == r].tolist()) for r in range(4)} == {r: set(np.float32(list(v)).round(1).tolist()) for r, v in want.items()}
    assert np.bincount(region[np.asarray(world.spores.alive)]).tolist() == [10] * 4


def test_every_region_remembers_its_own_longest_lived() -> None:
    world = create(jax.random.key(0), REGIONS)
    alive, region = np.asarray(world.spores.alive), np.asarray(region_of(world.spores.motion.position, REGIONS))
    ages = jnp.where(region == 0, 10, world.spores.age)  # those of region 0 have lived least, but it keeps them
    founders = longest_lived(world._replace(spores=world.spores._replace(age=ages, born_at_age=0 * ages)), REGIONS)
    home = np.asarray(founders.home)
    assert np.bincount(home).tolist() == [10] * 4
    for r in range(4):
        kept, lived = (np.sort(np.asarray(hue)) for hue in (founders.genes.hue[home == r], world.spores.genes.hue[alive & (region == r)]))
        np.testing.assert_allclose(kept, lived)
