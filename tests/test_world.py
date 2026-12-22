"""The laws in docs/laws.md, checked one by one."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from plain import PLAIN
from sporeling.body import N_PARTS, mass
from sporeling.brain import connections
from sporeling.config import WorldConfig
from sporeling.grid import carry, deposit, sample
from sporeling.lbm import EX, EY, equilibrium, moments, step
from sporeling.life import present_body, region_of, stamina_left
from sporeling.senses import SENSES
from sporeling.world import Suns, World, _eat, _light, _stirring, _wander, advance, create, sense

PEACE = {"bite_strength": 0.0, "stab_strength": 0.0}  # so that nobody is killed
SMALL = WorldConfig(**(PLAIN | dict(regions_x=1, regions_y=1, nx=48, ny=32, n_spores=64, start_spores=40, rocks=0, start_growth=1.0)))


EAT = jax.jit(_eat, static_argnums=4)


def live(config: WorldConfig, decisions: int, seed: int = 0) -> tuple[World, World]:
    start = create(jax.random.key(seed), config)
    end = jax.jit(lambda w: jax.lax.fori_loop(0, decisions, lambda _, v: advance(v, config), w))(start)
    return start, end


def momentum(f: jax.Array) -> np.ndarray:
    per_direction = np.asarray(f, dtype=np.float64).sum(axis=(1, 2))
    return np.array([per_direction @ np.array(EX), per_direction @ np.array(EY)])


def test_a_force_gives_the_water_exactly_that_momentum() -> None:
    f = equilibrium(jnp.ones((16, 16)), jnp.zeros((16, 16)), jnp.zeros((16, 16)))
    force = jnp.zeros((2, 16, 16)).at[:, 5, 7].set(jnp.array([2e-3, -1e-3]))
    np.testing.assert_allclose(momentum(step(f, None, 1.2, force)), [2e-3, -1e-3], atol=2e-5)


def test_swimming_conserves_momentum() -> None:
    # nobody can split: a growing child gains mass at its own speed, a known approximation that breaks this a little
    still = SMALL.model_copy(update=PEACE | {"current": 0.0, "birth_growth": 9.0, "start_energy": 0.5})
    start, end = live(still, 100)
    assert float(jnp.abs(moments(end.f)[1]).max()) > 1e-4  # the spores do stir the water
    bodies = np.asarray(((mass(present_body(end.spores, still)) * end.spores.alive)[:, None] * end.spores.motion.velocity).sum(axis=0))
    np.testing.assert_allclose(momentum(end.f) + bodies, momentum(start.f), atol=1e-3)


def test_deposit_and_sample_wrap_and_agree() -> None:
    points = jnp.array([[7.75, 0.0], [2.5, 1.0]])
    grid = deposit(jnp.array([2.0, 1.0]), points, 4, 8)
    assert float(grid.sum()) == pytest.approx(3.0)
    assert float(grid[0, 0]) == pytest.approx(1.5)
    field = jnp.arange(8.0) * jnp.ones((4, 1))
    np.testing.assert_allclose(sample(field, points), [1.75, 2.5])


def test_carried_food_moves_with_the_water_and_is_kept() -> None:
    food = jnp.zeros((8, 40)).at[4, 5].set(1.0)
    for _ in range(100):
        food = carry(food, jnp.full((8, 40), 0.1), jnp.zeros((8, 40)), 0.0)
    assert float(food.sum()) == pytest.approx(1.0, rel=1e-5)
    assert float(food.min()) >= 0
    assert float((food.sum(axis=0) * jnp.arange(40)).sum()) == pytest.approx(15.0, abs=0.01)


def test_eaten_food_returns_to_the_water_as_nutrients() -> None:
    start, end = live(SMALL, 500)
    assert float(end.spores.eaten.sum()) > 5
    assert abs(float(end.food.sum() - start.food.sum())) > 1
    before, after = (float((w.food + w.dark_food + w.waste + w.nutrients + w.built + w.carcass).sum() + w.spores.flesh.sum()) for w in (start, end))
    assert after == pytest.approx(before, rel=1e-3)
    assert min(float(end.food.min()), float(end.nutrients.min())) > -1e-8  # rounding can leave a hair less than none


def test_a_passing_spore_clears_the_food_in_its_path() -> None:
    config = WorldConfig(**(PLAIN | dict(regions_x=1, regions_y=1, nx=64, ny=32, n_spores=16, start_spores=1, rocks=0, start_growth=1.0)))
    world = create(jax.random.key(0), config)
    body = world.spores.body._replace(radius=jnp.ones(config.n_spores), length=jnp.ones(config.n_spores), armour=jnp.zeros(config.n_spores), soak=0 * world.spores.body.soak)
    world = world._replace(food=jnp.ones((config.ny, config.nx)), spores=world.spores._replace(body=body))
    fast, awake = jnp.ones((config.n_spores, N_PARTS + 1)), jnp.ones(config.n_spores)
    for x in np.arange(10, 50, 0.02 * config.steps_per_decision):  # an ordinary swimming speed
        motion = world.spores.motion
        motion = motion._replace(position=motion.position.at[0].set(jnp.array([x, 16.0])), heading=0 * motion.heading)
        world, _ = EAT(world._replace(spores=world.spores._replace(motion=motion)), fast, awake, 0 * awake, config)
    path = np.asarray(world.food[:, 30])
    assert path[16] < 0.25
    assert path[12] == path[20] == 1.0


def test_food_grows_back_fastest_in_the_light_and_a_little_in_daylight() -> None:
    config = SMALL.model_copy(
        update={"bite": 0.0, "food_decay": 0.0, "current": 0.0, "nx": 128, "ny": 96, "suns": 1, "sun_speed": 0.0}
    )
    start = create(jax.random.key(0), config)
    bare = start._replace(food=jnp.zeros_like(start.food), nutrients=jnp.full_like(start.food, config.matter))
    end = jax.lax.fori_loop(0, 50, lambda _, w: advance(w, config), bare)
    bright, dim = (float(end.food[there].mean()) for there in (start.light > 0.4, (start.light < 0.06) & (start.light > 0.04)))
    assert bright > 5 * dim > 0


def test_sunny_spots_wander_across_the_edges_at_their_set_speed() -> None:
    config = SMALL.model_copy(update={"sun_turn": 0.0, "sun_speed": 0.02, "suns": 1, "spot_stay": 1e9})
    start = create(jax.random.key(0), config)._replace(suns=Suns(jnp.array([[47.0, 16.0]]), jnp.zeros(1), jnp.array([[47.0, 16.0]]), jnp.zeros(1)))
    end = jax.lax.fori_loop(0, 25, lambda _, w: advance(w, config), start)
    np.testing.assert_allclose(end.suns.place[0], [(47 + 0.02 * 25 * 8) % 48, 16], atol=1e-3)
    assert jnp.unravel_index(jnp.argmax(end.light), end.light.shape) == (16, 3)


def test_food_can_be_smelt_from_outside_its_patch() -> None:
    quiet = {"bite": 0.0, "current": 0.0, "food_growth": 0.0, "food_spread": 0.0, "carcass_smell": 0.0}
    config = SMALL.model_copy(update=quiet)
    start = create(jax.random.key(0), config)
    spot = jnp.zeros_like(start.food).at[16, 24].set(1.0)
    end = jax.lax.fori_loop(0, 400, lambda _, w: advance(w, config), start._replace(food=spot, smell=0 * spot))
    assert float(end.smell[16, 30]) > float(end.smell[16, 36]) > 1e-5


FAMINE = SMALL.model_copy(update=PEACE | {"start_energy": 0.01, "bite": 0.0, "birth_energy": 1.0, "rest_limit": 4000})


def test_starved_spores_rest_and_wake_when_food_returns() -> None:
    _, starved = live(FAMINE, 300)
    assert int(starved.spores.alive.sum()) == 40 and not starved.spores.awake.any()
    genes = starved.spores.genes._replace(gut=jnp.zeros_like(starved.spores.genes.gut).at[:, 0].set(1.0))  # a gut for meat would starve among plants
    fed = starved._replace(food=jnp.ones_like(starved.food), spores=starved.spores._replace(genes=genes))
    plenty = FAMINE.model_copy(update={"bite": 0.05, "energy_per_food": 0.2})
    recovered = jax.lax.fori_loop(0, 150, lambda _, w: advance(w, plenty), fed)
    assert (recovered.spores.awake == recovered.spores.alive).all() and int(recovered.spores.alive.sum()) >= 40


def test_starving_for_too_long_kills_and_the_dead_leave_the_water_alone() -> None:
    _, end = live(FAMINE.model_copy(update={"current": 0.0, "rest_limit": 2000, "carcass_bite": 0.0}), 600)  # nor may the last ones live on the first
    assert not end.spores.alive.any()
    assert int(end.tally.starved) == 40
    assert float(jnp.abs(end.spores.motion.velocity).max()) == 0


def test_old_age_kills_at_different_ages() -> None:
    config = SMALL.model_copy(update=PEACE | {"lifespan": 1600, "birth_energy": 1.0, "start_energy": 0.9, "bite": 0.0})
    _, middle = live(config, 130)
    assert 0 < int(middle.spores.alive.sum()) < 40
    _, end = live(config, 270)
    assert not end.spores.alive.any() and int(end.tally.aged) == 40


def test_senses_are_bounded_and_named() -> None:
    start, _ = live(SMALL, 1)
    felt = sense(start, SMALL)
    assert felt.shape == (SMALL.n_spores, len(SENSES))
    assert float(jnp.abs(felt).max()) <= 1.0 + 1e-6


def test_brains_differ_and_learning_only_changes_existing_connections() -> None:
    start, end = live(SMALL.model_copy(update=PEACE | {"birth_energy": 1.0, "bite": 0.0}), 50)
    assert len(set(np.asarray(connections(start.spores.genes.wiring)).tolist())) > 10
    before, after = start.spores.mind.weights, end.spores.mind.weights
    for strength, links in zip(after, start.spores.genes.wiring.connected, strict=True):
        assert not np.asarray(strength)[~np.asarray(links)].any()
    assert any((np.asarray(new) != np.asarray(old)).any() for new, old in zip(after, before, strict=True))


def test_the_edges_are_no_different_from_anywhere_else() -> None:
    """Moving everything half a world over changes nothing, so crossing an edge cannot hurt a spore."""
    config = SMALL.model_copy(update={"current": 0.0})  # the stirring is tied to places, not to the water
    world, dx, dy = create(jax.random.key(0), config), config.nx // 2, config.ny // 2
    shift = lambda field: jnp.roll(field, (dy, dx), axis=(-2, -1))  # noqa: E731
    motion = world.spores.motion
    moved = world._replace(
        **{name: shift(getattr(world, name)) for name in ("f", "food", "dark_food", "waste", "nutrients", "built", "carcass", "smell", "scent", "light", "depth", "flow")},
        suns=world.suns._replace(**{name: (getattr(world.suns, name) + jnp.array([dx, dy])) % jnp.array([config.nx, config.ny]) for name in ("place", "before")}),
        spores=world.spores._replace(
            motion=motion._replace(position=(motion.position + jnp.array([dx, dy])) % jnp.array([config.nx, config.ny]))
        ),
    )
    run = jax.jit(lambda w: jax.lax.fori_loop(0, 12, lambda _, v: advance(v, config), w))
    here, there = run(world), run(moved)
    crossed = jnp.abs(here.spores.motion.position - motion.position).max(axis=1) > 16
    assert (crossed | (jnp.abs(there.spores.motion.position - moved.spores.motion.position).max(axis=1) > 16)).any()
    np.testing.assert_array_equal(here.spores.alive, there.spores.alive)
    np.testing.assert_allclose(here.spores.energy, there.spores.energy, atol=2e-3)
    np.testing.assert_allclose(there.food, shift(here.food), atol=5e-3)


def test_rocks_stop_water_food_and_spores() -> None:
    config = SMALL.model_copy(update={"rocks": 3, "rock_size": 5.0, "nx": 64, "ny": 48, "current": 0.03})
    start, end = live(config, 250)
    assert 0.02 < float(start.solid.mean()) < 0.5
    _, ux, uy = moments(end.f)
    assert float(jnp.abs(jnp.where(end.solid, ux, 0)).max()) < 1e-6
    deep = jnp.stack([jnp.roll(end.solid, (dy, dx), (0, 1)) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]).all(axis=0)
    assert not bool((sample(deep.astype(jnp.float32), end.spores.motion.position) * end.spores.alive > 0.5).any())
    matter = lambda w: float(  # noqa: E731
        (w.food + w.dark_food + w.waste + w.nutrients + w.built + w.carcass).sum() + w.spores.flesh.sum()
    )
    assert matter(end) == pytest.approx(matter(start), rel=1e-3)
    assert float(jnp.where(end.solid, end.food, 0).max()) < 0.05


def reached(solid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Open cells that can be reached from a cell, going round the edges of the world."""
    seen = np.zeros_like(solid)
    seen[start] = True
    while True:
        wider = seen | (sum(np.roll(seen, shift, axis) for shift in (-1, 1) for axis in (0, 1)) > 0) & ~solid
        if (wider == seen).all():
            return seen
        seen = wider


def test_walls_part_the_regions_except_at_their_openings() -> None:
    open_world = WorldConfig(regions_x=2, regions_y=2, nx=192, ny=192, rocks=0)
    numbers = np.asarray(region_of(jnp.stack(jnp.meshgrid(jnp.arange(192), jnp.arange(192)), axis=-1), open_world))
    for seed in range(5):
        for gap, regions in ((0.0, {0}), (12.0, {0, 1, 2, 3})):
            solid = np.asarray(create(jax.random.key(seed), open_world.model_copy(update={"gap": gap})).solid)
            assert not solid[48, 48]
            assert set(numbers[reached(solid, (48, 48))].tolist()) == regions


def test_rocks_never_block_an_opening() -> None:
    config = WorldConfig(regions_x=2, regions_y=2, nx=192, ny=192, rocks=12)
    bare = np.asarray(create(jax.random.key(3), config.model_copy(update={"rocks": 0})).solid)
    rocky = np.asarray(create(jax.random.key(3), config).solid)
    walls = {0: bare[0], 96: bare[96]}  # the middle of each wall that runs along x
    assert all((~wall).sum() >= 2 * 10 for wall in walls.values())
    for y, wall in walls.items():
        middle = ~wall & (np.arange(192) % 96 > 15) & (np.arange(192) % 96 < 81)
        assert not rocky[y][middle].any()


def test_every_region_has_its_own_light_which_never_leaves_it() -> None:
    config = WorldConfig(regions_x=2, regions_y=2, nx=128, ny=128, n_spores=16, start_spores=4, rocks=0, sun_speed=0.05)
    start, end = live(config, 200)
    home = np.arange(4 * config.suns) // config.suns
    for world in (start, end):
        np.testing.assert_array_equal(region_of(world.suns.place, config), home)
        halves = np.asarray(world.light).reshape(2, 64, 2, 64)
        assert halves.max(axis=(1, 3)).min() > 0.3
    assert float(jnp.abs(end.suns.place - start.suns.place).max()) > 5


def test_sprinting_tires_and_use_builds_muscle() -> None:
    quiet = PEACE | {"birth_energy": 1.0, "explore": 1e-6}
    config = SMALL.model_copy(update=quiet)
    world = create(jax.random.key(0), config)
    weights = jax.tree.map(jnp.zeros_like, world.spores.mind.weights)

    def effort(size: float) -> World:
        driven = weights._replace(beat=weights.beat.at[:, 0, -1].set(size))  # what every piece does whatever it feels
        minds = world.spores.mind._replace(weights=driven)
        still = world.spores.genes._replace(learn_rate=0 * world.spores.genes.learn_rate)
        begun = world._replace(spores=world.spores._replace(mind=minds, genes=still))
        return jax.lax.fori_loop(0, 60, lambda _, w: advance(w, config), begun)

    sprint, cruise, rest = effort(3.0), effort(0.35), effort(0.0)
    here = np.asarray(sprint.spores.alive & (world.spores.body.size * world.spores.body.muscle > 0.05).any(axis=1))[:40]
    tired = [np.asarray(w.spores.tired)[:40][here] for w in (sprint, cruise, rest)]
    muscle = [np.asarray(w.spores.muscle)[:40][here] for w in (sprint, cruise, rest)]
    assert np.median(tired[0]) > 0.2 and np.median(tired[1]) < 0.05  # stamina: a sprint uses it up, a gentle beat no more than is refilled
    assert muscle[0].min() > muscle[1].max() > muscle[2].max()


def driven(tired: float, armour: float, decisions: int, **changes: float) -> World:
    """Spores that all beat every limb at full effort, starting this tired and this armoured, whatever they sense."""
    quiet = PEACE | {"birth_energy": 1.0, "upkeep": 0.0, "work_cost": 0.0, "explore": 1e-6, "current": 0.0, "start_energy": 1.0}
    config = SMALL.model_copy(update=quiet | {"armour_upkeep": 0.0, "start_spores": 1} | changes)
    world = create(jax.random.key(0), config)
    spores = world.spores
    weights = jax.tree.map(jnp.zeros_like, spores.mind.weights)
    weights = weights._replace(beat=weights.beat.at[:, 0, -1].set(3.0))
    body = spores.body._replace(armour=jnp.full(config.n_spores, armour))
    begun = world._replace(
        spores=spores._replace(
            mind=spores.mind._replace(weights=weights),
            genes=spores.genes._replace(learn_rate=0 * spores.genes.learn_rate),
            body=body,
            tired=jnp.full(config.n_spores, tired),
        )
    )
    return jax.lax.fori_loop(0, decisions, lambda _, w: advance(w, config), begun)


def test_tired_spores_beat_slower() -> None:
    config, phases = SMALL, []
    for tired in (0.0, 1.0):
        phases.append([np.asarray(driven(tired, 0.0, n).spores.motion.beat)[0] for n in (0, 1)])
    fresh, spent = (np.abs((after - before + np.pi) % (2 * np.pi) - np.pi) for before, after in phases)  # a rhythm can run backwards
    fresh, spent = fresh[fresh > 1e-3], spent[fresh > 1e-3]  # some nerves drive nothing
    np.testing.assert_allclose(spent / fresh, 1 - config.tired_loss, rtol=0.02)


def test_armour_slows_the_refill_of_stamina() -> None:
    bare, plated = (0.8 - float(driven(0.8, armour, 5, sprint_cost=0.0, bite=0.0).spores.tired[0]) for armour in (0.0, 0.9))
    assert bare == pytest.approx((1 + 0.9 * SMALL.armour_tiring) * plated, rel=0.05)


def test_stamina_is_never_free_energy() -> None:
    config = SMALL.model_copy(update=PEACE | {"birth_energy": 1.0, "start_energy": 0.5, "growth_energy": 0.0})
    world = create(jax.random.key(0), config)
    spores = world.spores._replace(tired=jnp.linspace(0, 1, config.n_spores))
    world = world._replace(spores=spores)
    held = lambda w: w.spores.energy + stamina_left(w.spores, config)  # noqa: E731
    for _ in range(5):
        after = advance(world, config)
        np.testing.assert_allclose((held(after) - held(world))[:40], after.spores.reward[:40] / config.reward_scale, atol=2e-6)
        world = after


def test_a_spore_without_energy_goes_on_until_its_stamina_is_gone() -> None:
    world = create(jax.random.key(0), FAMINE)
    begun = world._replace(spores=world.spores._replace(energy=0 * world.spores.energy))
    first = advance(begun, FAMINE)
    assert first.spores.awake[:40].all() and (first.spores.tired[:40] > 0).all() and float(first.spores.energy.max()) == 0


def test_food_adrift_in_the_dark_does_not_last() -> None:
    config = SMALL.model_copy(update=PEACE | {"bite": 0.0, "current": 0.0, "food_growth": 0.0, "food_spread": 0.0})
    world = create(jax.random.key(0), config)
    nobody = world.spores._replace(alive=jnp.zeros(config.n_spores, dtype=bool))
    after = advance(world._replace(food=jnp.full_like(world.food, 0.5), spores=nobody), config)
    lost = 1 - after.food / 0.5
    per_step = config.food_decay + config.food_drift_decay * (1 - after.light)
    np.testing.assert_allclose(lost, config.steps_per_decision * per_step, rtol=0.02)


def test_no_spot_feeds_much_of_the_world_and_the_background_is_uneven() -> None:
    config = WorldConfig(n_spores=16, start_spores=4)
    for seed in range(3):
        world = create(jax.random.key(seed), config)
        dark = _light(world.suns, world.depth, config.model_copy(update={"sun_light": 0.0}))
        np.testing.assert_allclose(dark, config.daylight * (1 - world.depth), atol=1e-6)
        each = [_light(world.suns._replace(place=place, before=place), world.depth, config).sum() - dark.sum()
                for place in (jnp.broadcast_to(spot, world.suns.place.shape) for spot in world.suns.place)]
        assert float(max(each)) < 0.12 * float(_light(world.suns, world.depth, config).sum())


def test_spots_hand_over_in_their_region_and_not_into_rock() -> None:
    config = WorldConfig(regions_x=2, regions_y=2, nx=128, ny=128, n_spores=16, start_spores=4, spot_stay=1.0, spot_fade=80)
    world = create(jax.random.key(0), config)
    step = jax.jit(lambda key, suns: _wander(key, suns, world.depth, world.solid, config))
    suns, moved, home = world.suns, 0, np.arange(4 * config.suns) // config.suns
    for key in jax.random.split(jax.random.key(1), 60):
        new = step(key, suns)
        began = np.asarray(new.left == 1)
        assert not (began & (np.asarray(suns.left) > 0.11)).any()  # never while the last hand-over is going on
        assert not np.asarray(sample(world.solid, new.place) > 0.5)[began].any()
        np.testing.assert_array_equal(region_of(new.place, config), home)
        suns, moved = new, moved + began.sum()
    assert moved > 4 * 4 * config.suns


def test_a_spot_fades_while_the_next_brightens_ahead_of_it() -> None:
    """No jump in the light at any moment, as much of it all the way, and the old and new light overlap."""
    config = WorldConfig(nx=128, ny=96, n_spores=16, start_spores=4, rocks=0, suns=1, sun_size=8.0, sun_light=1.0, daylight=0.0, sun_turn=0.0, sun_speed=0.0, spot_fade=800, spot_stay=1.0)
    depth, solid = jnp.full((96, 128), 0.5), jnp.zeros((96, 128), dtype=bool)
    suns, lights = Suns(jnp.array([[40.0, 48.0]]), jnp.zeros(1), jnp.array([[40.0, 48.0]]), jnp.zeros(1)), []
    for key in jax.random.split(jax.random.key(0), 100):
        suns = _wander(key, suns, depth, solid, config)
        lights.append(np.asarray(_light(suns, depth, config)))
    gap = config.spot_hop * config.sun_size
    np.testing.assert_allclose(suns.place, [[40 + gap, 48]], atol=1e-3)  # straight on, as there is no rock
    old, new, between = ([float(light[48, x]) for light in lights] for x in (40, 40 + int(gap), 40 + int(gap) // 2))
    assert old[0] > 0.99 and new[-1] > 0.98 and old[-1] < 0.2 and new[0] < 0.2
    assert np.abs(np.diff(lights, axis=0)).max() < 0.011
    assert min(between) > 0.55  # the way from one to the other is lit throughout
    np.testing.assert_allclose([light.sum() for light in lights], lights[0].sum(), rtol=1e-3)


def test_deep_and_shallow_calm_and_fast_water_blend_into_each_other() -> None:
    config = WorldConfig(n_spores=16, start_spores=4, rocks=0)
    world = create(jax.random.key(0), config)
    depth, flow = np.asarray(world.depth), np.asarray(world.flow)
    assert depth.min() == 0 and depth.max() == 1 and abs(depth.mean() - 0.5) < 1e-3
    assert np.abs(np.diff(depth, axis=1)).max() < 0.2  # no sharp edges
    _, ux, uy = moments(world.f)
    speed = np.hypot(ux, uy)
    assert speed[flow > 2].mean() > 4 * speed[flow < 0.7].mean()
    full, _ = _stirring(config, world.stirring_phase, world.flow)
    np.testing.assert_allclose(speed.max(), config.start_flow * np.hypot(*np.asarray(full))[~np.asarray(world.solid)].max(), rtol=1e-2)  # it starts slow
    shallow = 1 - np.asarray(sample(world.depth, world.suns.place))
    lit = np.asarray(world.light)
    y, x = np.mgrid[: config.ny, : config.nx]
    near = lambda s: np.hypot(x - float(world.suns.place[s, 0]), y - float(world.suns.place[s, 1])) < 6  # noqa: E731
    assert shallow.max() > shallow.min() + 0.3
    assert float(lit[near(int(shallow.argmax()))].mean()) > float(lit[near(int(shallow.argmin()))].mean())
    assert (lit < 0.1).mean() > 0.6 and lit.max() > 0.4  # poor water between the rich places


def test_unknown_or_unstable_settings_are_refused() -> None:
    with pytest.raises(ValueError):
        WorldConfig(viscosity=0.0)
    with pytest.raises(ValueError):
        WorldConfig(gravity=1)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="regions"):
        WorldConfig(nx=100, regions_x=3)
