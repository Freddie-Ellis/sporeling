"""The world: water, food, scent and spores, advanced together under the laws in `docs/laws.md`."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import MAX_RANGE, MAX_WIDTH, N_NERVES, N_PARTS, Body, Motion, direction, extent, half_axes, larder, mass, of_nerve, rim, sharpness, strain_of, swim, to_nerves
from sporeling.brain import Mind, connections, decide
from sporeling.config import WorldConfig
from sporeling.contact import find_near, hold_on, push_apart, trade_energy
from sporeling.display import change_look
from sporeling.genes import Genes, digestion, mutate, random_genes
from sporeling.grid import carry, deposit, sample
from sporeling.lbm import collide, equilibrium, moments, stream
from sporeling.life import HALL, Founders, Hall, Spores, Tally, die, full_grown, growth, present_body, region_of, reproduce, reserve, settle, toughness
from sporeling.senses import Tables, feel, look_out, tables

DRIFT_STEPS: int = 2  # solver steps between movements of food and smells, which change slowly
STIRRING_MODES: tuple[tuple[int, int], ...] = ((1, 1), (2, -1), (-1, 2), (0, 2))  # whole waves across a region (x, y)


class World(NamedTuple):
    """Everything that changes."""

    f: jax.Array  # water, as lattice-Boltzmann distributions
    food: jax.Array
    store: jax.Array  # food put down by spores: it stays where it is put
    nutrients: jax.Array  # dissolved matter that food grows from
    carcass: jax.Array  # remains of dead spores
    fat: jax.Array  # energy in those remains, on top of what the matter itself gives
    smell: jax.Array  # given off by food
    rot: jax.Array  # smell given off by carcasses
    scent: jax.Array  # released by spores
    suns: jax.Array  # (regions * suns, 3) place and direction of each sunlit spot, region by region
    light: jax.Array  # where food grows, 0 to 1
    solid: jax.Array  # cells of rock
    way_out: jax.Array  # (2, ny, nx) direction out of the rocks
    depth: jax.Array  # 0 in the shallowest water to 1 in the deepest
    flow: jax.Array  # how hard the water is stirred in each place, times `current`
    stirring_phase: jax.Array
    spores: Spores
    tally: Tally
    hall: Hall
    key: jax.Array
    time: jax.Array  # solver steps


def region_size(config: WorldConfig) -> tuple[int, int]:
    """Width and height of a region in cells."""
    return config.nx // config.regions_x, config.ny // config.regions_y


def _corners(regions: jax.Array, config: WorldConfig) -> jax.Array:
    """Lowest x and y of the regions with these numbers."""
    return jnp.stack([regions % config.regions_x, regions // config.regions_x], axis=-1) * jnp.array(region_size(config), jnp.float32)


def _landscape(key: jax.Array, config: WorldConfig) -> jax.Array:
    """A smooth random pattern with no edges, about `habitat_size` across, spread evenly from 0 to 1 over the cells."""
    ky, kx = jnp.fft.fftfreq(config.ny)[:, None], jnp.fft.rfftfreq(config.nx)
    blur = jnp.exp(-((kx**2 + ky**2) * (jnp.pi * config.habitat_size) ** 2) / 2)
    noise = jax.random.normal(key, (config.ny, config.nx))
    smooth = jnp.fft.irfft2(jnp.fft.rfft2(noise) * blur, (config.ny, config.nx)).reshape(-1)
    return (jnp.argsort(jnp.argsort(smooth)) / (smooth.size - 1)).reshape(config.ny, config.nx)


def _stirring(config: WorldConfig, phase: jax.Array, flow: jax.Array | float = 1.0) -> tuple[jax.Array, jax.Array]:
    """Velocity of the stirring pattern and the body force that would sustain it against viscosity, both (2, ny, nx).

    `flow` says how hard each place is stirred, so there are fast streams and calm water.
    """
    y, x = jnp.meshgrid(jnp.arange(config.ny), jnp.arange(config.nx), indexing="ij")
    velocity = jnp.zeros((2, config.ny, config.nx))
    force = jnp.zeros_like(velocity)
    amplitude = config.current / jnp.sqrt(len(STIRRING_MODES) / 2)  # so the r.m.s. speed is `current`
    for i, (mx, my) in enumerate(STIRRING_MODES):
        kx, ky = 2 * jnp.pi * mx * config.regions_x / config.nx, 2 * jnp.pi * my * config.regions_y / config.ny
        k = jnp.hypot(kx, ky)
        wave = amplitude * jnp.cos(kx * x + ky * y + phase[i])
        mode = jnp.stack([ky / k * wave, -kx / k * wave])  # across the wave, so it compresses nothing
        velocity += mode
        force += config.viscosity * k**2 * mode
    return velocity * flow, force * flow


def _light(suns: jax.Array, depth: jax.Array, config: WorldConfig) -> jax.Array:
    """Brightness of every cell, 0 to 1, from the round sunlit spots of its own region and `daylight` everywhere.

    A spot is broad in shallow water and small in deep water, where it stands for a vent.

    A spot at the edge of a region shines on across the opposite edge of the same region, as the whole world wraps.
    """
    y, x = jnp.meshgrid(jnp.arange(config.ny), jnp.arange(config.nx), indexing="ij")
    wide, high = region_size(config)
    own = suns.reshape(-1, config.suns, 3)[region_of(jnp.stack([x, y], axis=-1), config)]  # (ny, nx, suns, 3)
    dx = (x[..., None] - own[..., 0] + wide / 2) % wide - wide / 2
    dy = (y[..., None] - own[..., 1] + high / 2) % high - high / 2
    shallow = 1 - sample(depth, suns[:, :2])
    width = config.sun_size * (config.deep_spot + (config.shallow_spot - config.deep_spot) * shallow)
    width = width.reshape(-1, config.suns)[region_of(jnp.stack([x, y], axis=-1), config)]
    spots = jnp.exp(-(dx**2 + dy**2) / (2 * width**2)).max(axis=-1)
    return config.daylight + (1 - config.daylight) * spots


def _wander(key: jax.Array, suns: jax.Array, config: WorldConfig) -> jax.Array:
    """Move every sunlit spot for one decision, in a direction that drifts at random. It never leaves its region.

    Now and then a spot goes out and another lights up somewhere else, so a patch cannot be waited at.
    """
    keys = jax.random.split(key, 3)
    heading = suns[:, 2] + config.sun_turn * jax.random.normal(keys[0], (suns.shape[0],))
    corner, size = _corners(jnp.arange(suns.shape[0]) // config.suns, config), jnp.array(region_size(config), jnp.float32)
    place = suns[:, :2] - corner + config.sun_speed * config.steps_per_decision * direction(heading)
    moves = jax.random.uniform(keys[1], (suns.shape[0],)) < 1 / config.spot_stay
    place = jnp.where(moves[:, None], jax.random.uniform(keys[2], place.shape) * size, place)
    return jnp.column_stack([corner + place % size, heading])


def _found(key: jax.Array, founders: Founders, region: jax.Array, config: WorldConfig) -> Genes:
    """Copies of the founders from each spore's region in turn: the first of each exact, the rest mutated.

    A region without founders of its own is settled from all the others.
    """
    n, regions = region.shape[0], config.regions_x * config.regions_y
    ours = founders.home % regions == jnp.arange(regions)[:, None]  # (regions, founders)
    order, count = jnp.argsort(~ours, axis=1, stable=True), ours.sum(axis=1)
    count = jnp.where(count == 0, founders.home.shape[0], count)[region]
    turn = jnp.arange(n) // regions  # how many places of the same region come before this one
    copies = jax.tree.map(lambda gene: gene[order[region, turn % count]], founders.genes)
    changed = jax.vmap(mutate, in_axes=(0, 0, None))(jax.random.split(key, n), copies, config)
    exact = turn < count
    return jax.tree.map(lambda a, b: jnp.where(exact.reshape(-1, *[1] * (a.ndim - 1)), a, b), copies, changed)


def create(key: jax.Array, config: WorldConfig, founders: Founders | None = None) -> World:
    """A new world: stirred water, grown food, and spores of different ages in random places.

    The spores descend from `founders` if given, each in the region its ancestor came from, and are unrelated otherwise.
    """
    keys = jax.random.split(key, 8)
    n = config.n_spores
    solid, way_out = _rocks(keys[7], config)
    regions, size = config.regions_x * config.regions_y, jnp.array(region_size(config), jnp.float32)
    region = jnp.arange(n) % regions  # of each spore: an even share for every region
    phase = jax.random.uniform(keys[0], (len(STIRRING_MODES),), maxval=2 * jnp.pi)
    depth, flow = _landscape(keys[0], config), _landscape(jax.random.fold_in(keys[0], 1), config)
    flow = config.calm + (config.fast - config.calm) * flow
    velocity, _ = _stirring(config, phase, flow)
    places = jax.random.uniform(keys[1], (regions * config.suns, 3)) * jnp.append(size, 2 * jnp.pi)
    places = places.at[:, :2].add(_corners(jnp.arange(regions * config.suns) // config.suns, config))
    light = _light(places, depth, config) * ~solid
    food = jnp.minimum(light * config.matter / (2 * light.mean()), 1.0)  # about half the matter starts as food
    here = jnp.arange(n) < config.start_spores
    spores = settle(
        keys[2],
        random_genes(keys[3], n, config) if founders is None else _found(keys[3], founders, region, config),
        _corners(region, config) + jax.random.uniform(keys[4], (n, 2)) * size,
        0.0 * here,
        jnp.zeros((), dtype=jnp.int32),
    )
    # a spread of ages, or the founders would all die of old age together
    age = jax.random.randint(keys[5], (n,), 0, config.lifespan // 2 + 1)
    spores = spores._replace(alive=here, awake=here, age=age, born_at_age=age)
    spores = spores._replace(flesh=config.start_growth * full_grown(spores, config) * here)
    spores = spores._replace(energy=config.start_energy * reserve(present_body(spores, config), config) * here)
    nutrients = config.matter - food.mean() - spores.flesh.sum() / food.size
    none = jnp.zeros((), dtype=jnp.int32)
    world = World(
        f=equilibrium(jnp.ones((config.ny, config.nx)), *(velocity * ~solid)),
        food=food,
        nutrients=jnp.full_like(food, jnp.maximum(nutrients, 0.0)),
        carcass=jnp.zeros_like(food),
        fat=jnp.zeros_like(food),
        store=jnp.zeros_like(food),
        smell=food,
        rot=jnp.zeros_like(food),
        scent=jnp.zeros((config.ny, config.nx)),
        suns=places,
        light=light,
        solid=solid,
        way_out=way_out,
        depth=depth,
        flow=flow,
        stirring_phase=phase,
        spores=spores,
        tally=Tally(here.sum(), none, none, none, none, none, jnp.zeros(6)),
        hall=Hall(
            jnp.full((regions, HALL), -1.0),
            jax.tree.map(lambda gene: jnp.resize(gene, (regions, HALL, *gene.shape[1:])), spores.genes),
        ),
        key=keys[6],
        time=none,
    )
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, leaf.dtype), world)  # fixed types, so it is compiled for only once


def vorticity(ux: jax.Array, uy: jax.Array) -> jax.Array:
    """Local spin of the water, anticlockwise positive."""
    return (jnp.roll(uy, -1, 1) - jnp.roll(uy, 1, 1) - jnp.roll(ux, -1, 0) + jnp.roll(ux, 1, 0)) / 2


def _fullness(load: jax.Array, body: Body, config: WorldConfig) -> jax.Array:
    """How much of what it could carry each spore is carrying, 0 to 1."""
    return jnp.clip(load.sum(axis=1) / jnp.maximum(config.load_size * mass(body), 1e-9), 0, 1)


def sense(world: World, config: WorldConfig) -> jax.Array:
    """What each spore feels, one column for each of `SENSES`."""
    spores = world.spores
    rho, _, _ = moments(world.f)
    body = present_body(spores, config)
    full = reserve(body, config)
    return feel(
        body,
        spores.motion,
        spores.touch,
        spores.sights,
        rho / 3,
        (world.smell, world.rot, world.scent),
        (world.food + world.store, world.carcass),
        spores.wound / toughness(body, config),
        (spores.energy / full, spores.tired, spores.muscle, growth(spores, config), _fullness(spores.load, body, config)),
        config,
    )


def sorted_senses(world: World, felt: jax.Array, config: WorldConfig) -> Tables:
    """What `sense` gives, as the lists a brain takes in."""
    return tables(felt, present_body(world.spores, config), world.spores.motion, config)


def _rocks(key: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Cells covered by rounded, irregular rocks or by walls, and the way out everywhere, (2, ny, nx) unit vectors."""
    wall, opening = _walls(jax.random.fold_in(key, 1), config)
    solid = _boulders(key, config) & ~opening | wall
    ky, kx = jnp.fft.fftfreq(config.ny)[:, None], jnp.fft.rfftfreq(config.nx)
    blur = jnp.exp(-((kx**2 + ky**2) * (2 * jnp.pi * 4) ** 2) / 2)
    soft = jnp.fft.irfft2(jnp.fft.rfft2(solid.astype(jnp.float32)) * blur, (config.ny, config.nx))
    slope = -jnp.stack([jnp.roll(soft, -1, 1) - jnp.roll(soft, 1, 1), jnp.roll(soft, -1, 0) - jnp.roll(soft, 1, 0)])
    return solid, slope / jnp.maximum(jnp.linalg.norm(slope, axis=0), 1e-6)


def _walls(key: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Cells of the uneven walls between regions, and the surroundings of their openings, kept free of other rocks.

    Every side that two regions share has one opening, at a random place along its middle half.
    """
    y, x = jnp.meshgrid(jnp.arange(config.ny), jnp.arange(config.nx), indexing="ij")
    wide, high = region_size(config)
    wall, opening = jnp.zeros((2, config.ny, config.nx), dtype=bool)

    def across(key: jax.Array, u: jax.Array, v: jax.Array, wide: int, high: int, n_u: int, n_v: int) -> tuple[jax.Array, jax.Array]:
        """Walls at every multiple of `wide` along u, running along v."""
        keys = jax.random.split(key)
        number = (u + wide // 2) // wide
        off = u - number * wide
        gaps = high * (jnp.arange(n_v) + jax.random.uniform(keys[0], (n_u, n_v), minval=0.25, maxval=0.75))
        along = v - gaps[number % n_u, v // high]
        phase = jax.random.uniform(keys[1], (n_u, 2), maxval=2 * jnp.pi)[number % n_u]
        turn = 2 * jnp.pi * v / high
        thick = config.wall / 2 * (1 + 0.25 * jnp.sin(2 * turn + phase[..., 0]) + 0.2 * jnp.sin(5 * turn + phase[..., 1]))
        return (jnp.abs(off) < thick) & (jnp.abs(along) >= config.gap / 2), jnp.hypot(off, along) < config.gap + config.wall / 2

    keys = jax.random.split(key)
    if config.regions_x > 1:
        wall, opening = across(keys[0], x, y, wide, high, config.regions_x, config.regions_y)
    if config.regions_y > 1:
        more, others = across(keys[1], y, x, high, wide, config.regions_y, config.regions_x)
        wall, opening = wall | more, opening | others
    return wall, opening


def _boulders(key: jax.Array, config: WorldConfig) -> jax.Array:
    """Cells covered by rounded, irregular rocks, as many in every region."""
    if config.rocks == 0:
        return jnp.zeros((config.ny, config.nx), dtype=bool)
    keys, count = jax.random.split(key, 3), config.rocks * config.regions_x * config.regions_y
    centre = jax.random.uniform(keys[0], (count, 2)) * jnp.array(region_size(config), jnp.float32)
    centre += _corners(jnp.arange(count) // config.rocks, config)
    size = config.rock_size * jax.random.uniform(keys[1], (count,), minval=0.5, maxval=1.3)
    phase = jax.random.uniform(keys[2], (count, 3), maxval=2 * jnp.pi)
    y, x = jnp.meshgrid(jnp.arange(config.ny), jnp.arange(config.nx), indexing="ij")
    dx = (x - centre[:, 0, None, None] + config.nx / 2) % config.nx - config.nx / 2
    dy = (y - centre[:, 1, None, None] + config.ny / 2) % config.ny - config.ny / 2
    turn = jnp.arctan2(dy, dx)
    bumps = 1 + sum(
        height * jnp.sin((q + 2) * turn + phase[:, q, None, None]) for q, height in enumerate((0.25, 0.15, 0.08))
    )
    return (jnp.hypot(dx, dy) < size[:, None, None] * bumps).any(axis=0)


def _against_rock(body: Body, motion: Motion, solid: jax.Array, way_out: jax.Array) -> tuple[jax.Array, jax.Array]:
    """How much of each trunk's edge is in rock, 0 to 1, and the direction that leads out."""
    offset, _, _ = rim(body, motion)
    points = motion.position[:, None] + offset
    inside = sample(solid, points)
    out = jnp.stack([(inside * sample(part, points)).mean(axis=1) for part in way_out], axis=-1)
    return inside.mean(axis=1), out


def _move_and_flow(world: World, action: jax.Array, config: WorldConfig) -> tuple[World, jax.Array, jax.Array]:
    """Advance water, food, scent and spores by one decision's worth of solver steps; also the work limbs and jets did."""
    effort, release = action[:, :N_NERVES], jnp.maximum(action[:, N_NERVES], 0)
    phase = world.stirring_phase + config.current_change * config.steps_per_decision * jnp.array([1.0, -0.7, 0.5, -1.3])
    _, stirring = _stirring(config, phase, world.flow)
    omega = 1 / (3 * config.viscosity + 0.5)
    spores, solid = world.spores, world.solid
    near = find_near(spores.motion.position, spores.alive, config)
    body = present_body(spores, config)
    stone = solid.astype(jnp.float32)
    strength = (1 + config.muscle_gain * spores.muscle) * (1 - config.tired_loss * spores.tired)
    hurt = jnp.clip(spores.wound / (config.lethal_wound * toughness(body, config)), 0, 1)
    strength *= 1 - config.wound_slow * hurt
    blood = DRIFT_STEPS * config.smell_fade * config.blood_smell * spores.wound * spores.alive
    grab = jnp.maximum(action[:, N_NERVES + 5], 0)
    held = spores.touch.mouth_on
    bite = jnp.maximum(action[:, N_NERVES + 1], 0)
    hold = jnp.maximum(grab, jnp.minimum(config.bite_hold * body.jaw * bite, 1.0))  # teeth hold on to what they bite
    grip = hold * (spores.touch.at_mouth & spores.alive[held])

    laden = _fullness(spores.load, body, config)

    type Moving = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, Motion, jax.Array, jax.Array]

    def drift(
        food: jax.Array, nutrients: jax.Array, carcass: jax.Array, fat: jax.Array, smell: jax.Array, rot: jax.Array, scent: jax.Array,
        ux: jax.Array, uy: jax.Array, place: jax.Array,
    ) -> tuple[jax.Array, ...]:  # fmt: skip
        """Move everything dissolved in the water, and let food grow and rot, for DRIFT_STEPS solver steps at once."""
        ux, uy = (jnp.clip(DRIFT_STEPS * part, -0.15, 0.15) for part in (ux, uy))  # keeps `carry` within its limit
        moved = lambda field, spread: carry(field, ux, uy, DRIFT_STEPS * spread, solid)  # noqa: E731
        food, nutrients = moved(food, config.food_spread), moved(nutrients, config.nutrient_spread)
        grown = config.food_growth * world.light * nutrients * jnp.maximum(1 - food, 0) - config.food_decay * food
        food, nutrients = food + DRIFT_STEPS * grown, nutrients - DRIFT_STEPS * grown
        fat = fat * (1 - DRIFT_STEPS * config.carcass_decay)  # the dead sink and lie where they fell
        rotted = DRIFT_STEPS * config.carcass_decay * carcass
        fade = DRIFT_STEPS * config.smell_fade
        smell, rot = moved(smell, config.smell_spread), moved(rot, config.smell_spread)
        scent = moved(scent, config.scent_spread) * (1 - DRIFT_STEPS * config.scent_fade)
        return (
            food,
            nutrients + rotted,
            carcass - rotted,
            fat,
            smell + fade * (food + config.store_smell * world.store - smell),
            rot + fade * (config.carcass_smell * (carcass - rotted) - rot) + deposit(blood, place, config.ny, config.nx),
            scent + deposit(DRIFT_STEPS * config.scent_release * release, place, config.ny, config.nx),
        )

    def one(number: int, state: Moving) -> Moving:
        f, food, nutrients, carcass, fat, smell, rot, scent, motion, work, jets = state
        streamed = stream(f, solid)
        _, ux, uy = moments(streamed)
        contact = push_apart(body, motion.position, motion.heading, near, config)
        contact += hold_on(body, motion.position, motion.heading, held, grip, config)
        pressed, out = _against_rock(body, motion, stone, world.way_out)
        contact += config.rock_push * out - (0.3 * mass(body) * grab * (pressed > 0))[:, None] * motion.velocity  # clinging
        motion, push, done, squirted = swim(body, spores.alive, motion, effort, action[:, N_NERVES + 7], ux, uy, contact, strength, config, laden)
        food, nutrients, carcass, fat, smell, rot, scent = jax.lax.cond(
            number % DRIFT_STEPS == 0,
            drift,
            lambda *kept: kept[:7],
            food, nutrients, carcass, fat, smell, rot, scent, ux, uy, motion.position,
        )  # fmt: skip
        f = jnp.where(solid, f, collide(streamed, omega, stirring + push))
        return f, food, nutrients, carcass, fat, smell, rot, scent, motion, work + done, jets + squirted

    start = (
        world.f, world.food, world.nutrients, world.carcass, world.fat, world.smell, world.rot, world.scent, spores.motion,
        jnp.zeros(config.n_spores), jnp.zeros(config.n_spores),
    )  # fmt: skip
    f, food, nutrients, carcass, fat, smell, rot, scent, motion, work, jets = jax.lax.fori_loop(0, config.steps_per_decision, one, start)
    moved = world._replace(
        f=f,
        food=food,
        nutrients=nutrients,
        carcass=carcass,
        fat=fat,
        smell=smell,
        rot=rot,
        scent=scent,
        stirring_phase=phase,
        spores=world.spores._replace(motion=motion),
        time=world.time + config.steps_per_decision,
    )
    return moved, work, jets


def _squirting(body: Body, tank: jax.Array, action: jax.Array, config: WorldConfig) -> jax.Array:
    """Which jets were at work: those that had water when their nerve asked for it."""
    asked = (action[:, :N_NERVES] > config.squirt_at) & (tank > 1e-3)
    return of_nerve(asked, body) & (body.jet * body.size > 0.1)


def _graze(field: jax.Array, world: World, rate: jax.Array | float, config: WorldConfig, by_mouth: bool = False) -> tuple[jax.Array, jax.Array]:
    """What is left of a field after every spore ate from it, and how much each got.

    A spore takes a share (`rate`, per step) of what lies under its body, so a wider one clears a wider path. Where several want more than
    there is, all get the same share. Eating `by_mouth` clears the same area round the mouth instead of under the body.
    """
    body, motion = present_body(world.spores, config), world.spores.motion
    turn = jnp.broadcast_to(2 * jnp.pi * jnp.arange(6) / 6, (config.n_spores, 6))
    around = 0.67 * extent(body, turn)[..., None] * direction(motion.heading[:, None] + turn)
    middle = motion.position + by_mouth * half_axes(body)[0][:, None] * direction(motion.heading)
    points = middle[:, None] + jnp.concatenate([jnp.zeros_like(around[:, :1]), around], axis=1)
    each = jnp.broadcast_to(rate, (config.n_spores,))[:, None]
    area = (jnp.pi * body.radius**2 / points.shape[1] * world.spores.alive)[:, None]
    bite = each * config.steps_per_decision * area * sample(field, points)
    wanted = deposit(bite, points, config.ny, config.nx)
    share = jnp.minimum(1.0, field / jnp.maximum(wanted, 1e-12))
    return field - wanted * share, (bite * sample(share, points)).sum(axis=1)


def _eat(world: World, wish: jax.Array, config: WorldConfig) -> tuple[World, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Food and carcass each spore ate, the energy the dead had left in that carcass, and the body it built.

    A share of all it eats builds the body, a small one of plants and more of a carcass, until it is full-grown. All other matter goes straight back to the water
    as nutrients. Building costs more energy than a carcass gives, or eating the dead could feed a population without light.

    `wish` is in [-1, 1]. Above 0 a spore loads that share of what it takes in instead of eating it, while there is room.
    Below 0 it lets its load go behind it. Food put down stays where it is, keeps, and smells faint, so it can be hidden; it
    can be eaten later, by the spore that put it there or by any other.
    The energy the dead had left is always eaten on the spot.
    """
    spores = world.spores
    body, motion = present_body(spores, config), spores.motion
    full = reserve(body, config)
    # a full spore leaves the rest of a carcass for later, and one with a gut for plants hardly touches it
    appetite = jnp.clip(10 * (1 - spores.energy / full), 0, 1) * digestion(spores.genes.gut, config)[1]
    food, plants = _graze(world.food, world, config.bite, config)
    carcass, meat = _graze(world.carcass, world, config.carcass_bite * appetite, config, by_mouth=True)
    fat, rich = _graze(world.fat, world, config.carcass_bite * appetite, config, by_mouth=True)
    store, stored = _graze(world.store, world, config.bite, config)
    plants = plants + stored
    taken = jnp.stack([plants, meat], axis=1)
    room = jnp.maximum(config.load_size * mass(body) - spores.load.sum(axis=1), 0)
    loaded = taken * jnp.maximum(wish, 0)[:, None]
    loaded *= jnp.minimum(1.0, room / jnp.maximum(loaded.sum(axis=1), 1e-12))[:, None]
    dropped = spores.load * (jnp.maximum(-wish, 0) * config.drop_rate * config.steps_per_decision)[:, None]
    behind = motion.position - (half_axes(body)[0] + 0.5)[:, None] * direction(motion.heading)
    eaten, scavenged = (taken - loaded).T

    built = jnp.minimum(
        config.growth_share * eaten + config.meat_growth * scavenged, jnp.maximum(full_grown(spores, config) - spores.flesh, 0)
    )
    returned = deposit(eaten + scavenged - built, motion.position, config.ny, config.nx)
    dissolved = (1 - (1 - config.store_decay) ** config.steps_per_decision) * store
    world = world._replace(
        food=food,
        store=store - dissolved + deposit(dropped[:, 0], behind, config.ny, config.nx),
        carcass=carcass + deposit(dropped[:, 1], behind, config.ny, config.nx),
        fat=fat,
        nutrients=world.nutrients + returned + dissolved,
        spores=spores._replace(flesh=spores.flesh + built, load=spores.load + loaded - dropped),
    )
    return world, eaten, scavenged, rich, built


def advance(world: World, config: WorldConfig) -> World:
    """One decision: every awake spore senses, learns and acts, then the world moves on."""
    key, action_key, birth_key, sun_key = jax.random.split(world.key, 4)
    suns = _wander(sun_key, world.suns, config)
    world = world._replace(suns=suns, light=_light(suns, world.depth, config) * ~world.solid)
    spores, genes = world.spores, world.spores.genes
    minds, action = jax.vmap(decide, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))(
        spores.mind,
        genes.wiring,
        genes.weights,
        genes.learn_rate,
        genes.explore,
        sorted_senses(world, sense(world, config), config),
        spores.reward,
        jax.random.split(action_key, config.n_spores),
        config,
    )
    # resting spores neither act nor learn; they wake with a clear head and keep what they learnt
    asleep = Mind(spores.mind.weights, *jax.tree.map(jnp.zeros_like, spores.mind[1:]))
    minds = jax.tree.map(
        lambda new, old: jnp.where(spores.awake.reshape(-1, *[1] * (new.ndim - 1)), new, old), minds, asleep
    )
    # pieces on the same nerve can only beat together: the nerve does the average of what they want
    action = jnp.concatenate([to_nerves(action[:, :N_PARTS], spores.body), action[:, N_PARTS:]], axis=1)
    action = action * spores.awake[:, None]

    world, work, jets = _move_and_flow(world._replace(key=key), action, config)
    world, eaten, scavenged, rich, built = _eat(world, action[:, N_NERVES + 6], config)
    body, solid = present_body(world.spores, config), world.solid.astype(jnp.float32)
    mouth = action[:, N_NERVES + 1]
    near = find_near(world.spores.motion.position, spores.alive, config)
    traded, touch = trade_energy(body, world.spores.motion, spores.energy, spores.awake, mouth, near, config)

    pressed, out = _against_rock(body, world.spores.motion, solid, world.way_out)
    heading = world.spores.motion.heading
    rock = -jnp.stack([(out * direction(heading)).sum(axis=1), (out * direction(heading + jnp.pi / 2)).sum(axis=1)], axis=1)
    touch = touch._replace(side=touch.side + rock)
    look = change_look(spores.look, action[:, N_NERVES + 3 : N_NERVES + 5], spores.awake, config)

    strain = strain_of(body, action[:, :N_NERVES])
    area, full = body.radius**2, reserve(body, config)
    tissue = config.limb_muscle_upkeep * body.muscle + config.spike_upkeep * sharpness(body) + config.jet_upkeep * body.jet
    limbs = (body.size * (config.fin_upkeep + tissue) + config.fat_upkeep * larder(body)).sum(axis=1)
    upkeep = config.upkeep * area + limbs + config.jaw_upkeep * body.jaw
    upkeep += config.armour_upkeep * body.armour * area + config.muscle_upkeep * spores.muscle * area
    upkeep += config.nose_upkeep * body.nose.sum(axis=1)
    upkeep += config.eye_upkeep * (body.eye_range / MAX_RANGE * (0.3 + 0.7 * body.eye_width / MAX_WIDTH)).sum(axis=1)
    upkeep += config.brain_cost * connections(genes.wiring)
    spent = (
        upkeep * jnp.where(spores.awake, 1.0, config.rest_upkeep)
        + config.scent_cost * jnp.maximum(action[:, N_NERVES], 0)
        + config.bite_cost * jnp.maximum(mouth, 0)
        + config.grab_cost * jnp.maximum(action[:, N_NERVES + 5], 0)
        + config.carry_cost * world.spores.load.sum(axis=1) / (jnp.pi * max(config.load_size, 1e-9))
    )
    # a resting spore has nothing to heal with
    healed = jnp.minimum(spores.wound * (1 - (1 - config.healing) ** config.steps_per_decision), spores.energy) * spores.awake
    from_plants, _ = digestion(genes.gut, config)
    gained = (
        from_plants * config.energy_per_food * eaten
        + config.energy_per_carcass * scavenged
        + rich
        + traded
        - config.steps_per_decision * spent
        - (config.work_cost + config.sprint_cost * strain**2) * work
        - config.work_cost * jets
        - config.look_cost * jnp.abs(look - spores.look).sum(axis=1)
        - healed
    )
    gained = gained * spores.alive
    energy = jnp.clip(spores.energy + gained - config.growth_energy * built, 0, full)
    wound = (spores.wound - healed + touch.torn) * spores.alive

    # ---- strength and tiredness ----
    steps = config.steps_per_decision
    rate = jnp.where(strain > spores.muscle, config.muscle_train, config.muscle_fade)
    muscle = spores.muscle + steps * rate * (strain - spores.muscle)
    over = jnp.maximum(strain - config.cruise - 0.2 * spores.muscle, 0)
    tiring = config.tiring * (1 + config.armour_tiring * body.armour)
    tired = spores.tired + steps * (tiring * over**2 - config.recovery * (1 - strain) * spores.tired)

    was_awake = spores.awake
    awake = jnp.where(was_awake, energy > 0, energy >= config.wake_energy * full) & spores.alive
    hurried = (config.mauling * touch.mauled / (max(config.bite_strength, 1e-12) * area)).astype(jnp.int32)
    attacking = (touch.mouthful > 0) | (touch.mauling > 0) | (touch.stabbing > 0)
    doing = (attacking, wound / toughness(body, config), _fullness(world.spores.load, body, config))
    spores = world.spores._replace(
        wound=wound,
        muscle=jnp.clip(muscle, 0, 1),
        tired=jnp.clip(tired, 0, 1),
        touch=touch,
        squirting=_squirting(body, spores.motion.tank, action, config),
        look=look,
        sights=look_out(body, world.spores.motion, awake, genes.hue, look, doing, near, solid, config),
        energy=energy,
        awake=awake,
        age=spores.age + config.steps_per_decision,
        resting=jnp.where(awake, 0, spores.resting + config.steps_per_decision + hurried),
        eaten=spores.eaten + eaten,
        scavenged=scavenged,
        reward=config.reward_scale * gained,  # also when full, and not counting growth, which it does not choose
        mind=minds,
    )
    mouthful = touch.mouthful
    amounts = (eaten, scavenged, jnp.maximum(mouthful, 0), jnp.maximum(-mouthful, 0), touch.stabbing, rich)
    tally = world.tally._replace(traded=world.tally.traded + jnp.stack([(part * spores.alive).sum() for part in amounts]))
    spores, tally, hall, left, fat = die(spores, tally, world.hall, config)
    spilled = spores.load * ~spores.alive[:, None]
    place = spores.motion.position
    carcass = world.carcass + deposit(left + spilled[:, 1], place, config.ny, config.nx)
    fat = world.fat + deposit(fat, place, config.ny, config.nx)
    food = world.food + deposit(spilled[:, 0], place, config.ny, config.nx)
    spores = spores._replace(load=spores.load - spilled)
    spores, tally = reproduce(birth_key, spores, tally, action[:, N_NERVES + 2], config)
    return world._replace(food=food, carcass=carcass, fat=fat, spores=spores, tally=tally, hall=hall)


@partial(jax.jit, static_argnums=1)
def step_world(world: World, config: WorldConfig) -> World:
    """`advance`, compiled once and always the same way.

    Anything that must match a replay goes through this. Compiling `advance` inside a larger loop lets XLA order the
    arithmetic differently, and in a chaotic flow one different rounding becomes a different history.
    """
    return advance(world, config)
