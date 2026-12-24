"""The world: water, food, scent and spores, advanced together under the laws in `docs/laws.md`."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import MAX_RANGE, MAX_WIDTH, N_NERVES, N_PARTS, Body, Load, Motion, Pose, Push, direction, extent, half_axes, inertia_of, larder, mass, of_nerve, pose, push_at, rim, sharpness, sponge, strain_of, swim, to_nerves, turned
from sporeling.brain import ACTIONS, Mind, connections, decide
from sporeling.config import WorldConfig
from sporeling.contact import against, bite_and_stab, find_near, hold_on, limbs_apart, push_apart
from sporeling.display import change_look, shown_hue
from sporeling.genes import Genes, digestion, mutate, random_genes
from sporeling.grid import add_at, carry, deposit, sample
from sporeling.lbm import collide, equilibrium, moments, stream
from sporeling.life import HALL, Founders, Hall, Spores, Tally, die, full_grown, growth, lose_limbs, present_body, region_of, reproduce, reserve, settle, spent_share, stamina_left, stamina_room, toughness
from sporeling.senses import Tables, feel, look_out, tables

BITE_ANGLES: tuple[float, ...] = (-0.84, -0.42, 0.0, 0.42, 0.84)  # directions from the mouth in which a bite takes carcass, a wedge of 120 degrees
BITE_RINGS: int = 4  # places along each of them
DRIFT_STEPS: int = 2  # solver steps between movements of food and smells, which change slowly
STIRRING_MODES: tuple[tuple[int, int], ...] = ((1, 1), (2, -1), (-1, 2), (0, 2))  # whole waves across a region (x, y)

SPOT_TURNS: tuple[float, ...] = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.14)  # tried in turn if rock is in the way


class Suns(NamedTuple):
    """The sunlit spots, region by region, (regions * suns, ...)."""

    place: jax.Array  # (n, 2)
    heading: jax.Array  # where it drifts, and where the next one will brighten
    before: jax.Array  # (n, 2) where the one it took over from is
    left: jax.Array  # share of the light still there: 1 when a spot starts to hand over, 0 once it has


class World(NamedTuple):
    """Everything that changes."""

    f: jax.Array  # water, as lattice-Boltzmann distributions
    food: jax.Array
    dark_food: jax.Array  # a second food, which grows from waste in deep, dark water
    waste: jax.Array  # dissolved matter left when food is eaten
    nutrients: jax.Array  # dissolved matter that food grows from
    built: jax.Array  # body matter laid down by spores: it stays where it is put, slows water and stops spores
    carcass: jax.Array  # remains of dead spores
    fat: jax.Array  # energy in those remains, on top of what the matter itself gives
    smell: jax.Array  # given off by food
    dark_smell: jax.Array  # the same for dark food
    rot: jax.Array  # smell given off by carcasses, wounds and resting spores
    scent: jax.Array  # released by spores
    suns: Suns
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


def _spot_size(place: jax.Array, depth: jax.Array, config: WorldConfig) -> jax.Array:
    """Cells from the middle of a spot at each place, (n, 2), to where its light is 60% as strong: broad in shallow water, and small
    in deep water, where it stands for a vent."""
    return config.sun_size * (config.deep_spot + (config.shallow_spot - config.deep_spot) * (1 - sample(depth, place)))


def _light(suns: Suns, depth: jax.Array, config: WorldConfig) -> jax.Array:
    """Brightness of every cell, 0 to 1, from the round sunlit spots of its own region and a dim background, brighter the shallower the water.

    A spot that is moving shines at both its places, and the two shares of its light add up to 1.

    A spot at the edge of a region shines on across the opposite edge of the same region, as the whole world wraps.
    """
    y, x = jnp.meshgrid(jnp.arange(config.ny), jnp.arange(config.nx), indexing="ij")
    wide, high = region_size(config)
    region = region_of(jnp.stack([x, y], axis=-1), config)

    def shine(place: jax.Array, share: jax.Array) -> jax.Array:
        """Light of every spot of a cell's region if it were at `place`, (ny, nx, suns)."""
        middle, size, share = (part.reshape(-1, config.suns, *part.shape[1:])[region] for part in (place, _spot_size(place, depth, config), share))
        dx = (x[..., None] - middle[..., 0] + wide / 2) % wide - wide / 2
        dy = (y[..., None] - middle[..., 1] + high / 2) % high - high / 2
        return share * jnp.exp(-(dx**2 + dy**2) / (2 * size**2))

    spots = (shine(suns.place, 1 - suns.left) + shine(suns.before, suns.left)).max(axis=-1)
    background = config.daylight * (1 - depth)
    return background + (1 - background) * config.sun_light * spots


def _wander(key: jax.Array, suns: Suns, depth: jax.Array, solid: jax.Array, config: WorldConfig) -> Suns:
    """Move every sunlit spot for one decision, in a direction that drifts at random. It never leaves its region.

    Now and then a spot hands over: a new one brightens a little further on in the direction it was drifting, while it fades. So a
    patch cannot be waited at for ever, but a spore that follows the light, or its food, is led to the next. If there is rock at the
    new place, the spot turns, as little as it can, to where there is none.
    """
    keys = jax.random.split(key)
    count = suns.heading.shape[0]
    corner, size = _corners(jnp.arange(count) // config.suns, config), jnp.array(region_size(config), jnp.float32)
    heading = suns.heading + config.sun_turn * jax.random.normal(keys[0], (count,))
    step = config.sun_speed * config.steps_per_decision * direction(heading)
    place, before = (corner + (spot - corner + step) % size for spot in (suns.place, suns.before))
    left = jnp.maximum(suns.left - config.steps_per_decision / config.spot_fade, 0)

    headings = heading[:, None] + jnp.array(SPOT_TURNS)
    ahead = place[:, None] + config.spot_hop * _spot_size(place, depth, config)[:, None, None] * direction(headings)
    ahead = corner[:, None] + (ahead - corner[:, None]) % size
    free = jnp.argmax(sample(solid, ahead) < 0.5, axis=1)[:, None]
    # one that is still handing over does not start again
    moves = (left == 0) & (jax.random.uniform(keys[1], (count,)) < 1 / config.spot_stay)
    return Suns(
        place=jnp.where(moves[:, None], jnp.take_along_axis(ahead, free[..., None], axis=1)[:, 0], place),
        heading=jnp.where(moves, jnp.take_along_axis(headings, free, axis=1)[:, 0], heading),
        before=jnp.where(moves[:, None], place, before),
        left=jnp.where(moves, 1.0, left),
    )


def _found(key: jax.Array, founders: Founders, region: jax.Array, config: WorldConfig) -> tuple[Genes, jax.Array]:
    """Copies of the founders from each spore's region in turn, the first of each exact, the rest mutated, and the family of each.

    A region without founders of its own is settled from all the others.
    """
    n, regions = region.shape[0], config.regions_x * config.regions_y
    ours = founders.home % regions == jnp.arange(regions)[:, None]  # (regions, founders)
    order, count = jnp.argsort(~ours, axis=1, stable=True), ours.sum(axis=1)
    count = jnp.where(count == 0, founders.home.shape[0], count)[region]
    turn = jnp.arange(n) // regions  # how many places of the same region come before this one
    source = order[region, turn % count]
    copies = jax.tree.map(lambda gene: gene[source], founders.genes)
    changed = jax.vmap(mutate, in_axes=(0, 0, None))(jax.random.split(key, n), copies, config)
    exact = turn < count
    genes = jax.tree.map(lambda a, b: jnp.where(exact.reshape(-1, *[1] * (a.ndim - 1)), a, b), copies, changed)
    return genes, founders.family[source]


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
    spots = jax.random.uniform(keys[1], (regions * config.suns, 3)) * jnp.append(size, 2 * jnp.pi)
    lit = spots[:, :2] + _corners(jnp.arange(regions * config.suns) // config.suns, config)
    suns = Suns(place=lit, heading=spots[:, 2], before=lit, left=jnp.zeros(regions * config.suns))
    light = _light(suns, depth, config) * ~solid
    food = jnp.minimum(light * config.matter / (2 * light.mean()), 1.0)  # about half the matter starts as food
    here = jnp.arange(n) < config.start_spores
    if founders is None:
        genes, family = random_genes(keys[3], n, config), jnp.arange(n, dtype=jnp.int32)
    else:
        genes, family = _found(keys[3], founders, region, config)
    spores = settle(
        keys[2],
        genes,
        _corners(region, config) + jax.random.uniform(keys[4], (n, 2)) * size,
        0.0 * here,
        jnp.zeros((), dtype=jnp.int32),
    )
    # a spread of ages, or the founders would all die of old age together
    age = jax.random.randint(keys[5], (n,), 0, config.lifespan // 2 + 1)
    spores = spores._replace(alive=here, awake=here, age=age, born_at_age=age, family=family)
    spores = spores._replace(flesh=config.start_growth * full_grown(spores, config) * here)
    spores = spores._replace(energy=config.start_energy * reserve(present_body(spores, config), config) * here)
    nutrients = config.matter - food.mean() - spores.flesh.sum() / food.size
    none = jnp.zeros((), dtype=jnp.int32)
    world = World(
        f=equilibrium(jnp.ones((config.ny, config.nx)), *(config.start_flow * velocity * ~solid)),
        food=food,
        nutrients=jnp.full_like(food, jnp.maximum(nutrients, 0.0)),
        carcass=jnp.zeros_like(food),
        fat=jnp.zeros_like(food),
        dark_food=jnp.zeros_like(food),
        waste=jnp.zeros_like(food),
        built=jnp.zeros_like(food),
        smell=food,
        dark_smell=jnp.zeros_like(food),
        rot=jnp.zeros_like(food),
        scent=jnp.zeros((config.ny, config.nx)),
        suns=suns,
        light=light,
        solid=solid,
        way_out=way_out,
        depth=depth,
        flow=flow,
        stirring_phase=phase,
        spores=spores,
        tally=Tally(here.sum(), family.max() + 1, none, none, none, none, none, jnp.zeros(6)),
        hall=Hall(
            jnp.full((regions, HALL), -1.0),
            jax.tree.map(lambda gene: jnp.resize(gene, (regions, HALL, *gene.shape[1:])), spores.genes),
            jnp.zeros((regions, HALL), dtype=jnp.int32),
        ),
        key=keys[6],
        time=none,
    )
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, leaf.dtype), world)  # fixed types, so it is compiled for only once


def vorticity(ux: jax.Array, uy: jax.Array) -> jax.Array:
    """Local spin of the water, anticlockwise positive."""
    return (jnp.roll(uy, -1, 1) - jnp.roll(uy, 1, 1) - jnp.roll(ux, -1, 0) + jnp.roll(ux, 1, 0)) / 2


def solidity(built: jax.Array, config: WorldConfig) -> jax.Array:
    """How solid built matter makes each cell, 0 to 1: it slows water, pushes trunks out and blocks sight."""
    return built / (built + config.built_half)


def summer(time: jax.Array, config: WorldConfig) -> jax.Array:
    """Light of the season, 1 in midsummer, when every world begins."""
    return 1 - config.season * (1 - jnp.cos(2 * jnp.pi * (time % config.year) / config.year)) / 2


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
        (world.smell, world.dark_smell, world.rot, world.scent),
        (world.food, world.dark_food, world.carcass),
        world.light,
        spores.water_push,
        spores.wound / toughness(body, config),
        (spores.energy / full, spores.tired, spores.muscle, growth(spores, config)),
        shown_hue(spores.genes.hue, spores.look),
        config,
    )


def sorted_senses(world: World, felt: jax.Array, config: WorldConfig) -> Tables:
    """What `sense` gives, as the lists a brain takes in."""
    return tables(felt, present_body(world.spores, config), world.spores.motion, touching(world.spores), config)


def touching(spores: Spores) -> jax.Array:
    """Which parts have their tip against something, 0 or 1."""
    return (spores.tip_on >= 0).astype(jnp.float32)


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


def _asked(action: jax.Array, name: str) -> jax.Array:
    """What every spore wants of one of `ACTIONS`, -1 to 1."""
    return action[:, ACTIONS.index(name)]


def _trunk_on_solid(body: Body, motion: Motion, solid: jax.Array, way_out: jax.Array, built: jax.Array, config: WorldConfig) -> Push:
    """Push of rock and built matter on every trunk, at each place where its edge is in them."""
    offset, facing, share = rim(body, motion)
    points = motion.position[:, None] + offset
    out = jnp.stack([sample(part, points) for part in way_out], axis=-1)
    push = (sample(solid, points) / points.shape[1])[..., None] * out
    if config.build_rate > 0:
        push -= (sample(built, points) * share)[..., None] * facing
    return push_at(config.rock_push * push, offset)


def _limbs_on_solid(body: Body, motion: Motion, limbs: Pose, firm: jax.Array, cling: jax.Array, config: WorldConfig) -> Load:
    """What the middle and then the tip of every part bear from rock and built matter.

    `firm` is (ny, nx, 3): how solid each cell is and the way out of it. It pushes limbs out, and tips that hold it with glue, as
    firmly as `cling`, (n, N_PARTS), are slowed to a stop, so a spore can hang on, swing round its hold or pull itself along.
    """
    places = jnp.concatenate([limbs.middle, limbs.tip], axis=1)
    inside = sample(firm, motion.position[:, None] + places) * jnp.tile(body.size > 0, 2)[..., None]
    heavy, stiff = mass(body)[:, None], inertia_of(body, limbs, config)[:, None]
    yielding = 1 / heavy + (places**2).sum(axis=-1) / stiff  # how far a push at each place moves that place
    out = 0.5 * config.rock_push * inside[..., :1] * inside[..., 1:]
    # many limbs on a light trunk could throw it further than they reach into the rock, so they share the push (see `swim`)
    out /= 1 + (0.5 * config.rock_push * inside[..., 0] * yielding).sum(axis=1)[:, None, None]
    hold = 0.3 * heavy * cling
    hold /= 1 + (hold * yielding[:, N_PARTS:]).sum(axis=1, keepdims=True)
    speed = motion.velocity[:, None] + motion.spin[:, None, None] * turned(limbs.tip) + limbs.tip_moving
    stiffness = 0.5 * config.rock_push * inside[..., 0]
    return Load(out.at[:, N_PARTS:].add(-hold[..., None] * speed), stiffness, jnp.zeros_like(stiffness).at[:, N_PARTS:].set(hold))


def _firm(stone: jax.Array, way_out: jax.Array, thick: jax.Array) -> jax.Array:
    """How solid every cell is, from rock or built matter, and the way out of it, (ny, nx, 3)."""
    slope = -jnp.stack([jnp.roll(thick, -1, 1) - jnp.roll(thick, 1, 1), jnp.roll(thick, -1, 0) - jnp.roll(thick, 1, 0)]) / 2
    out = jnp.where(stone > 0, way_out, slope / (jnp.linalg.norm(slope, axis=0) + 0.05))
    return jnp.concatenate([jnp.maximum(stone, thick)[None], out]).transpose(1, 2, 0)


def _move_and_flow(world: World, action: jax.Array, pace: jax.Array, grip: jax.Array, config: WorldConfig) -> tuple[World, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance water, food, smells and spores by one decision's worth of solver steps.

    `pace` is of each spore's life, 0 to 1, and `grip` how firmly each part sticks to what it touches, (n, N_PARTS). Also returns
    the work limbs and jets did, and on average how fast water passed each part and the trunk and how hard it pushed each part, (n, N_PARTS, 2).
    """
    effort = action[:, :N_NERVES]
    phase = world.stirring_phase + config.current_change * config.steps_per_decision * jnp.array([1.0, -0.7, 0.5, -1.3])
    _, stirring = _stirring(config, phase, world.flow)
    omega = 1 / (3 * config.viscosity + 0.5)
    spores, solid = world.spores, world.solid
    near = find_near(spores.motion.position, spores.alive, config)
    body = present_body(spores, config)
    stone, thick = solid.astype(jnp.float32), solidity(world.built, config)
    strength = (1 + config.muscle_gain * spores.muscle) * (1 - config.tired_loss * spores.tired**3)  # full strength until stamina runs low
    hurt = jnp.clip(spores.wound / (config.lethal_wound * toughness(body, config)), 0, 1)
    strength *= (1 - config.wound_slow * hurt) * pace
    # wounds bleed, and a resting body gives itself away: both smell of flesh, as carcasses do
    flesh_smell = config.blood_smell * spores.wound + config.rest_smell * spores.flesh * ~spores.awake
    flesh_smell *= DRIFT_STEPS * config.smell_fade * spores.alive
    given = [DRIFT_STEPS * jnp.maximum(_asked(action, name), 0) for name in ("Fake food", "Fake dark food", "Fake flesh", "Scent")]
    given = [*(config.fake_smell * amount for amount in given[:3]), config.scent_release * given[3]]
    given[2] += flesh_smell
    cling = grip * (spores.tip_on == config.n_spores)
    firm, steer = _firm(stone, world.way_out, thick), _asked(action, "Steer")

    type Fields = tuple[jax.Array, ...]

    def drift(fields: Fields, ux: jax.Array, uy: jax.Array, place: jax.Array) -> Fields:
        """Move everything dissolved in the water, and let food grow and rot, for DRIFT_STEPS solver steps at once."""
        food, dark_food, waste, nutrients, carcass, fat, smell, dark_smell, rot, scent = fields
        ux, uy = (jnp.clip(DRIFT_STEPS * part, -0.15, 0.15) for part in (ux, uy))  # keeps `carry` within its limit
        moved = lambda field, spread: carry(field, ux, uy, DRIFT_STEPS * spread, solid)  # noqa: E731
        food, dark_food = moved(food, config.food_spread), moved(dark_food, config.food_spread)
        nutrients, waste = moved(nutrients, config.nutrient_spread), moved(waste, config.nutrient_spread)
        dark = 1 - world.light
        grown = config.food_growth * world.light * nutrients * jnp.maximum(1 - food, 0)
        lost = (config.food_decay + config.food_drift_decay * dark) * food
        deep = jnp.clip((world.depth - config.dark_depth) / (1 - config.dark_depth), 0, 1)  # the dark twin of a sunlit spot
        turned = config.dark_growth * dark * deep * waste * jnp.maximum(1 - dark_food, 0)
        faded = (config.food_decay + config.food_drift_decay * (1 - dark * deep)) * dark_food
        aged = config.waste_decay * waste
        fat = fat * (1 - DRIFT_STEPS * config.carcass_decay)  # the dead sink and lie where they fell
        rotted = config.carcass_decay * carcass
        fade = DRIFT_STEPS * config.smell_fade
        food, dark_food, carcass = food + DRIFT_STEPS * (grown - lost), dark_food + DRIFT_STEPS * (turned - faded), carcass - DRIFT_STEPS * rotted
        sources = (food, dark_food, config.carcass_smell * carcass)
        smells = [
            moved(smell, config.smell_spread) + fade * (source - smell) + deposit(amount, place, config.ny, config.nx)
            for smell, source, amount in zip((smell, dark_smell, rot), sources, given[:3], strict=True)
        ]
        scent = moved(scent, config.scent_spread) * (1 - DRIFT_STEPS * config.scent_fade) + deposit(given[3], place, config.ny, config.nx)
        nutrients += DRIFT_STEPS * (lost + faded + aged + rotted - grown)
        return food, dark_food, waste - DRIFT_STEPS * (turned + aged), nutrients, carcass, fat, *smells, scent

    type Moving = tuple[jax.Array, Fields, Motion, jax.Array, jax.Array, jax.Array, jax.Array]

    def one(number: int, state: Moving) -> Moving:
        f, fields, motion, work, jets, passing, pushed = state
        streamed = stream(f, solid)
        _, ux, uy = moments(streamed)
        limbs = pose(body, motion, config)
        pushes = [push_apart(body, motion.position, motion.heading, near, config), _trunk_on_solid(body, motion, stone, world.way_out, thick, config)]
        loads = [_limbs_on_solid(body, motion, limbs, firm, cling, config)]
        if config.stick_strength > 0:
            pull, held = hold_on(body, motion.position, motion.heading, limbs.tip, spores.tip_on, grip, config)
            loads.append(pull)
            pushes.append(held)
        if config.limb_push > 0:
            shove, shoved = limbs_apart(body, motion.position, motion.heading, limbs, near, config)
            loads.append(shove)
            pushes.append(shoved)
        load = Load(*(sum(parts) * spores.alive.reshape(-1, *[1] * (parts[0].ndim - 1)) for parts in zip(*loads, strict=True)))
        pushes.append(push_at(load.force, jnp.concatenate([limbs.middle, limbs.tip], axis=1)))
        contact = Push(sum(push.force for push in pushes), sum(push.torque for push in pushes))
        force = stirring
        if config.build_rate > 0:
            force = force - config.built_drag * thick * jnp.stack([ux, uy])
        motion, push, done, squirted, passed, on_limbs = swim(body, spores.alive, motion, limbs, effort, steer, ux, uy, contact, load, strength, config)
        fields = jax.lax.cond(number % DRIFT_STEPS == 0, drift, lambda kept, *_: kept, fields, ux, uy, motion.position)
        f = jnp.where(solid, f, collide(streamed, omega, force + push))
        return f, fields, motion, work + done, jets + squirted, passing + passed, pushed + on_limbs

    names = ("food", "dark_food", "waste", "nutrients", "carcass", "fat", "smell", "dark_smell", "rot", "scent")
    none = jnp.zeros(config.n_spores)
    start = (world.f, tuple(getattr(world, name) for name in names), spores.motion, none, none, jnp.zeros((config.n_spores, N_PARTS + 1)), jnp.zeros((config.n_spores, N_PARTS, 2)))
    f, fields, motion, work, jets, passing, pushed = jax.lax.fori_loop(0, config.steps_per_decision, one, start)
    moved = world._replace(
        f=f,
        **dict(zip(names, fields, strict=True)),
        stirring_phase=phase,
        spores=world.spores._replace(motion=motion),
        time=world.time + config.steps_per_decision,
    )
    return moved, work, jets, passing / config.steps_per_decision, pushed / config.steps_per_decision


def _squirting(body: Body, tank: jax.Array, action: jax.Array, config: WorldConfig) -> jax.Array:
    """Which jets were at work: those that had water when their nerve asked for it."""
    asked = (action[:, :N_NERVES] > config.squirt_at) & (tank > 1e-3)
    return of_nerve(asked, body) & (body.jet * body.size > 0.1)


def _take(field: jax.Array, points: jax.Array, reach: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """What is left of a field after every spore ate at its points, (n, k, 2), and how much each got.

    `reach` is how much it takes at each point per unit of food there, (n, k). Where several want more than there is, all get the
    same share.
    """
    bite = reach * sample(field, points)
    wanted = deposit(bite, points, config.ny, config.nx)
    share = jnp.minimum(1.0, field / jnp.maximum(wanted, 1e-12))
    return field - wanted * share, (bite * sample(share, points)).sum(axis=1)


def _spread_out(body: Body, motion: Motion, middle: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Seven points that stand for an area as wide as the trunk round `middle`, and the area each stands for."""
    turn = jnp.broadcast_to(2 * jnp.pi * jnp.arange(6) / 6, (middle.shape[0], 6))
    around = 0.67 * extent(body, turn)[..., None] * direction(motion.heading[:, None] + turn)
    points = middle[:, None] + jnp.concatenate([jnp.zeros_like(around[:, :1]), around], axis=1)
    return points, jnp.broadcast_to((mass(body) / points.shape[1])[:, None], points.shape[:2])


def skin(world: World, passing: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Where each spore takes in food from the water, (n, k, 2), and the area at work at each place.

    Food comes to skin with the water that passes it, and a trickle by itself. A trunk takes in food where armour does not cover it,
    and limbs with their soaking tissue. `passing` is how fast water passes each part and, last, the trunk.
    """
    body, motion = present_body(world.spores, config), world.spores.motion
    fed = config.trickle + (1 - config.trickle) * passing / (passing + config.flow_half)
    points, area = _spread_out(body, motion, motion.position)
    area = area * ((1 - body.armour) * fed[:, -1])[:, None]
    nets = config.soak_gain * sponge(body) * fed[:, :-1]
    middles = motion.position[:, None] + pose(body, motion, config).middle
    return jnp.concatenate([points, middles], axis=1), jnp.concatenate([area, nets], axis=1) * world.spores.alive[:, None]


def _jaws(body: Body, motion: Motion, lips: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Places in the wedge in front of each mouth that a bite reaches, (n, k, 2), and the area each stands for."""
    wide = config.tear_reach / BITE_RINGS
    far = jnp.repeat((jnp.arange(BITE_RINGS) + 0.5) * wide, len(BITE_ANGLES))
    way = direction(motion.heading[:, None] + jnp.tile(jnp.array(BITE_ANGLES), BITE_RINGS))
    area = far * wide * (BITE_ANGLES[1] - BITE_ANGLES[0])
    return lips[:, None] + far[:, None] * way, jnp.broadcast_to(area, (body.radius.shape[0], area.shape[0]))


class Meal(NamedTuple):
    """What each spore ate in one decision, in matter unless it says otherwise."""

    light: jax.Array
    dark: jax.Array
    flesh: jax.Array  # carcass
    built: jax.Array
    rich: jax.Array  # energy the dead had left
    grown: jax.Array  # body built from all of it


def _eat(world: World, passing: jax.Array, pace: jax.Array, bite: jax.Array, config: WorldConfig) -> tuple[World, Meal]:
    """Let every spore eat, for one decision: food at its skin, see `skin`, and carcasses and built matter at its mouth.

    `bite`, 0 to 1, is how hard each chooses to bite. That also tears at carcasses a little way in front of the mouth, much faster than
    eating without biting. A bite nobody chose does nothing here, so a collapsed spore gets only what its mouth is on.

    A share of all it eats builds the body, a small one of food and more of flesh, until it is full-grown. The rest goes straight back
    to the water: what is left of light food partly as waste, which dark food grows from, and all else as nutrients. Building costs more
    energy than a carcass gives, or eating the dead could feed a population without light.
    """
    spores, steps = world.spores, config.steps_per_decision
    body, motion = present_body(spores, config), spores.motion
    places, area = skin(world, passing, config)
    reach = config.bite * steps * pace[:, None] * area
    food, light = _take(world.food, places, reach, config)
    dark_food, dark = _take(world.dark_food, places, reach, config)

    # a full spore leaves the rest of a carcass for later, and one with a gut for plants hardly touches it
    appetite = jnp.clip(10 * (1 - spores.energy / reserve(body, config)), 0, 1) * digestion(spores.genes.gut, config)[:, 2] * pace
    lips = motion.position + half_axes(body)[0][:, None] * direction(motion.heading)
    around, area = _spread_out(body, motion, lips)
    gulp = config.carcass_bite * steps * (appetite * spores.alive)[:, None] * area
    ahead, wedge = _jaws(body, motion, lips, config)
    torn = config.carcass_tear * steps * (appetite * bite * body.jaw * spores.alive)[:, None] * wedge
    reached, pulled = jnp.concatenate([around, ahead], axis=1), jnp.concatenate([gulp, torn], axis=1)
    carcass, flesh = _take(world.carcass, reached, pulled, config)
    fat, rich = _take(world.fat, reached, pulled, config)
    built, crumbs = _take(world.built, around, gulp, config)

    room = jnp.maximum(full_grown(spores, config) - spores.flesh, 0)
    grown = jnp.minimum(config.growth_share * (light + dark) + config.meat_growth * (flesh + crumbs), room)
    eaten = light + dark + flesh + crumbs
    wasted = config.useful_waste * (light - grown * light / jnp.maximum(eaten, 1e-12))
    dissolved = (1 - (1 - config.built_decay) ** steps) * built
    world = world._replace(
        food=food,
        dark_food=dark_food,
        carcass=carcass,
        fat=fat,
        built=built - dissolved,
        waste=world.waste + deposit(wasted, motion.position, config.ny, config.nx),
        nutrients=world.nutrients + deposit(eaten - grown - wasted, motion.position, config.ny, config.nx) + dissolved,
        spores=spores._replace(flesh=spores.flesh + grown),
    )
    return world, Meal(light, dark, flesh, crumbs, rich, grown)


def choking(world: World, config: WorldConfig) -> jax.Array:
    """Wound per step that thick scent gives each spore, less the more tolerance it was born with."""
    thick = jnp.maximum(sample(world.scent, world.spores.motion.position) - config.harm_at, 0)
    return config.harm * thick * (1 - world.spores.genes.tolerance) * present_body(world.spores, config).radius ** 2 * world.spores.alive


def _build(world: World, wish: jax.Array, config: WorldConfig) -> World:
    """Lay down matter of the body behind it, as hard stuff. The energy it took to grow that matter is spent."""
    spores = world.spores
    body, motion = present_body(spores, config), spores.motion
    spare = jnp.maximum(spores.flesh - config.build_least * full_grown(spores, config), 0) * spores.awake
    laid = jnp.minimum(config.build_rate * config.steps_per_decision * jnp.maximum(wish, 0) * spores.flesh, spare)
    behind = motion.position - (half_axes(body)[0] + 0.5)[:, None] * direction(motion.heading)
    return world._replace(built=world.built + deposit(laid, behind, config.ny, config.nx), spores=spores._replace(flesh=spores.flesh - laid))


def _hold(world: World, wish: jax.Array, config: WorldConfig) -> jax.Array:
    """How firmly each part sticks to what its tip touches, (n, N_PARTS). A spore has at most one full grip to share out."""
    spores = world.spores
    body = present_body(spores, config)
    grip = (config.stick_strength > 0) * jnp.minimum(3 * body.glue, 1) * (body.size > 0) * jnp.maximum(wish, 0)[:, None] * (spores.tip_on >= 0)
    return grip / jnp.maximum(grip.sum(axis=1, keepdims=True), 1)


def _partners(spores: Spores, sticky: jax.Array, config: WorldConfig) -> jax.Array:
    """The place of a spore each is stuck to by glue, its own or the other's, or its own place."""
    n, own = config.n_spores, jnp.arange(config.n_spores)
    stuck = sticky & (spores.tip_on >= 0) & (spores.tip_on < n)
    holds = jnp.where(stuck, spores.tip_on, -1).max(axis=1)
    held_by = jnp.full(n, -1).at[jnp.where(stuck, spores.tip_on, n)].max(jnp.broadcast_to(own[:, None], stuck.shape), mode="drop")
    found = jnp.where(holds >= 0, holds, held_by)
    return jnp.where((found >= 0) & spores.alive[found], found, own)


def advance(world: World, config: WorldConfig) -> World:
    """One decision: every awake spore senses, learns and acts, then the world moves on."""
    key, action_key, birth_key, sun_key = jax.random.split(world.key, 4)
    suns = _wander(sun_key, world.suns, world.depth, world.solid, config)
    world = world._replace(suns=suns, light=_light(suns, world.depth, config) * ~world.solid * summer(world.time, config))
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

    pace = jnp.where(spores.awake, 1 - (1 - config.slowest) * jnp.maximum(_asked(action, "Slow"), 0), config.slowest)

    store = stamina_left(world.spores, config)
    grip = _hold(world, _asked(action, "Stick"), config)
    held = add_at((config.n_spores + 1,), jnp.where(spores.tip_on < 0, config.n_spores, spores.tip_on), grip)[:-1]
    world, work, jets, passing, water_push = _move_and_flow(world._replace(key=key), action, pace, grip, config)
    bite = jnp.maximum(_asked(action, "Bite"), 0) * pace
    world, meal = _eat(world, passing, pace, bite, config)
    eaten, scavenged, rich, built = meal.light + meal.dark, meal.flesh, meal.rich, meal.grown
    if config.build_rate > 0:
        world = _build(world, _asked(action, "Build"), config)
    body, solid, thick = present_body(world.spores, config), world.solid.astype(jnp.float32), solidity(world.built, config)
    motion = world.spores.motion
    near = find_near(motion.position, spores.alive, config)
    touch, limbs_torn = bite_and_stab(body, motion, spores.awake, bite, near, config)
    if config.sever > 0:
        spores, stumps = lose_limbs(world.spores, limbs_torn, config)
        world = world._replace(spores=spores, carcass=world.carcass + deposit(stumps, motion.position, config.ny, config.nx))
        body = present_body(spores, config)
    spores = world.spores
    sticky = (body.glue * jnp.maximum(_asked(action, "Stick"), 0)[:, None] > 0.02) & (config.stick_strength > 0)
    tips = motion.position[:, None] + pose(body, motion, config).tip
    in_solid = jnp.maximum(sample(solid, tips), sample(thick, tips)) > 0.5
    tip_on = against(body, motion, tips, in_solid, near, spores.tip_on, sticky, spores.alive, config)

    pressed, out = _against_rock(body, motion, solid, world.way_out)
    heading = motion.heading
    rock = -jnp.stack([(out * direction(heading)).sum(axis=1), (out * direction(heading + jnp.pi / 2)).sum(axis=1)], axis=1)
    touch = touch._replace(side=touch.side + rock, held=held)
    look = change_look(spores.look, jnp.stack([_asked(action, "Colour"), _asked(action, "Pattern")], axis=1), spores.awake, config)
    touch = touch._replace(torn=touch.torn + config.steps_per_decision * choking(world, config))

    strain = strain_of(body, action[:, :N_NERVES])
    area, full = body.radius**2, reserve(body, config)
    tissue = config.limb_muscle_upkeep * body.muscle + config.spike_upkeep * sharpness(body) + config.jet_upkeep * body.jet
    tissue += config.soak_upkeep * body.soak + config.glue_upkeep * body.glue
    limbs = (body.size * (config.fin_upkeep + tissue) + config.fat_upkeep * larder(body)).sum(axis=1)
    upkeep = config.upkeep * area + limbs + config.jaw_upkeep * body.jaw
    upkeep += config.armour_upkeep * body.armour * area + config.muscle_upkeep * spores.muscle * area
    upkeep += config.nose_upkeep * body.nose.sum(axis=1)
    upkeep += config.eye_upkeep * (body.eye_range / MAX_RANGE * (0.3 + 0.7 * body.eye_width / MAX_WIDTH)).sum(axis=1)
    upkeep += config.brain_cost * connections(genes.wiring) + config.tolerance_upkeep * genes.tolerance * area
    spent = (
        upkeep * pace  # a resting spore has the slowest pace there is
        + config.scent_cost * sum(jnp.maximum(_asked(action, name), 0) for name in ("Scent", "Fake food", "Fake dark food", "Fake flesh"))
        + config.bite_cost * bite
    )
    # a resting spore has nothing to heal with
    healed = jnp.minimum(spores.wound * (1 - (1 - config.healing) ** config.steps_per_decision) * pace, spores.energy) * spores.awake
    strokes = (config.work_cost + config.sprint_cost * strain**2) * work + config.work_cost * jets
    gets = digestion(genes.gut, config)
    gained = (
        gets[:, 0] * config.energy_per_food * meal.light
        + gets[:, 1] * config.energy_per_dark * meal.dark
        + config.energy_per_carcass * scavenged
        + config.energy_per_built * meal.built
        + rich
        - config.steps_per_decision * spent
        - strokes
        - config.look_cost * jnp.abs(look - spores.look).sum(axis=1)
        - healed
    )
    gained = gained * spores.alive

    # ---- stamina: strokes use it first, and it is filled from energy, so the two together change by `gained` less growth ----
    steps = config.steps_per_decision
    drawn = jnp.minimum(strokes, store)
    energy = spores.energy + gained + drawn - config.growth_energy * built
    drawn += jnp.clip(-energy, 0, store - drawn)  # without energy, staying alive uses up stamina as well
    energy = jnp.maximum(spores.energy + gained + drawn - config.growth_energy * built, 0)
    room = stamina_room(body, config)
    rate = config.refill * pace * (1 + config.muscle_gain * spores.muscle) / (1 + config.armour_tiring * body.armour)
    filled = jnp.minimum(jnp.minimum(steps * rate * room, room - store + drawn), energy) * spores.awake
    store = store - drawn + filled
    energy = jnp.minimum(energy - filled, full)
    wound = (spores.wound - healed + touch.torn) * spores.alive

    # ---- strength ----
    rate = jnp.where(strain > spores.muscle, config.muscle_train, config.muscle_fade)
    muscle = spores.muscle + steps * rate * (strain - spores.muscle)

    was_awake = spores.awake
    awake = jnp.where(was_awake, energy + store > 0, energy >= config.wake_energy * full) & spores.alive
    hurried = (config.mauling * touch.mauled / (max(config.bite_strength, 1e-12) * area)).astype(jnp.int32)
    beating = strain * spores.awake * pace
    spores = world.spores._replace(
        wound=wound,
        muscle=jnp.clip(muscle, 0, 1),
        tired=spent_share(store, body, config),
        touch=touch,
        tip_on=tip_on,
        squirting=_squirting(body, spores.motion.tank, action, config),
        look=look,
        sights=look_out(body, motion, genes.hue, look, beating, near, solid, thick, world.carcass, config),
        water_push=jnp.stack([(water_push * direction(turn)[:, None]).sum(axis=-1) for turn in (heading, heading + jnp.pi / 2)], axis=-1),
        energy=energy,
        awake=awake,
        age=spores.age + config.steps_per_decision,
        resting=jnp.where(awake, 0, spores.resting + config.steps_per_decision + hurried),
        eaten=spores.eaten + eaten,
        scavenged=scavenged,
        reward=config.reward_scale * gained,  # also when full, and not counting growth, which it does not choose
        mind=minds,
    )
    amounts = (meal.light, scavenged, touch.mouthful, meal.dark, touch.stabbing, rich)
    tally = world.tally._replace(traded=world.tally.traded + jnp.stack([(part * spores.alive).sum() for part in amounts]))
    spores, tally, hall, left, fat = die(spores, tally, world.hall, config)
    place = spores.motion.position
    carcass = world.carcass + deposit(left, place, config.ny, config.nx)
    fat = world.fat + deposit(fat, place, config.ny, config.nx)
    spores, tally = reproduce(birth_key, spores, tally, _asked(action, "Divide"), _partners(spores, sticky, config), config)
    return world._replace(carcass=carcass, fat=fat, spores=spores, tally=tally, hall=hall)


@partial(jax.jit, static_argnums=1)
def step_world(world: World, config: WorldConfig) -> World:
    """`advance`, compiled once and always the same way.

    Anything that must match a replay goes through this. Compiling `advance` inside a larger loop lets XLA order the
    arithmetic differently, and in a chaotic flow one different rounding becomes a different history.
    """
    return advance(world, config)
