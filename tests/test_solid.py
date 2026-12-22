"""Limbs against rock and built matter: they are stopped, turn the body, and can hold on."""

import jax
import jax.numpy as jnp
import numpy as np

from plain import PLAIN
from sporeling.body import N_NERVES, N_PARTS, pose
from sporeling.brain import ACTIONS
from sporeling.config import WorldConfig
from sporeling.grid import sample
from sporeling.lbm import equilibrium
from sporeling.world import World, _move_and_flow, create

CONFIG = WorldConfig(
    **(PLAIN | dict(regions_x=1, regions_y=1, nx=48, ny=48, n_spores=16, start_spores=1, rocks=0, current=0.0, start_growth=1.0, stick_strength=0.05, build_rate=2e-4))
)
WALL = 30  # first column of rock, which is 12 columns thick
MOVE = jax.jit(lambda world, action, grip: _move_and_flow(world, action, jnp.ones(CONFIG.n_spores), grip, CONFIG)[:2])


def beside_wall(x: float, place: float, muscle: float = 0.0, speed: float = 0.0, built: bool = False) -> World:
    """One round spore of radius 1 facing the wall, with a single stiff limb of 2.5 cells growing `place` radians to the left of its nose."""
    world, n = create(jax.random.key(0), CONFIG), CONFIG.n_spores
    none, still = jnp.zeros((n, N_PARTS)), jnp.zeros((CONFIG.ny, CONFIG.nx))
    first = lambda value: none.at[:, 0].set(value)  # noqa: E731
    column = jnp.broadcast_to(jnp.arange(CONFIG.nx), still.shape)
    wall = (column >= WALL) & (column < WALL + 12)
    body = world.spores.body._replace(
        radius=jnp.ones(n), length=jnp.ones(n), armour=jnp.zeros(n), parent=none.astype(int) - 1, place=first(place), lean=none, size=first(2.5), width=first(0.2),
        muscle=first(muscle), hard=first(1 - muscle), fat=none, soak=none, glue=none, jet=none, side=first(1.0), lag=none, steer=none, flap=none, nerve=none.astype(int),
    )  # fmt: skip
    motion = world.spores.motion._replace(
        position=jnp.full((n, 2), 24.0).at[:, 0].set(x), velocity=jnp.zeros((n, 2)).at[:, 0].set(speed), heading=jnp.zeros(n), spin=jnp.zeros(n), beat=jnp.zeros((n, N_NERVES)), angle=none, rate=none
    )
    solid = still if built else wall
    return world._replace(
        f=equilibrium(still + 1, still, still), solid=solid.astype(bool), built=2.0 * wall * built,
        way_out=jnp.stack([jnp.where(column < WALL + 6, -1.0, 1.0), still]),
        spores=world.spores._replace(body=body, motion=motion, flesh=0 * world.spores.flesh + 10, tip_on=world.spores.tip_on.at[:, 0].set(n)),
    )  # fmt: skip


def follow(world: World, decisions: int, effort: float = 0.0, grip: float = 0.0) -> tuple[np.ndarray, World, float]:
    """Path of the tip, the world at the end, and the work done."""
    action = jnp.zeros((CONFIG.n_spores, len(ACTIONS))).at[:, :N_NERVES].set(effort)
    held, tips, work = jnp.zeros((CONFIG.n_spores, N_PARTS)).at[:, 0].set(grip), [], 0.0
    for _ in range(decisions):
        world, done = MOVE(world, action, held)
        tips.append(world.spores.motion.position[0] + pose(world.spores.body, world.spores.motion, CONFIG).tip[0, 0])
        work += float(done[0])
    return np.array(tips), world, work


def test_a_limb_is_stopped_by_rock_and_by_built_matter_and_turns_the_body() -> None:
    for built in (False, True):
        tips, end, _ = follow(beside_wall(27.0, 0.5, speed=0.08, built=built), 25)
        free, _, _ = follow(beside_wall(17.0, 0.5, speed=0.08, built=built), 25)
        assert free[:, 0].max() - 17 + 27 > WALL + 0.8  # it would have gone well in
        assert tips[:, 0].max() < WALL + 0.6, tips[:, 0].max()
        assert float(end.spores.motion.heading[0]) % (2 * np.pi) > 0.02  # pushed back at its left, it turns left


def test_a_limb_levers_the_body_off_rock_and_muscle_pays_for_it() -> None:
    # run backwards, the rhythm starts with a stroke towards the wall
    _, pushed, against_rock = follow(beside_wall(28.0, 0.9, muscle=1.0), 6, effort=-0.5)
    _, alone, in_water = follow(beside_wall(17.0, 0.9, muscle=1.0), 6, effort=-0.5)
    assert float(pushed.spores.motion.position[0, 0]) - 28 < float(alone.spores.motion.position[0, 0]) - 17 - 0.4
    assert against_rock > 1.1 * in_water


def test_a_held_tip_stays_while_the_body_swings_round_it() -> None:
    held, end, _ = follow(beside_wall(26.4, 0.0, muscle=1.0), 20, effort=0.3, grip=1.0)
    loose, _, _ = follow(beside_wall(17.0, 0.0, muscle=1.0), 20, effort=0.3)
    wander = lambda tips: float(np.linalg.norm(tips - tips[0], axis=1).max())  # noqa: E731
    assert wander(held) < 0.5 * wander(loose)
    assert float(sample(end.solid.astype(jnp.float32), end.spores.motion.position)[0]) < 0.5
