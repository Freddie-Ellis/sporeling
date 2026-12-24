"""Bodies: a trunk with limbs of jointed parts, moved only by forces measured from the water around them.

A body has up to N_PARTS parts, each growing on the trunk or on the tip of another part (`plan.py` says how genes lay them
out). No part has a job. Each is a piece with a length, a width and a tissue, and these laws decide what it does. Every part hangs on
a springy joint. Its muscle turns that joint with limited strength, and the water, whatever it touches and the parts beyond it turn
it too, so how far and how fast it swings is an outcome, not a setting. Width gives a part a hold on the water, and hardness makes
its joint stiff and, on a narrow piece, its tip sharp. A soft blade can have hairs hinged on one side, which open when water pushes
from one way and fold when it pushes from the other. The force on it is drag, from its speed relative to the water. So swimming
speed, turning and effort all follow from the shape of the body and the local flow.

Masses and forces are per unit depth, in lattice units, with the density of water equal to 1.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.config import WorldConfig
from sporeling.grid import deposit, sample, soften

N_PARTS: int = 12  # most parts of one body
MAX_DEPTH: int = 4  # most parts in a line from the trunk to a tip
N_NERVES: int = 6  # separate drives a brain has; each moves every part wired to it
N_SENSORS: int = 6
N_EYES: int = 4
N_RIM: int = 8  # points on the trunk where drag acts
MIN_RADIUS, MAX_RADIUS = 0.7, 2.0
MIN_LENGTH, MAX_LENGTH = 1.0, 2.5
MIN_PART, MAX_FIN = 0.05, 2.5  # length of one part, cells
MAX_REACH: float = MAX_RADIUS * MAX_LENGTH**0.5 + MAX_FIN  # furthest a tip can be from the middle of the trunk
MIN_WIDTH, MAX_WIDTH, MAX_RANGE = 0.15, 1.5, 10.0  # of an eye: radians each side of its middle, and cells
MIN_JAW, MAX_JAW = 0.3, 6.0
MAX_ARMOUR: float = 0.9


class Body(NamedTuple):
    """The shape of each spore, fixed for life apart from growing. Angles are from the heading, anticlockwise."""

    radius: jax.Array  # (n,) of a round trunk with the same area
    length: jax.Array  # (n,) how many times longer than wide the trunk is, nose to tail
    jaw: jax.Array  # (n,) bite strength; 1 is ordinary
    armour: jax.Array  # (n,) share of bites and stabs it stops
    sensor_place: jax.Array  # (n, N_SENSORS) of each nose
    nose: jax.Array  # (n, N_SENSORS) strength, 0 to 1
    nose_on: jax.Array  # (n, N_SENSORS) part whose tip carries it, or -1 for the trunk
    eye_place: jax.Array  # (n, N_EYES) where each eye looks
    eye_width: jax.Array  # (n, N_EYES) half its angle of view
    eye_range: jax.Array  # (n, N_EYES) 0 means no eye
    # ---- parts, all (n, N_PARTS); a part always comes after the one it grows on ----
    parent: jax.Array  # part it grows on, or -1 for the trunk
    place: jax.Array  # angle round the trunk where it is attached, if it is
    lean: jax.Array  # angle between it and straight out from the trunk, or from the direction of its parent
    size: jax.Array  # length; 0 means no part
    width: jax.Array  # 0 is a needle, 1 a broad blade
    muscle: jax.Array  # share of its tissue that is muscle; this and the next five add up to 1
    hard: jax.Array
    fat: jax.Array
    soak: jax.Array  # takes in food from the water
    glue: jax.Array  # holds what the tip touches, when the spore wants it to
    jet: jax.Array  # share that is hollow and squirts water; always 0 unless `jets` is on
    flap: jax.Array  # -1 to 1: which way its hairs give, and how far; 0 holds the water alike both ways
    side: jax.Array  # 1 on the left and -1 on the right of a mirrored pair, which sweep opposite ways
    lag: jax.Array  # how far it beats behind its nerve, radians
    steer: jax.Array  # how far it bends when the spore steers, -1 to 1
    nerve: jax.Array  # which nerve drives it


class Motion(NamedTuple):
    """How each spore is moving."""

    position: jax.Array  # (n, 2)
    velocity: jax.Array  # (n, 2)
    heading: jax.Array  # (n,)
    spin: jax.Array  # (n,) radians per step
    beat: jax.Array  # (n, N_NERVES) phase of the rhythm of each nerve
    tank: jax.Array  # (n, N_NERVES) how full the jets on each nerve are, 0 to 1
    bend: jax.Array  # (n,) how far it is steering, -1 to 1
    angle: jax.Array  # (n, N_PARTS) of each joint, from where it rests
    rate: jax.Array  # (n, N_PARTS) radians per step that each joint turns


class Pose(NamedTuple):
    """Where the parts of each body are now, from the middle of its trunk but not turned back: all (n, N_PARTS, ...)."""

    angle: jax.Array  # direction each part points in
    root: jax.Array  # (n, N_PARTS, 2)
    middle: jax.Array  # (n, N_PARTS, 2)
    tip: jax.Array  # (n, N_PARTS, 2)
    moving: jax.Array  # (n, N_PARTS, 2) velocity of the middle relative to the trunk
    tip_moving: jax.Array  # (n, N_PARTS, 2) the same of the tip


class Load(NamedTuple):
    """What touching does to the middle and then the tip of every part, (n, 2 * N_PARTS, ...)."""

    force: jax.Array  # (..., 2)
    stiffness: jax.Array  # how much more force it takes to go a cell further in
    damping: jax.Array  # force per unit of speed


class Push(NamedTuple):
    """What touching does to each spore: a force on its middle, and a turn about it from where the force acts."""

    force: jax.Array  # (n, 2)
    torque: jax.Array  # (n,) anticlockwise


def direction(angle: jax.Array) -> jax.Array:
    """Unit vector at an angle, on a new last axis."""
    return jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)


def swing_of(body: Body) -> jax.Array:
    """How much of a mover each part is, 0 to 1. Counts the effort of a spore, and has no effect on forces."""
    return jnp.minimum(1.5 * body.muscle, 1.0) * (body.size > 0)


def sharpness(body: Body) -> jax.Array:
    """How well each tip wounds, 0 to 1: it takes a piece both hard and narrow."""
    return body.hard * (1 - body.width) ** 2


def larder(body: Body) -> jax.Array:
    """Fat in each part, as length times width."""
    return body.fat * body.size * body.width


def sinew(body: Body) -> jax.Array:
    """Muscle in each part, as length times width."""
    return body.muscle * body.size * body.width


def sponge(body: Body) -> jax.Array:
    """Food-taking tissue in each part, as length times width."""
    return body.soak * body.size * body.width


def turned(way: jax.Array) -> jax.Array:
    """Vectors turned a quarter anticlockwise."""
    return jnp.stack([-way[..., 1], way[..., 0]], axis=-1)


def cross(a: jax.Array, b: jax.Array) -> jax.Array:
    """How strongly forces `b` at places `a` turn a body anticlockwise about its middle."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def push_at(forces: jax.Array, places: jax.Array) -> Push:
    """All forces on each spore together, (n, k, 2), that act at places measured from its middle."""
    return Push(forces.sum(axis=1), cross(places, forces).sum(axis=1))


def mass(body: Body) -> jax.Array:
    """Trunk area at the density of water."""
    return jnp.pi * body.radius**2


def half_axes(body: Body) -> tuple[jax.Array, jax.Array]:
    """Half the length and half the width of each trunk."""
    return body.radius * jnp.sqrt(body.length), body.radius / jnp.sqrt(body.length)


def extent(body: Body, angle: jax.Array) -> jax.Array:
    """Distance from the centre to the edge of the trunk at angles from the heading, shape (n, k)."""
    a, b = (axis[:, None] for axis in half_axes(body))
    return a * b / jnp.sqrt((b * jnp.cos(angle)) ** 2 + (a * jnp.sin(angle)) ** 2)


def depth_of(body: Body) -> jax.Array:
    """How many parts lie between each part and the trunk, counting itself: 1 on the trunk, 0 for no part."""
    depth = (body.size > 0).astype(jnp.int32)
    for _ in range(MAX_DEPTH - 1):
        depth = jnp.where((body.parent >= 0) & (body.size > 0), jnp.take_along_axis(depth, jnp.maximum(body.parent, 0), axis=1) + 1, depth)
    return depth


def joints(body: Body) -> jax.Array:
    """Parts in the longest line from the trunk of each body to a tip."""
    return depth_of(body).max(axis=1)


def grown(body: Body, share: jax.Array) -> Body:
    """The body of a spore that has built this share of its full matter: the same shape, smaller."""
    scale = jnp.sqrt(jnp.clip(share, 0.1, 1.0))
    return body._replace(radius=body.radius * scale, size=body.size * scale[:, None], jaw=body.jaw * scale)


def of_nerve(values: jax.Array, body: Body) -> jax.Array:
    """For every part, the value (n, N_NERVES) of the nerve that drives it."""
    return jnp.take_along_axis(values, body.nerve, axis=1)


def to_nerves(wanted: jax.Array, body: Body) -> jax.Array:
    """The effort of every nerve, (n, N_NERVES), when each part asks for its own, (n, N_PARTS): the average over its parts."""
    asks = jax.nn.one_hot(body.nerve, N_NERVES) * (body.size > 0)[..., None]
    return (asks * wanted[..., None]).sum(axis=1) / jnp.maximum(asks.sum(axis=1), 1)


def thickness(body: Body) -> jax.Array:
    """Of each part, compared with the broadest blade: even a needle has some."""
    return 0.2 + 0.8 * body.width


def _of_parent(values: jax.Array, body: Body) -> jax.Array:
    """For every part, the value (n, N_PARTS, ...) of the one it grows on."""
    parent = jnp.maximum(body.parent, 0)
    return jnp.take_along_axis(values, parent.reshape(*parent.shape, *[1] * (values.ndim - 2)), axis=1)


def carried_by(body: Body) -> jax.Array:
    """Which joints, on the last axis, move which parts, (n, N_PARTS, N_PARTS): its own and all between it and the trunk. 0 or 1."""
    there = (body.size > 0).astype(jnp.float32)
    own = jnp.eye(N_PARTS) * there[..., None]
    joints = own
    for _ in range(MAX_DEPTH - 1):
        joints = own + _of_parent(joints, body) * (body.parent >= 0)[..., None] * there[..., None]
    return joints


def pose(body: Body, motion: Motion, config: WorldConfig) -> Pose:
    """Where every part is, and how fast it moves about the trunk. A part turns about the place where it is attached."""
    on_trunk = body.parent < 0
    ahead = motion.heading[:, None] + body.place
    first = (ahead + body.lean + motion.angle, extent(body, body.place)[..., None] * direction(ahead), jnp.zeros((*ahead.shape, 2)), motion.rate)
    angle, root, root_moving, turning = first
    for level in range(MAX_DEPTH):  # each pass settles the parts one step further from the trunk
        if level > 0:
            outer = (_of_parent(angle, body) + body.lean + motion.angle, _of_parent(tip, body), _of_parent(tip_moving, body), _of_parent(turning, body) + motion.rate)
            angle, root, root_moving, turning = (
                jnp.where(on_trunk.reshape(*on_trunk.shape, *[1] * (a.ndim - 2)), a, b) for a, b in zip(first, outer, strict=True)
            )
        half = 0.5 * body.size[..., None] * direction(angle)
        swept = turning[..., None] * turned(half)
        tip, tip_moving = root + 2 * half, root_moving + 2 * swept
    return Pose(angle, root, root + half, tip, root_moving + swept, tip_moving)


def solve(matrix: jax.Array, wanted: jax.Array) -> jax.Array:
    """x with matrix @ x = wanted for many small symmetric positive matrices, (n, k, k) and (n, k).

    Written out, because calling a library for matrices this small is slow on a GPU, and always in the same order, which replays need.
    """
    k = matrix.shape[-1]
    for i in range(k - 1):
        share = matrix[:, i + 1 :, i] / matrix[:, i, i, None]
        matrix = matrix.at[:, i + 1 :, i + 1 :].add(-share[..., None] * matrix[:, i, None, i + 1 :])
        wanted = wanted.at[:, i + 1 :].add(-share * wanted[:, i, None])
    found: list[jax.Array] = []  # last one first
    for i in reversed(range(k)):
        rest = sum((matrix[:, i, i + 1 + j] * x for j, x in enumerate(reversed(found))), jnp.zeros_like(wanted[:, i]))
        found.append((wanted[:, i] - rest) / matrix[:, i, i])
    return jnp.stack(found[::-1], axis=1)


def inertia_of(body: Body, limbs: Pose, config: WorldConfig) -> jax.Array:
    """How hard each body is to turn. The limbs' reach adds to it, because the water they drag along turns with the body."""
    a, b = half_axes(body)
    return 0.25 * mass(body) * (a**2 + b**2) + (config.fin_inertia * body.size * (limbs.middle**2).sum(axis=-1)).sum(axis=1)


def rim(body: Body, motion: Motion) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Points round each trunk: their offsets from its centre, outward directions, and shares of the edge they stand for."""
    a, b = half_axes(body)
    turn = 2 * jnp.pi * jnp.arange(N_RIM) / N_RIM
    ahead, left = direction(motion.heading)[:, None], direction(motion.heading + jnp.pi / 2)[:, None]
    cos, sin = jnp.cos(turn)[None, :, None], jnp.sin(turn)[None, :, None]
    a, b = a[:, None, None], b[:, None, None]
    outward = b * cos * ahead + a * sin * left
    size = jnp.linalg.norm(outward, axis=-1, keepdims=True)
    return a * cos * ahead + b * sin * left, outward / size, size[..., 0] / size.sum(axis=1)


def strain_of(body: Body, effort: jax.Array) -> jax.Array:
    """How hard the limbs of each spore are beating, 0 to 1: the average effort, by how much each part sweeps."""
    worked = body.size * swing_of(body)
    return (jnp.abs(of_nerve(effort, body)) * worked).sum(axis=1) / jnp.maximum(worked.sum(axis=1), 1e-6)


def swim(
    body: Body,
    alive: jax.Array,
    motion: Motion,
    limbs: Pose,
    effort: jax.Array,
    steer: jax.Array,
    ux: jax.Array,
    uy: jax.Array,
    contact: Push,
    load: Load,
    strength: jax.Array,
    config: WorldConfig,
) -> tuple[Motion, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One step under the forces from the water, from touching and from muscles.

    `effort` is (n, N_NERVES) in [-1, 1]: how hard the muscles on each nerve pull, in a rhythm that runs backwards when it is
    negative; jets squirt when it is high. `steer` is (n,) in [-1, 1], a steady pull of the limbs that steer. `limbs` is the `pose`
    now, `contact` the push of others and of rock on each spore, `load` the share of it that acts on limbs, and `strength` how
    much stronger than normal the muscles are.
    Returns the new motion, the force field on the water (equal and opposite), the work each spore's muscles and its
    jets did, how fast water passes each part and, last, the trunk, (n, N_PARTS + 1), and the force of the water on each part, (n, N_PARTS, 2).
    """
    ny, nx = ux.shape
    flow = soften(jnp.stack([ux, uy], axis=-1), config.softness)
    m = mass(body)
    ahead = direction(motion.heading)[:, None]

    # ---- limbs ----
    beat_speed = config.beat_rate * strength[:, None] * jnp.sign(effort) * jnp.sqrt(jnp.abs(effort))
    bending = config.steer_rate * (jnp.clip(steer, -1, 1) - motion.bend)
    along, across = direction(limbs.angle), direction(limbs.angle + jnp.pi / 2)
    offset, facing, share = rim(body, motion)
    arms = jnp.concatenate([limbs.middle, offset], axis=1)
    points = motion.position[:, None] + arms
    water = sample(flow, points)
    slide = motion.velocity[:, None] + motion.spin[:, None, None] * turned(arms) - water
    past_blade = slide[:, :N_PARTS] + limbs.moving
    slip = (past_blade * across).sum(axis=-1)
    # Hairs hinged on one side of a soft blade lie flat when water pushes them the way they give. A hard blade has none.
    folds = jnp.abs(body.flap) * (1 - body.hard**2) * (1 - config.folded)
    openness = 1 - folds * (0.5 - 0.5 * jnp.tanh(jnp.sign(body.flap) * slip / config.flap_speed))
    fat = config.bulk_drag * (body.jet + body.fat) * body.width
    blade = (0.02 + 0.98 * body.width) * openness + fat
    # force per unit of slip: from pushing water aside, and from its stickiness, which matters most when slow
    fin_grip = blade * body.size * (0.5 * config.fin_drag * jnp.abs(slip) + 2 * jnp.pi * config.viscosity)

    # ---- jets ----
    # Water rushes out at a set speed whatever is outside, but it can only push on water that is not yet rushing as fast, so
    # a jet is written as drag towards `jet_limit` along the part. That also keeps the flow within what the solver can do.
    squeeze = jnp.clip((effort - config.squirt_at) / (1 - config.squirt_at), 0, 1)
    out = jnp.minimum(squeeze / config.jet_empty, motion.tank)
    tank = jnp.where(squeeze > 0, motion.tank - out, jnp.minimum(motion.tank + 1 / config.jet_refill, 1.0))
    room = config.jet_room * body.size**2 * body.jet * body.width
    leaving = room * of_nerve(out, body)
    rush = config.jet_speed * of_nerve(squeeze, body)
    jet_grip = leaving * rush / config.jet_limit
    behind = -(past_blade * along).sum(axis=-1)  # speed of the water along the part, seen from it
    drinking = room * of_nerve(jnp.maximum(tank - motion.tank, 0), body)  # water taken in has to be brought up to speed

    # ---- trunk ----
    # Drag acts at points around the rim, so the same forces slow the slide and the spin, and the water gets exactly
    # their opposite. (Turning the trunk with the vorticity at its centre instead creates energy, and the flow blows up.)
    # Water resists being pushed aside more than being slid past, so a long trunk moves easily along itself, resists
    # moving sideways, and is slow to turn.
    skin = turned(facing)
    aside, past = (slide[:, N_PARTS:] * facing).sum(axis=-1), (slide[:, N_PARTS:] * skin).sum(axis=-1)
    # Plates stand out from the skin, so they add drag whichever way a trunk moves or turns.
    rough = 1 + config.armour_drag * body.armour[:, None]
    viscous = 4 * jnp.pi * config.viscosity * share * rough
    a, b = half_axes(body)
    edge = (2 * jnp.pi * jnp.sqrt((a**2 + b**2) / 2))[:, None] * share
    aside_grip = 4 / 3 * viscous + 0.375 * config.trunk_drag * rough * edge * jnp.abs(aside)
    past_grip = 2 / 3 * viscous

    # ---- forces ----
    # Where many points grip the same water, their total grip can exceed what one step can balance and the flow blows up.
    # Dividing by the grip already on that water is the implicit form of the same law: drag can stop slip, not reverse it.
    grip = jnp.concatenate([fin_grip + jet_grip + drinking, aside_grip], axis=1) * alive[:, None]  # empty places do not touch the water
    # The same goes for the body: many limbs on a light trunk could throw it further than the water moves.
    inertia = inertia_of(body, limbs, config)
    on_body = grip.sum(axis=1) / m + (grip * (arms**2).sum(axis=-1)).sum(axis=1) / inertia
    held = alive[:, None] / (1 + sample(soften(deposit(grip, points, ny, nx), config.softness), points) + on_body[:, None])
    on_limb = held[:, :N_PARTS]

    # ---- joints ----
    # The water holds a part the harder the faster it moves, so the turns of all joints are solved for together, with forces as
    # they will be at the end of the step. That keeps light limbs steady. Limbs weigh so little that forces on them pass
    # straight on to the trunk; only the water they carry along makes them slow to start and stop.
    there, thick = body.size > 0, thickness(body)
    carried = carried_by(body)
    from_joints = limbs.middle[:, :, None] - limbs.root[:, None]
    lever = (from_joints * along[:, :, None]).sum(axis=-1) * carried  # speed of each blade, across itself, per turn of each joint
    grip_now, heavy = fin_grip * on_limb, config.fin_inertia * body.size * thick * there
    power = config.muscle_strength * strength[:, None] * body.muscle * body.size * thick
    rhythm = body.side * jnp.sin(of_nerve(motion.beat, body) + body.lag) * jnp.abs(of_nerve(effort, body))
    pull = power * jnp.clip(rhythm + body.steer * motion.bend[:, None] * strength[:, None], -1, 1)
    slack = jnp.abs(pull) / config.muscle_speed  # a muscle pulls less the faster it shortens
    spring = config.joint_spring * body.size * thick * (0.3 + 2 * body.hard)
    beyond = motion.angle - jnp.clip(motion.angle, -config.joint_range, config.joint_range)
    stop = config.joint_stop * (beyond != 0)
    reach = jnp.concatenate([limbs.middle, limbs.tip], axis=1)[:, :, None] - limbs.root[:, None]
    moved_by = jnp.tile(carried, (1, 2, 1))
    touched = (cross(reach, load.force[:, :, None]) * moved_by).sum(axis=1)
    far = (reach**2).sum(axis=-1) * moved_by
    held_by, braked = (load.stiffness[..., None] * far).sum(axis=1), (load.damping[..., None] * far).sum(axis=1)
    old = (lever * motion.rate[:, None]).sum(axis=-1)
    turning = pull - spring * motion.angle - stop * beyond + touched + braked * motion.rate
    turning += (lever * (heavy * old - grip_now * (slip - old))[..., None]).sum(axis=1)
    loose = slack + spring + stop + held_by + braked + 1e-3 + ~there
    matrix = jnp.einsum("nki,nk,nkj->nij", lever, heavy + grip_now, lever) + jnp.eye(N_PARTS) * loose[:, None]
    rate = jnp.clip(solve(matrix, turning * there), -config.joint_speed, config.joint_speed)
    slip += (lever * rate[:, None]).sum(axis=-1) - old
    muscle_force = pull - slack * rate
    work = (jnp.maximum(muscle_force * rate, 0) + config.hold_cost * jnp.abs(pull)).sum(axis=1)
    push = -slip * grip_now  # on each part, along `across`
    kick = -jnp.maximum(config.jet_limit - behind, 0) * jet_grip * on_limb  # along the part, away from where it squirts
    limb_force = push[..., None] * across + kick[..., None] * along - (drinking * on_limb)[..., None] * past_blade
    rim_force = -held[:, N_PARTS:, None] * ((aside * aside_grip)[..., None] * facing + (past * past_grip)[..., None] * skin)
    force = jnp.concatenate([limb_force, rim_force], axis=1)
    squirted = (0.5 * leaving * rush**2).sum(axis=1)

    # ---- motion ----
    velocity = motion.velocity + (force.sum(axis=1) + contact.force) / m[:, None]
    spin = motion.spin + (cross(arms, force).sum(axis=1) + contact.torque) / inertia
    moved = Motion(
        position=(motion.position + velocity) % jnp.array([nx, ny], jnp.float32),
        velocity=velocity,
        heading=(motion.heading + spin) % (2 * jnp.pi),
        spin=spin,
        beat=(motion.beat + beat_speed) % (2 * jnp.pi),
        tank=tank,
        bend=motion.bend + bending,
        angle=motion.angle + rate,
        rate=rate,
    )
    on_water = jnp.moveaxis(soften(deposit(-force, points, ny, nx), config.softness), -1, 0)
    whole = jnp.linalg.norm(slide[:, N_PARTS:].mean(axis=1), axis=-1, keepdims=True)
    passing = jnp.concatenate([jnp.linalg.norm(past_blade, axis=-1), whole], axis=1)
    return moved, on_water, work * alive, squirted * alive, passing, limb_force
