"""What a spore can feel: smell, sight, touch, pain and the state of its own body.

Noses and eyes are part of the body and evolve: where they sit, how strong they are, how wide and far each eye sees. They
cost energy to keep, so a spore only holds on to senses that pay.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import (
    MAX_DEPTH,
    MAX_FIN,
    MAX_RADIUS,
    MAX_REACH,
    N_EYES,
    N_NERVES,
    N_PARTS,
    N_SENSORS,
    Body,
    Motion,
    depth_of,
    direction,
    extent,
    half_axes,
    of_nerve,
    pose,
    sharpness,
    turned,
)
from sporeling.config import WorldConfig
from sporeling.contact import Near, Touch, apart
from sporeling.display import PATTERNS, shown_hue, shown_pattern
from sporeling.grid import sample

SEEN: tuple[str, ...] = (  # what each eye reports, of the closest spore in its view unless it says otherwise. No judgements: those are for brains
    "spore",  # how close it is
    "colour",  # where its colour lies on the colour circle, as two numbers
    "tint",
    "pattern",
    "size",
    "closing",  # speed towards the eye
    "crossing",  # speed across the view, to the left
    "beating",  # how hard its limbs are at work
    "rock",  # how close rock is, whatever else is in view
    "built",  # the same for what spores have built
    "carcass",  # how close the nearest carcass anywhere in its view is, unless rock or built matter hides it
)
BODY: tuple[str, ...] = ("Hunger", "Tiredness", "Strength", "Growth", "Turning", "Own colour", "Own tint")
NOSED: tuple[str, ...] = ("Pressure", "Food smell", "Dark food smell", "Carcass smell", "Scent")  # what each nose reports
SENSES: tuple[str, ...] = (
    *(f"{kind} {i}" for kind in NOSED for i in range(1, N_SENSORS + 1)),
    "Food smell level",
    "Dark food smell level",
    "Carcass smell level",
    "Scent level",
    "Taste of food",
    "Taste of dark food",
    "Taste of carcass",
    "Light",
    *(f"Eye {i} {what}" for i in range(1, N_EYES + 1) for what in SEEN),
    "Touch ahead",
    "Touch left",
    "At mouth",
    "Held",
    *(f"Beat {i}" for i in range(1, N_NERVES + 1)),
    *(f"Water ahead {i}" for i in range(1, N_PARTS + 1)),  # push of the water on each piece of the limbs, towards the nose
    *(f"Water left {i}" for i in range(1, N_PARTS + 1)),
    "Wounds",
    "Bitten",
    *BODY,
)
_ENDS: tuple[int, ...] = tuple(SENSES.index(name) for name in ("Food smell level", "Eye 1 spore", "Touch ahead", "Beat 1", "Water ahead 1", "Wounds"))
SPIN_SCALE: float = 0.05  # radians per step
CONTRAST: float = 0.1  # difference across the body, relative to the level, that nearly saturates a nose
LOOKS_ALONG: int = 5  # points at which an eye looks for rock along its middle
LOOKS_BETWEEN: int = 4  # points at which rock can hide one spore from another
LOOKS_ACROSS: int = 11  # directions, spread evenly over its view, in which an eye looks for carcasses: at most 4 cells apart


def _contrast(ring: jax.Array) -> jax.Array:
    """How each nose differs from the average of them all, relative to the level, as smell works in real cells."""
    level = ring.mean(axis=1, keepdims=True)
    return jnp.tanh((ring - level) / (CONTRAST * level + 1e-3))


def look_out(
    body: Body,
    motion: Motion,
    hue: jax.Array,
    look: jax.Array,
    beating: jax.Array,
    near: Near,
    solid: jax.Array,
    built: jax.Array,
    carcass: jax.Array,
    config: WorldConfig,
) -> jax.Array:
    """What every eye sees, shape (n, N_EYES, len(SEEN)): the closest spore and the closest carcass in its view that nothing
    hides, and rock and built matter in its middle.

    `beating` is how hard the limbs of each spore work, 0 to 1, and `built` how thick the matter in each cell is, 0 to 1. Rock hides what
    is behind it, and so does thick built matter.
    """
    gap = apart(motion.position[near.index], motion.position[:, None], config)  # (n, others, 2)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    gaze = direction(motion.heading[:, None] + body.eye_place)  # (n, eyes, 2)
    inline = jnp.einsum("nex,nox->neo", gaze, gap / distance[..., None])
    closeness = 1 - distance[:, None] / jnp.maximum(body.eye_range, 1e-3)[..., None]
    part = (jnp.arange(LOOKS_BETWEEN) + 1) / (LOOKS_BETWEEN + 1)
    between = motion.position[:, None, None] + gap[:, :, None] * part[:, None]  # (n, others, LOOKS_BETWEEN, 2)
    clear = (sample(jnp.maximum(solid, built), between) < 0.5).all(axis=-1)
    in_view = (near.real & clear)[:, None] & (inline > jnp.cos(body.eye_width)[..., None]) & (closeness > 0)
    seen_at = jnp.where(in_view, closeness, 0.0)
    which = jnp.argmax(seen_at, axis=-1)  # (n, eyes)
    close = jnp.max(seen_at, axis=-1)
    other = jnp.take_along_axis(near.index, which, axis=1)
    shown, pattern = shown_hue(hue, look), shown_pattern(look)
    seen = close > 0

    steps = (jnp.arange(LOOKS_ALONG) + 1) / LOOKS_ALONG
    ahead = extent(body, body.eye_place)[..., None] + body.eye_range[..., None] * steps
    points = motion.position[:, None, None] + ahead[..., None] * gaze[:, :, None]
    rock, wall = (((sample(field, points) > 0.5) * (1 - 0.9 * steps)).max(axis=-1) * (body.eye_range > 0) for field in (solid, built))
    remains = _carcass_in_view(body, motion, ahead, steps, jnp.maximum(solid, built), carcass, config)
    towards = motion.velocity[other] - motion.velocity[:, None]
    turn = 2 * jnp.pi * shown[other]
    found = [
        close,
        jnp.cos(turn) * seen,
        jnp.sin(turn) * seen,
        (pattern[other] + 1) / len(PATTERNS) * seen,
        body.radius[other] / MAX_RADIUS * seen,
        jnp.tanh(-(towards * gaze).sum(axis=-1) / config.charge_speed) * seen,
        jnp.tanh((towards * turned(gaze)).sum(axis=-1) / config.charge_speed) * seen,
        beating[other] * seen,
        rock,
        wall,
        remains,
    ]
    return jnp.stack(found, axis=-1)


def _carcass_in_view(
    body: Body, motion: Motion, ahead: jax.Array, steps: jax.Array, hiding: jax.Array, carcass: jax.Array, config: WorldConfig
) -> jax.Array:
    """How close the nearest carcass in the view of each eye is, (n, N_EYES).

    A carcass is only about two cells wide, so one look along the middle of the view would miss nearly all of them. `ahead` is how
    far from the middle of the trunk each look is, (n, N_EYES, LOOKS_ALONG), and `steps` the same as a share of the range.
    """
    there = (carcass > config.carcass_seen).astype(jnp.float32)
    for axis in (0, 1):  # a cell wider each way, so that none falls between two looks
        there = jnp.maximum(there, jnp.maximum(jnp.roll(there, 1, axis), jnp.roll(there, -1, axis)))
    fan = body.eye_width[..., None] * jnp.linspace(-1, 1, LOOKS_ACROSS)
    ways = direction(motion.heading[:, None, None] + body.eye_place[..., None] + fan)  # (n, eyes, LOOKS_ACROSS, 2)
    points = motion.position[:, None, None, None] + ahead[:, :, None, :, None] * ways[:, :, :, None]
    clear = jnp.cumprod(sample(hiding, points) < 0.5, axis=-1)  # nothing in the way up to and at each look
    seen = (sample(there, points) > 0.5) * clear * (1 - 0.9 * steps)
    return seen.max(axis=(-2, -1)) * (body.eye_range > 0)


def nose_places(body: Body, motion: Motion, config: WorldConfig) -> jax.Array:
    """Where each nose is, from the middle of the trunk, (n, N_SENSORS, 2): on the skin, or on the tip of the part that carries it."""
    reach = extent(body, body.sensor_place) + config.sense_reach
    skin = reach[..., None] * direction(motion.heading[:, None] + body.sensor_place)
    on_limb = body.nose_on[..., None]
    tips = jnp.take_along_axis(pose(body, motion, config).tip, jnp.maximum(on_limb, 0), axis=1)
    return jnp.where(on_limb >= 0, tips, skin)


def feel(
    body: Body,
    motion: Motion,
    touch: Touch,
    sights: jax.Array,
    pressure: jax.Array,
    smells: tuple[jax.Array, ...],
    tastes: tuple[jax.Array, jax.Array, jax.Array],
    light: jax.Array,
    water_push: jax.Array,
    wound: jax.Array,
    inner: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    shown: jax.Array,
    config: WorldConfig,
) -> jax.Array:
    """All `SENSES` of every spore, roughly within [-1, 1].

    `pressure`, `smells` (food, dark food, carcass, scent), `tastes` (food, dark food, carcass) and `light` are fields; `water_push` is the force of the
    water on each piece, ahead and to the left, (n, N_PARTS, 2); `wound` and energy are
    shares of a full reserve; `inner` is energy, tiredness (the share of its stamina that is spent), muscle and growth, each from
    0 to 1; `shown` is the colour it wears.
    """
    skin = motion.position[:, None] + nose_places(body, motion, config)
    pushed = sample(pressure, skin)
    pushed = jnp.tanh((pushed - pushed.mean(axis=1, keepdims=True)) / config.pressure_sense_scale)
    noses = [sample(field, skin) for field in smells]
    lips = motion.position + half_axes(body)[0][:, None] * direction(motion.heading)  # carcasses are eaten by mouth
    energy, *others = inner
    levels = [jnp.tanh(3 * (nose * body.nose).mean(axis=1)) for nose in noses]
    bitten = touch.bitten / (config.bite_strength * config.steps_per_decision * body.radius**2 + 1e-12)
    return jnp.concatenate(
        [
            pushed * body.nose,
            *(_contrast(nose) * body.nose for nose in noses),
            jnp.stack([*levels, *(sample(taste, motion.position) for taste in tastes[:2]), sample(tastes[2], lips), sample(light, motion.position)], axis=1),
            sights.reshape(sights.shape[0], -1),
            jnp.tanh(2 * touch.side),
            touch.at_mouth[:, None].astype(jnp.float32),
            jnp.tanh(touch.held)[:, None],
            jnp.sin(motion.beat),
            jnp.moveaxis(jnp.tanh(water_push / config.push_sense_scale), 2, 1).reshape(sights.shape[0], -1),
            jnp.tanh(jnp.stack([4 * wound, bitten], axis=1)),
            jnp.stack([1 - energy, *others, jnp.tanh(motion.spin / SPIN_SCALE), jnp.cos(2 * jnp.pi * shown), jnp.sin(2 * jnp.pi * shown)], axis=1),
        ],
        axis=1,
    )


class Tables(NamedTuple):
    """The same senses as lists, one row for each part of the body. A row for something the body lacks is all 0."""

    pieces: jax.Array  # (n, N_PARTS, 21): what and where it is, then how the water pushes it, ahead and to the left
    eyes: jax.Array  # (n, N_EYES, len(SEEN) + 2): what it sees, then cos and sin of where it sits
    noses: jax.Array  # (n, N_SENSORS, 7): `NOSED`, then cos and sin of where it is now
    whole: jax.Array  # (n, 21) smell levels, tastes and light, touch and pain, the state of the body


def tables(felt: jax.Array, body: Body, motion: Motion, touching: jax.Array, config: WorldConfig) -> Tables:
    """`felt`, as `feel` gives it, sorted by the part of the body it comes from. Directions are from the heading.

    `touching` says which parts have their tip against something, (n, N_PARTS).
    """
    n = felt.shape[0]
    noses, levels, eyes, touch, _, water, pain = jnp.split(felt, _ENDS, axis=1)
    noses = jnp.moveaxis(noses.reshape(n, len(NOSED), N_SENSORS), 1, 2)
    eyes = eyes.reshape(n, N_EYES, len(SEEN))

    def way(place: jax.Array) -> jax.Array:
        """Unit vectors to places round the trunk, seen from the heading."""
        return direction(jnp.arctan2(place[..., 1], place[..., 0]) - motion.heading[:, None])

    limbs = pose(body, motion, config)
    phase = of_nerve(motion.beat, body) + body.lag
    full = of_nerve(motion.tank, body) * (body.jet > 0)
    makeup = [body.size / MAX_FIN, body.width, body.muscle, body.hard, body.fat, sharpness(body), jnp.sin(phase), body.jet, full, body.soak, body.glue, touching]
    pieces = jnp.concatenate(
        [
            jnp.ones((n, body.size.shape[1], 1)),
            way(limbs.tip),
            jnp.linalg.norm(limbs.tip, axis=-1, keepdims=True) / MAX_REACH,
            direction(limbs.angle - motion.heading[:, None]),
            depth_of(body)[..., None] / MAX_DEPTH,
            jnp.stack(makeup, axis=-1),
            jnp.moveaxis(water.reshape(n, 2, N_PARTS), 1, 2),
        ],
        axis=-1,
    )
    return Tables(
        pieces=pieces * (body.size > 0)[..., None],
        eyes=jnp.concatenate([eyes, direction(body.eye_place)], axis=-1) * (body.eye_range > 0)[..., None],
        noses=jnp.concatenate([noses, way(nose_places(body, motion, config))], axis=-1) * (body.nose > 0)[..., None],
        whole=jnp.concatenate([levels, touch, pain], axis=1),
    )
