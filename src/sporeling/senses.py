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
    MAX_REACH,
    N_EYES,
    N_NERVES,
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
)
from sporeling.config import WorldConfig
from sporeling.contact import Near, Touch, apart
from sporeling.display import hue_gap, shown_hue, shown_pattern
from sporeling.grid import sample

SEEN: tuple[str, ...] = (  # what each eye reports, of the closest spore in its view unless it says otherwise
    "spore",  # how close it is
    "likeness",
    "colour",
    "bulk",  # above 0 if it is bigger
    "resting",
    "approaching",
    "attacking",  # it bit or stabbed someone in the last decision
    "wounded",
    "carrying",
    "rock",  # how close rock is, whatever else is in view
)
BODY: tuple[str, ...] = ("Hunger", "Tiredness", "Strength", "Growth", "Carrying", "Turning")
SENSES: tuple[str, ...] = (
    *(f"{kind} {i}" for kind in ("Pressure", "Food smell", "Carcass smell", "Scent") for i in range(1, N_SENSORS + 1)),
    "Food smell level",
    "Carcass smell level",
    "Scent level",
    "Taste of food",
    "Taste of carcass",
    *(f"Eye {i} {what}" for i in range(1, N_EYES + 1) for what in SEEN),
    "Touch ahead",
    "Touch left",
    "At mouth",
    *(f"Beat {i}" for i in range(1, N_NERVES + 1)),
    "Wounds",
    "Bitten",
    *BODY,
)
_ENDS: tuple[int, ...] = tuple(SENSES.index(name) for name in ("Food smell level", "Eye 1 spore", "Touch ahead", "Beat 1", "Wounds"))
SPIN_SCALE: float = 0.05  # radians per step
CONTRAST: float = 0.1  # difference across the body, relative to the level, that nearly saturates a nose
LOOKS_ALONG: int = 5  # points at which an eye looks for rock along its middle
LOOKS_BETWEEN: int = 4  # points at which rock can hide one spore from another


def _contrast(ring: jax.Array) -> jax.Array:
    """How each nose differs from the average of them all, relative to the level, as smell works in real cells."""
    level = ring.mean(axis=1, keepdims=True)
    return jnp.tanh((ring - level) / (CONTRAST * level + 1e-3))


def look_out(
    body: Body,
    motion: Motion,
    awake: jax.Array,
    hue: jax.Array,
    look: jax.Array,
    doing: tuple[jax.Array, jax.Array, jax.Array],
    near: Near,
    solid: jax.Array,
    config: WorldConfig,
) -> jax.Array:
    """What every eye sees, shape (n, N_EYES, len(SEEN)): the closest spore in its view that no rock
    hides, and rock in its middle.

    `doing` is what others can see of each spore: whether it is attacking, its wounds, and how full its load is.
    """
    gap = apart(motion.position[near.index], motion.position[:, None], config)  # (n, others, 2)
    distance = jnp.maximum(jnp.linalg.norm(gap, axis=-1), 1e-3)
    gaze = direction(motion.heading[:, None] + body.eye_place)  # (n, eyes, 2)
    inline = jnp.einsum("nex,nox->neo", gaze, gap / distance[..., None])
    closeness = 1 - distance[:, None] / jnp.maximum(body.eye_range, 1e-3)[..., None]
    part = (jnp.arange(LOOKS_BETWEEN) + 1) / (LOOKS_BETWEEN + 1)
    between = motion.position[:, None, None] + gap[:, :, None] * part[:, None]  # (n, others, LOOKS_BETWEEN, 2)
    clear = (sample(solid, between) < 0.5).all(axis=-1)
    in_view = (near.real & clear)[:, None] & (inline > jnp.cos(body.eye_width)[..., None]) & (closeness > 0)
    seen_at = jnp.where(in_view, closeness, 0.0)
    which = jnp.argmax(seen_at, axis=-1)  # (n, eyes)
    close = jnp.max(seen_at, axis=-1)
    other = jnp.take_along_axis(near.index, which, axis=1)
    shown, pattern = shown_hue(hue, look), shown_pattern(look)
    alike = 0.5 * jnp.cos(2 * jnp.pi * hue_gap(shown[other], shown[:, None])) + 0.5 * (pattern[other] == pattern[:, None])
    seen = close > 0

    steps = (jnp.arange(LOOKS_ALONG) + 1) / LOOKS_ALONG
    ahead = extent(body, body.eye_place)[..., None] + body.eye_range[..., None] * steps
    points = motion.position[:, None, None] + ahead[..., None] * gaze[:, :, None]
    rock = ((sample(solid, points) > 0.5) * (1 - 0.9 * steps)).max(axis=-1) * (body.eye_range > 0)
    attacking, wound, load = doing
    closing = ((motion.velocity[:, None] - motion.velocity[other]) * gaze).sum(axis=-1)
    found = [
        close,
        alike * seen,
        jnp.cos(2 * jnp.pi * shown[other]) * seen,
        jnp.tanh(2 * (body.radius[other] - body.radius[:, None])) * seen,
        (~awake[other] & seen).astype(jnp.float32),
        jnp.tanh(closing / config.charge_speed) * seen,
        (attacking[other] & seen).astype(jnp.float32),
        jnp.tanh(4 * wound[other]) * seen,
        load[other] * seen,
        rock,
    ]
    return jnp.stack(found, axis=-1)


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
    smells: tuple[jax.Array, jax.Array, jax.Array],
    tastes: tuple[jax.Array, jax.Array],
    wound: jax.Array,
    inner: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    config: WorldConfig,
) -> jax.Array:
    """All `SENSES` of every spore, roughly within [-1, 1].

    `pressure`, `smells` (food, carcass, scent) and `tastes` (food, carcass) are fields; `wound` and energy are shares of a full
    reserve; `inner` is energy, tiredness, muscle, growth and how full its load is, each from 0 to 1.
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
            jnp.stack([*levels, sample(tastes[0], motion.position), sample(tastes[1], lips)], axis=1),
            sights.reshape(sights.shape[0], -1),
            jnp.tanh(2 * touch.side),
            touch.at_mouth[:, None].astype(jnp.float32),
            jnp.sin(motion.beat),
            jnp.tanh(jnp.stack([4 * wound, bitten], axis=1)),
            jnp.stack([1 - energy, *others, jnp.tanh(motion.spin / SPIN_SCALE)], axis=1),
        ],
        axis=1,
    )


class Tables(NamedTuple):
    """The same senses as lists, one row for each part of the body. A row for something the body lacks is all 0."""

    pieces: jax.Array  # (n, N_PARTS, 16)
    eyes: jax.Array  # (n, N_EYES, len(SEEN) + 2): what it sees, then cos and sin of where it sits
    noses: jax.Array  # (n, N_SENSORS, 6): pressure, food, carcass, scent, then cos and sin of where it is now
    whole: jax.Array  # (n, 16) smell levels and tastes, touch and pain, the state of the body


def tables(felt: jax.Array, body: Body, motion: Motion, config: WorldConfig) -> Tables:
    """`felt`, as `feel` gives it, sorted by the part of the body it comes from. Directions are from the heading."""
    n = felt.shape[0]
    noses, levels, eyes, touch, _, pain = jnp.split(felt, _ENDS, axis=1)
    noses = jnp.moveaxis(noses.reshape(n, 4, N_SENSORS), 1, 2)
    eyes = eyes.reshape(n, N_EYES, len(SEEN))

    def way(place: jax.Array) -> jax.Array:
        """Unit vectors to places round the trunk, seen from the heading."""
        return direction(jnp.arctan2(place[..., 1], place[..., 0]) - motion.heading[:, None])

    limbs = pose(body, motion, config)
    phase = of_nerve(motion.beat, body) + body.lag
    full = of_nerve(motion.tank, body) * (body.jet > 0)
    makeup = [body.size / MAX_FIN, body.width, body.muscle, body.hard, body.fat, sharpness(body), jnp.sin(phase), body.jet, full]
    pieces = jnp.concatenate(
        [
            jnp.ones((n, body.size.shape[1], 1)),
            way(limbs.tip),
            jnp.linalg.norm(limbs.tip, axis=-1, keepdims=True) / MAX_REACH,
            direction(limbs.angle - motion.heading[:, None]),
            depth_of(body)[..., None] / MAX_DEPTH,
            jnp.stack(makeup, axis=-1),
        ],
        axis=-1,
    )
    return Tables(
        pieces=pieces * (body.size > 0)[..., None],
        eyes=jnp.concatenate([eyes, direction(body.eye_place)], axis=-1) * (body.eye_range > 0)[..., None],
        noses=jnp.concatenate([noses, way(nose_places(body, motion, config))], axis=-1) * (body.nose > 0)[..., None],
        whole=jnp.concatenate([levels, touch, pain], axis=1),
    )
