"""A recorded run of the world, and its export to one replay page that opens in any browser.

`record` runs a world and keeps what is needed to watch it; `viewer.html` draws it. The page holds all its data, so it
can be opened offline or shared as a single file.
"""

import base64
import gzip
import json
from collections.abc import Callable
from pathlib import Path
from typing import Self

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from sporeling.body import MAX_RADIUS, N_EYES, N_NERVES, N_PARTS, N_SENSORS, direction, pose, sharpness, to_nerves
from sporeling.brain import ACTIONS, CORE, N_OUTPUTS, SIZE, think
from sporeling.config import WorldConfig
from sporeling.display import shown_hue, shown_pattern
from sporeling.genes import FOODS
from sporeling.lbm import moments
from sporeling.life import allotted, growth, present_body, reserve, toughness
from sporeling.senses import SENSES, tables
from sporeling.world import World, choking, sense, solidity, sorted_senses, step_world, touching, vorticity

VIEWER: Path = Path(__file__).with_name("viewer.html")
DATA_MARK: str = "__RECORDING__"
FULL_COLOUR_PERCENTILE: float = 99.5  # of |value|: stops a few extreme cells washing out the rest
SHARES: tuple[str, ...] = ("food_cells", "flow_x", "flow_y")  # fields that are fractions already
FIELDS: tuple[str, ...] = ("food", "carcass", "smell", "swirl", "scent", "light", "rot", "flow_x", "flow_y", "dark_food", "built", "food_cells")  # the last at full detail, and the flow as shares of `flow_top`
TRACKS: dict[str, tuple[int, ...]] = {  # per place in the world, every frame: extra dimensions of each
    "position": (2,),
    "heading": (),
    "fins": (N_PARTS,),  # angle of each part of its limbs from the heading
    "roots": (2 * N_PARTS,),  # where each part begins: cells ahead of the middle of the trunk, and to its left
    "fin_size": (N_PARTS,),
    "sharp": (N_PARTS,),  # how well its tip wounds, 0 to 1
    "width": (N_PARTS,),
    "sinew": (N_PARTS,),  # share of its tissue that is muscle, as are the next five of theirs
    "hard": (N_PARTS,),
    "fat": (N_PARTS,),
    "soak": (N_PARTS,),
    "glue": (N_PARTS,),
    "flap": (N_PARTS,),  # which way its hairs give, and how far, -1 to 1; none on a hard piece
    "hollow": (N_PARTS,),
    "nerve": (N_PARTS,),  # which one drives it, from 0
    "tank": (N_NERVES,),  # how full the jets on each nerve are
    "squirt": (N_PARTS,),  # 1 for a jet that is squirting
    "armour": (),
    "jaw": (),
    "radius": (),
    "stretch": (),  # times longer than wide
    "eyes": (3 * N_EYES,),  # place, half-width and range of each
    "grown": (),
    "muscle": (),
    "tired": (),
    "wound": (),
    "hue": (),  # inherited
    "shown": (),  # colour it has chosen
    "pattern": (),  # number in PATTERNS
    "state": (),  # 0 empty, 1 resting, 2 awake
    "energy": (),
    "eaten": (),
    "age": (),
    "generation": (),
    "id": (),
    "mouth_on": (),  # place of the spore at its mouth
    "mouthful": (),  # strength of its bite on it, as a share of a full bite
    "stabbing": (),  # energy its spikes destroy, as a share of a full bite
    "killed": (),  # 1 in an empty place whose last spore was killed by others
    "scavenged": (),  # carcass being eaten, as a share of a full bite
    "wishes": (len(ACTIONS),),  # what its brain will ask for next, before the random variation; 0 while resting
    "noses": (N_SENSORS,),  # strength of each
    "parent": (),  # id, or -1
    "children": (),  # born so far
    "lifespan": (),  # age at which it dies of old age
    "resting": (),  # steps since it last had energy, hurried by bites and stabs
    "learn_rate": (),
    "explore": (),  # spread of the random variation in its actions
    "gut": (len(FOODS),),  # share of its gut for each food
    "tolerance": (),  # share of the harm of scent it is spared
    "whole": (N_PARTS,),  # how much of each part is there: 0 when just lost, 1 when grown back
    "tip_on": (N_PARTS,),  # place of the spore its tip touches, the number of places for rock or built matter, or -1
    "held": (),  # how firmly others stick to it
    "choked": (),  # wound that thick scent gives it in 1000 steps, as a share of a full reserve
}
RULES: tuple[str, ...] = (  # settings the viewer needs to explain what a spore can and cannot do
    "steps_per_decision", "current", "bite", "birth_energy", "birth_growth", "wake_energy", "rest_limit", "lethal_wound",
    "stick_strength", "build_rate", "slowest", "fake_smell", "child_least", "child_most",
)  # fmt: skip
INFLUENCES: tuple[int, int] = (CORE + N_OUTPUTS, len(SENSES) + CORE + 1)  # see `influences`; the last column is unused
INFLUENCE_LIMIT: float = 4.0  # strongest one a recording can hold
BRAIN_FRAMES: int = 6  # moments in a recording at which every brain is kept


class Recording(BaseModel):
    """T frames of a world with N places. Fields are averaged over blocks of cells to keep the page small."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    title: str
    note: str  # shown under the title: say what is simulated and what is not there yet
    size: tuple[int, int]  # box (nx, ny) in cells
    steps: np.ndarray  # (T,) solver step of each frame
    flow_top: np.ndarray  # (T,) fastest flow along x or y in each frame, cells per step
    fields: dict[str, np.ndarray]  # name in FIELDS -> (T, rows, columns)
    tracks: dict[str, np.ndarray]  # name in TRACKS -> (T, N, ...)
    brains: np.ndarray  # (K, N, *INFLUENCES) what pushes what in each brain, at K moments
    brain_ids: np.ndarray  # (K, N) whose they are
    solid: np.ndarray  # (ny, nx) cells of rock
    rules: dict[str, float]  # name in RULES -> value

    @model_validator(mode="after")
    def _shapes_agree(self) -> Self:
        t, n = self.tracks["energy"].shape
        rows, columns = self.fields[FIELDS[0]].shape[1:]
        expected: dict[str, tuple[np.ndarray, tuple[int, ...]]] = {
            "steps": (self.steps, (t,)),
            "flow_top": (self.flow_top, (t,)),
            "brains": (self.brains, (*self.brain_ids.shape, *self.brains.shape[2:])),
            "brain_ids": (self.brain_ids, (self.brain_ids.shape[0], n)),
            **{name: (self.tracks[name], (t, n, *extra)) for name, extra in TRACKS.items()},
            **{name: (self.fields[name], (t, rows, columns)) for name in FIELDS if name != "food_cells"},
            "food_cells": (self.fields["food_cells"], (t, self.size[1], self.size[0])),
        }
        for name, (array, shape) in expected.items():
            if array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} has values that are not finite: the run blew up")
        return self

    def save_html(self, path: Path) -> Path:
        """Write the replay page."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self._packed()).replace("</", "<\\/")
        path.write_text(VIEWER.read_text(encoding="utf-8").replace(DATA_MARK, data), encoding="utf-8")
        return path

    def _packed(self) -> dict[str, object]:
        """Fields as 8-bit fractions of full colour, everything else as float32, in one gzipped blob."""
        arrays: dict[str, dict[str, object]] = {}
        chunks: list[bytes] = []
        offset = 0

        def add(name: str, array: np.ndarray, scale: float | None = None) -> None:
            nonlocal offset
            raw = as_bytes(array, scale)
            arrays[name] = {"offset": offset, "shape": array.shape, "scale": scale}
            chunks.append(raw)
            offset += len(raw)

        for name in FIELDS:
            if name in SHARES:
                add(name, self.fields[name], 1.0)
                continue
            add(name, self.fields[name], float(np.percentile(np.abs(self.fields[name]), FULL_COLOUR_PERCENTILE)) or 1.0)
        add("steps", self.steps)
        add("flow_top", self.flow_top)
        for name in TRACKS:
            add(name, self.tracks[name])
        add("brains", self.brains, INFLUENCE_LIMIT)
        add("brain_ids", self.brain_ids)
        return {
            "title": self.title,
            "note": self.note,
            "size": self.size,
            "senses": SENSES,
            "rocks": pack_rocks(self.solid),
            "actions": ACTIONS,
            "cluster": SIZE,
            "rules": self.rules,
            "arrays": arrays,
            "blob": base64.b64encode(gzip.compress(b"".join(chunks), compresslevel=6)).decode("ascii"),
        }


def smooth_beside_rock(field: jax.Array, solid: jax.Array) -> jax.Array:
    """Average each cell with the water around it, leaving rock out, for drawing.

    Swimmers send small pressure waves that break into thin, patchy shear along rocks. It is real in this fluid but only a
    cell or two wide, so drawn cell by cell it looks like noise.
    """
    water = (~solid).astype(jnp.float32)
    box = lambda part: sum(jnp.roll(part, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))  # noqa: E731
    return box(field * water) / jnp.maximum(box(water), 1.0)


def pack_rocks(solid: np.ndarray) -> str:
    """Rock cells as base64, one bit each."""
    return base64.b64encode(np.packbits(solid.astype(bool)).tobytes()).decode("ascii")


def viewer_rules(config: WorldConfig) -> dict[str, float]:
    """The settings in `RULES`, and the largest a trunk can be."""
    return {name: getattr(config, name) for name in RULES} | {"max_radius": MAX_RADIUS}


def _next_thoughts(world: World, config: WorldConfig) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """What every spore feels now, and the neurons, wishes and expected reward this leads to.

    The next decision starts with exactly this, so the wishes are what each spore is about to do, give or take the random
    variation it explores with. Nothing in the world changes.
    """
    senses, mind = sense(world, config), world.spores.mind
    felt = sorted_senses(world, senses, config)
    hidden, efforts, others, value = jax.vmap(think)(mind.weights, world.spores.genes.wiring.log_speed, mind.hidden, felt)
    return senses, hidden, jnp.concatenate([to_nerves(efforts, world.spores.body), others], axis=1), value


def influences(world: World, config: WorldConfig, spore: jax.Array) -> jax.Array:
    """What pushes what in one brain right now, shape `INFLUENCES`: how much each neuron of the core, each action and the
    expected reward (rows) would rise per unit of each sense and neuron (columns).

    Senses pass through shared networks and actions through clusters, so single connections do not join them. This is the
    slope along all paths together, at what the spore feels now.
    """
    spores = world.spores
    one = lambda tree: jax.tree.map(lambda leaf: leaf[spore], tree)  # noqa: E731
    alone = lambda tree: jax.tree.map(lambda leaf: leaf[spore][None], tree)  # noqa: E731
    shown, body, motion = alone(present_body(spores, config)), alone(spores.body), alone(spores.motion)
    near = touching(spores)[spore]
    weights, before, wiring = one(spores.mind.weights), spores.mind.hidden[spore], one(spores.genes.wiring)
    senses = sense(world, config)[spore]

    def run(senses: jax.Array, before: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The new core, and the actions and value."""
        felt = jax.tree.map(lambda leaf: leaf[0], tables(senses[None], shown, motion, near[None], config))
        hidden, efforts, others, value = think(weights, wiring.log_speed, before, felt)
        return hidden, jnp.concatenate([to_nerves(efforts[None], body)[0], others, value[None]])

    slopes = jax.jacfwd(run, argnums=(0, 1))(senses, before)
    real = jnp.concatenate([jnp.ones(len(SENSES)), wiring.exists, jnp.zeros(1)])
    whole = jnp.concatenate([jnp.pad(jnp.concatenate(row, axis=1), ((0, 0), (0, 1))) for row in slopes])
    return whole * real * jnp.concatenate([wiring.exists, jnp.ones(N_OUTPUTS)])[:, None]


def mind_of(world: World, config: WorldConfig, spore: jax.Array) -> jax.Array:
    """One spore's mind in one row: id, step, last reward, expected reward, senses, neurons, then `influences`."""
    senses, hidden, _, value = _next_thoughts(world, config)
    spores = world.spores
    first = jnp.stack([part.astype(jnp.float32) for part in (spores.id[spore], world.time, spores.reward[spore], value[spore])])
    return jnp.concatenate([first, senses[spore], hidden[spore], influences(world, config, spore).reshape(-1)])


def snapshot_frame(world: World, config: WorldConfig, block: int) -> dict[str, jax.Array]:
    """What the viewer shows of one moment, with fields averaged over blocks of cells."""

    def coarse(field: jax.Array) -> jax.Array:
        return field.reshape(config.ny // block, block, config.nx // block, block).mean(axis=(1, 3))

    _, ux, uy = moments(world.f)
    flow_x, flow_y = coarse(ux * ~world.solid), coarse(uy * ~world.solid)
    flow_top = jnp.maximum(jnp.maximum(jnp.abs(flow_x).max(), jnp.abs(flow_y).max()), 1e-6)  # sent along, so that slow water keeps its detail in 8 bits
    spores, body = world.spores, present_body(world.spores, config)
    limbs, heading = pose(body, spores.motion, config), spores.motion.heading
    ways = jnp.stack([direction(heading), direction(heading + jnp.pi / 2)], axis=1)
    _, _, wishes, _ = _next_thoughts(world, config)
    return {
        "food": coarse(world.food),
        "dark_food": coarse(world.dark_food),
        "built": coarse(solidity(world.built, config)),
        "carcass": coarse(world.carcass),
        "smell": coarse(world.smell),
        "swirl": coarse(smooth_beside_rock(vorticity(ux, uy), world.solid)),
        "scent": coarse(world.scent),
        "light": coarse(world.light),
        "rot": coarse(world.rot),
        "flow_x": flow_x / flow_top,
        "flow_y": flow_y / flow_top,
        "food_cells": world.food + world.dark_food,
        "steps": world.time,
        "flow_top": flow_top,
        "position": spores.motion.position,
        "heading": spores.motion.heading,
        "fins": limbs.angle - heading[:, None],
        "roots": jnp.einsum("npk,nwk->npw", limbs.root, ways).reshape(config.n_spores, -1),
        "fin_size": body.size,
        "sharp": sharpness(body),
        "width": body.width,
        "sinew": body.muscle,
        "hard": body.hard,
        "fat": body.fat,
        "soak": body.soak,
        "glue": body.glue,
        "flap": body.flap * (1 - body.hard**2),
        "hollow": body.jet,
        "nerve": body.nerve,
        "tank": spores.motion.tank,
        "squirt": spores.squirting,
        "armour": body.armour,
        "jaw": body.jaw,
        "radius": body.radius,
        "stretch": body.length,
        "eyes": jnp.stack([body.eye_place, body.eye_width, body.eye_range], axis=-1).reshape(config.n_spores, -1),
        "grown": growth(spores, config),
        "muscle": spores.muscle,
        "tired": spores.tired,
        "wound": spores.wound / toughness(body, config),
        "hue": spores.genes.hue,
        "shown": shown_hue(spores.genes.hue, spores.look),
        "pattern": shown_pattern(spores.look),
        "state": spores.alive.astype(jnp.float32) + spores.awake,
        "energy": spores.energy / reserve(body, config),
        "eaten": spores.eaten,
        "age": spores.age,
        "generation": spores.generation,
        "id": spores.id,
        "mouth_on": spores.touch.mouth_on,
        "mouthful": (spores.touch.mouthful + spores.touch.mauling) / max(config.bite_strength * config.steps_per_decision, 1e-12),
        "stabbing": spores.touch.stabbing / max(config.bite_strength * config.steps_per_decision, 1e-12),
        "killed": spores.killed & ~spores.alive,
        "scavenged": spores.scavenged / max(config.carcass_bite * config.steps_per_decision, 1e-12),
        "wishes": wishes * spores.awake[:, None],
        "noses": body.nose,
        "parent": spores.parent,
        "children": spores.children,
        "lifespan": allotted(spores, config),
        "resting": spores.resting,
        "learn_rate": spores.genes.learn_rate,
        "explore": spores.genes.explore,
        "gut": spores.genes.gut,
        "tolerance": spores.genes.tolerance,
        "whole": spores.whole,
        "tip_on": spores.tip_on,
        "held": spores.touch.held,
        "choked": 1000 * choking(world, config) / toughness(body, config),
    }


def as_bytes(array: np.ndarray, scale: float | None) -> bytes:
    """Fractions of full colour as 8-bit integers if there is a scale, else float32; padded to a multiple of 4 bytes."""
    if scale is None:
        raw = array.astype("<f4").tobytes()
    else:
        raw = np.round(np.clip(array / scale, -1, 1) * 127).astype(np.int8).tobytes()
    return raw + bytes(-len(raw) % 4)


def record(
    world: World, config: WorldConfig, title: str, note: str, n_frames: int, decisions_per_frame: int = 2, block: int = 2,
    step: Callable[[World], World] | None = None,
) -> tuple[World, Recording]:
    """Run a world on, keeping `n_frames`, one every few decisions. `block` must divide both sides of the box.

    `step` makes one decision, if it is not to be `step_world`.
    """
    if config.nx % block or config.ny % block:
        raise ValueError(f"block {block} does not divide the {config.nx} x {config.ny} box")

    photograph = jax.jit(lambda w: snapshot_frame(w, config, block))
    wire = jax.jit(lambda w: jax.lax.map(lambda spore: influences(w, config, spore), jnp.arange(config.n_spores), batch_size=64))
    every = max(-(-n_frames // BRAIN_FRAMES), 1)
    frames: list[dict[str, np.ndarray]] = []
    brains: list[np.ndarray] = []
    brain_ids: list[np.ndarray] = []
    for number in range(n_frames):
        if number % every == 0:
            brains.append(np.asarray(wire(world)))
            brain_ids.append(np.asarray(world.spores.id))
        frames.append({name: np.asarray(value) for name, value in photograph(world).items()})
        for _ in range(decisions_per_frame):
            world = step_world(world, config) if step is None else step(world)
    kept = {name: np.stack([frame[name] for frame in frames]) for name in frames[0]}
    return world, Recording(
        title=title,
        note=note,
        size=(config.nx, config.ny),
        steps=kept["steps"],
        flow_top=kept["flow_top"],
        fields={name: kept[name] for name in FIELDS},
        tracks={name: kept[name] for name in TRACKS},
        brains=np.stack(brains),
        brain_ids=np.stack(brain_ids),
        solid=np.asarray(world.solid),
        rules=viewer_rules(config),
    )
