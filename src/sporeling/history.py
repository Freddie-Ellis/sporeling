"""Long runs without rendering, and exact replays of any moment in them.

The world is deterministic: its random numbers come from a key stored in its state. So a run keeps only occasional full
snapshots plus cheap statistics, and any moment in between is recomputed from the snapshot before it. The flow is
chaotic, so a replay only matches if the arithmetic is identical: same settings, code, JAX version and kind of device.
`run.json` records those and `replay_world` refuses to replay on a different one.

Two things keep it identical: every step goes through `step_world`, and sums where many spores share a place go through
`grid.add_at`. (XLA's own switch for repeatable GPU sums also works, but nearly doubled the time of a step.)
"""

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel

from sporeling.body import joints, sharpness
from sporeling.brain import connections
from sporeling.config import WorldConfig
from sporeling.contact import find_near
from sporeling.display import ALIKE, hue_gap, shown_hue
from sporeling.founding import next_founders
from sporeling.grid import deposit
from sporeling.life import Founders, growth, present_body, region_of, remember, reserve, toughness
from sporeling.world import World, create, step_world

STATS: tuple[str, ...] = (
    "step",
    "alive",
    "awake",  # share of those alive
    "energy",  # share of a full reserve, as is "wound"
    "age",
    "generation",
    "births",  # since the start, as are the next four
    "arrivals",
    "killed",
    "starved",
    "aged",
    "eaten",  # light food per spore per 1000 steps
    "scavenged",  # carcass, the same
    "bitten",  # wounds, the same
    "dark_eaten",  # dark food, in matter
    "stabbed",
    "fat",  # energy the dead had left that was eaten, the same
    "crowding",
    "neighbours",  # this and the next seven are sums over decisions looked at, one in LOOK_EVERY: see `company`
    "neighbours_alike",
    "attacks",
    "attacks_alike",  # as a share of attacks, below neighbours_alike / neighbours if look-alikes are spared
    "contacts",
    "contacts_resting",
    "bites",
    "bites_resting",  # as a share of bites, above contacts_resting / contacts if resting spores are picked out
    "neurons",
    "connections",
    "trunk_radius",
    "parts",
    "fin_length",  # all parts together
    "spike_length",  # the same, each counted by how sharp it is
    "muscle_length",  # the same, by share of muscle
    "fat_length",
    "joints",  # parts in the longest line from the trunk
    "jaw",
    "armour",
    "trunk_length",  # times longer than wide
    "eyes",
    "nose",  # all noses together
    "grown",  # share of the full body
    "muscle",
    "tired",
    "wound",
    "soak_length",  # all parts, each counted by its share of soaking tissue
    "glue_length",
    "tolerance",
    "built",  # matter laid down, per cell
    "waste",
    "learn_rate",
    "explore",
    "gut",  # share of the gut that suits flesh
    "dark_gut",  # and dark food
    "hunters",  # share of spores with more than half their gut for flesh
    "food",  # per cell, as are the next two
    "dark_food",
    "carcass",
)
LOOK_EVERY: int = 5  # decisions between looks at who is near whom, which take longer than other statistics
BIRTH_COLUMNS: tuple[str, ...] = (
    "step", "id", "parent", "generation", "neurons", "connections", "trunk_radius", "fin_length", "spike_length", "jaw",
    "armour", "learn_rate", "hue", "region", "trunk_length", "eyes", "nose",
    "parts", "muscle_length", "fat_length", "joints", "gut", "dark_gut", "soak_length", "glue_length", "family",
)  # fmt: skip


class RunInfo(BaseModel):
    """What a replay needs to be exact."""

    config: WorldConfig
    seed: int
    jax_version: str
    device: str
    code: str = ""  # fingerprint of the laws; empty in runs from before it was recorded


def read_info(folder: Path) -> RunInfo:
    """The settings a run was made with."""
    return RunInfo.model_validate_json((folder / "run.json").read_text(encoding="utf-8"))


def fingerprint() -> str:
    """Changes whenever a file that decides what happens in the world does."""
    source = Path(__file__).parent
    laws = ("body", "brain", "config", "contact", "display", "genes", "grid", "lbm", "life", "plan", "senses", "world")
    text = "".join((source / f"{name}.py").read_text(encoding="utf-8") for name in laws)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def this_machine() -> tuple[str, str]:
    """JAX version and device name."""
    return jax.__version__, jax.devices()[0].device_kind


def save_snapshot(world: World, path: Path) -> None:
    """Every number in the world, losslessly."""
    leaves = jax.tree.leaves(world._replace(key=jax.random.key_data(world.key)))
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, *(np.asarray(leaf) for leaf in leaves))
    partial.replace(path)  # a run stopped mid-save never leaves a broken snapshot


def load_snapshot(path: Path, config: WorldConfig) -> World:
    """The world saved by `save_snapshot`."""
    shape = jax.eval_shape(lambda key: create(key, config), jax.random.key(0))
    with np.load(path) as saved:
        leaves = [jnp.asarray(saved[f"arr_{i}"]) for i in range(len(saved.files))]
    world: World = jax.tree.unflatten(jax.tree.structure(shape), leaves)
    return world._replace(key=jax.random.wrap_key_data(world.key))


def _mean(values: jax.Array, alive: jax.Array) -> jax.Array:
    """Average over living spores."""
    return (values * alive).sum() / jnp.maximum(alive.sum(), 1)


def save_founders(founders: Founders, path: Path) -> None:
    """Keep a set of spores to found another world with."""
    np.savez_compressed(path, *(np.asarray(leaf) for leaf in jax.tree.leaves(founders)))


def load_founders(path: Path, config: WorldConfig) -> Founders:
    """The spores saved by `save_founders`. Their brains and bodies must have the layout of today's."""
    spores = jax.eval_shape(lambda key: create(key, config), jax.random.key(0)).spores
    shape = Founders(spores.genes, spores.id, spores.family)  # a region is one whole number each, like an id
    with np.load(path) as saved:
        leaves = [jnp.asarray(saved[f"arr_{i}"]) for i in range(len(saved.files))]
    if len(leaves) != len(jax.tree.leaves(shape)):
        raise ValueError(f"the genes in {path} are from before brains or bodies changed or families were followed from world to world, and do not fit this one")
    for want, got in zip(jax.tree.leaves(shape), leaves, strict=True):
        if want.shape[1:] != got.shape[1:]:
            raise ValueError(f"the genes in {path} have shape {got.shape[1:]} where this world needs {want.shape[1:]}")
    return jax.tree.unflatten(jax.tree.structure(shape), leaves)


def longest_lived(world: World, config: WorldConfig) -> Founders:
    """The longest-lived spores of every region of a world, dead or still alive."""
    hall = remember(world.hall, world.spores, world.spores.alive, config, entries=world.hall.score.shape[1])
    home, place = np.nonzero(np.asarray(hall.score) >= 0)
    return Founders(jax.tree.map(lambda gene: gene[home, place], hall.genes), jnp.asarray(home, jnp.int32), hall.family[home, place])


def crowding(world: World, config: WorldConfig) -> jax.Array:
    """Neighbours a spore has nearby compared with an even spread: 1 is random, higher means gathering."""
    alive, position = world.spores.alive, world.spores.motion.position
    count = deposit(alive.astype(jnp.float32), position, config.ny, config.nx)
    for axis in (0, 1):
        count = sum(jnp.roll(count, shift, axis) for shift in range(-4, 5))
    expected = 81 * jnp.maximum(alive.sum(), 1) / (config.nx * config.ny)
    rows = jnp.round(position[:, 1]).astype(jnp.int32) % config.ny
    columns = jnp.round(position[:, 0]).astype(jnp.int32) % config.nx
    return (_mean(count[rows, columns], alive) - 1) / expected


def company(world: World, config: WorldConfig) -> jax.Array:
    """Totals over one decision: spores with another nearby, those that look like the nearest, attacks, attacks on
    look-alikes, spores with another at the mouth, those where it is resting, bites, and bites on a resting one.

    An attack is a bite, on the spore at the mouth, or a stab, counted against the nearest one.
    """
    spores = world.spores
    near = find_near(spores.motion.position, spores.alive, config)
    shown = shown_hue(spores.genes.hue, spores.look)
    other, seen = near.index[:, 0], near.real[:, 0]
    alike = hue_gap(shown, shown[other]) < ALIKE
    touch, prey = spores.touch, spores.touch.mouth_on
    bite = jnp.maximum(touch.mouthful, 0) + touch.mauling
    bite_alike = hue_gap(shown, shown[prey]) < ALIKE
    stab = touch.stabbing * seen
    met = touch.at_mouth & spores.alive & spores.awake
    idle = ~spores.awake[prey]
    bit = met & (bite > 0)
    totals = [seen, seen & alike, bite + stab, bite * bite_alike + stab * alike, met, met & idle, bit, bit & idle]
    return jnp.stack([jnp.asarray(total, jnp.float32).sum() for total in totals])


def _stats(
    world: World, traded: jax.Array, met: jax.Array, steps: int, config: WorldConfig
) -> jax.Array:
    """One row of `STATS`. `traded` is light food eaten, carcass eaten, wounds bitten, dark food eaten, wounds
    stabbed and energy of the dead eaten over the last `steps`,
    and `met` the totals of `company`.
    """
    spores, tally, alive = world.spores, world.tally, world.spores.alive
    body, wiring, now = spores.body, spores.genes.wiring, present_body(spores, config)
    full = reserve(now, config)
    row = [
        world.time,
        alive.sum(),
        _mean(spores.awake, alive),
        _mean(spores.energy / full, alive),
        _mean(spores.age, alive),
        _mean(spores.generation, alive),
        tally.births,
        tally.arrivals,
        tally.killed,
        tally.starved,
        tally.aged,
        *(total / jnp.maximum(alive.sum(), 1) / steps * 1000 for total in traded),
        crowding(world, config),
        *met,
        _mean(wiring.exists.sum(axis=1), alive),
        _mean(connections(wiring), alive),
        _mean(body.radius, alive),
        _mean((body.size > 0).sum(axis=1), alive),
        *(_mean((body.size * share).sum(axis=1), alive) for share in (1.0, sharpness(body), body.muscle, body.fat)),
        _mean(joints(body), alive),
        _mean(body.jaw, alive),
        _mean(body.armour, alive),
        _mean(body.length, alive),
        _mean((body.eye_range > 0.5).sum(axis=1), alive),
        _mean(body.nose.sum(axis=1), alive),
        _mean(growth(spores, config), alive),
        _mean(spores.muscle, alive),
        _mean(spores.tired, alive),
        _mean(spores.wound / toughness(now, config), alive),
        _mean((body.size * body.soak).sum(axis=1), alive),
        _mean((body.size * body.glue).sum(axis=1), alive),
        _mean(spores.genes.tolerance, alive),
        world.built.mean(),
        world.waste.mean(),
        _mean(spores.genes.learn_rate, alive),
        _mean(spores.genes.explore, alive),
        _mean(spores.genes.gut[:, 2], alive),
        _mean(spores.genes.gut[:, 1], alive),
        _mean(spores.genes.gut[:, 2] > 0.5, alive),
        world.food.mean(),
        world.dark_food.mean(),
        world.carcass.mean(),
    ]
    return jnp.stack([jnp.asarray(value, jnp.float32) for value in row])


def _births(world: World, before: jax.Array, config: WorldConfig) -> tuple[jax.Array, jax.Array]:
    """Rows of `BIRTH_COLUMNS` for spores with ids from `before` on, and which rows are real."""
    spores, body = world.spores, world.spores.body
    row = [
        world.time - spores.age,
        spores.id,
        spores.parent,
        spores.generation,
        spores.genes.wiring.exists.sum(axis=1),
        connections(spores.genes.wiring),
        body.radius,
        body.size.sum(axis=1),
        (body.size * sharpness(body)).sum(axis=1),
        body.jaw,
        body.armour,
        spores.genes.learn_rate,
        spores.genes.hue,
        region_of(spores.motion.position, config),
        body.length,
        (body.eye_range > 0.5).sum(axis=1),
        body.nose.sum(axis=1),
        (body.size > 0).sum(axis=1),
        (body.size * body.muscle).sum(axis=1),
        (body.size * body.fat).sum(axis=1),
        joints(body),
        spores.genes.gut[:, 2],
        spores.genes.gut[:, 1],
        (body.size * body.soak).sum(axis=1),
        (body.size * body.glue).sum(axis=1),
        spores.family,
    ]
    return jnp.stack([jnp.asarray(value, jnp.float32) for value in row], axis=1), (spores.id >= before) & (spores.age < world.time)


def run_history(
    folder: Path,
    config: WorldConfig,
    seed: int,
    decisions: int,
    decisions_per_stat: int,
    stats_per_snapshot: int,
    founders: Founders | None = None,
    look_in: Callable[[World], None] | None = None,
) -> World:
    """Run a new world as fast as it goes, until the time is up or everything has died.

    Writes snapshots, `stats.csv`, births in `births.csv` (all but the few that died, and were
    replaced, before the next statistics), and who will found the next world in `founders.npz`,
    with how many came from where in `founders.json`.
    `look_in` is shown the new world and then the world after every decision. It must not change it.
    """
    if decisions * config.steps_per_decision > 2**24:
        raise ValueError("steps are logged as 32-bit floats, which only count exactly to 16.7 million: ask for fewer")
    (folder / "snapshots").mkdir(parents=True, exist_ok=False)
    version, device = this_machine()
    info = RunInfo(config=config, seed=seed, jax_version=version, device=device, code=fingerprint())
    (folder / "run.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")

    steps = decisions_per_stat * config.steps_per_decision
    look = jax.jit(lambda world: company(world, config))
    summarise = jax.jit(lambda world, traded, met: _stats(world, world.tally.traded - traded, met, steps, config))
    newborn = jax.jit(lambda world, before: _births(world, before, config))
    world = create(jax.random.key(seed), config, founders)
    if look_in:
        look_in(world)
    save_snapshot(world, folder / "snapshots" / f"{0:012d}.npz")
    with (
        (folder / "stats.csv").open("w", newline="", encoding="utf-8") as stats_file,
        (folder / "births.csv").open("w", newline="", encoding="utf-8") as births_file,
    ):
        stats, births = csv.writer(stats_file), csv.writer(births_file)
        stats.writerow(STATS)
        births.writerow(BIRTH_COLUMNS)
        for _ in range(-(-decisions // (decisions_per_stat * stats_per_snapshot))):
            kept, arrivals = [], []
            for _ in range(stats_per_snapshot):
                traded, first, met = world.tally.traded, world.tally.next_id, jnp.zeros(8)
                for number in range(decisions_per_stat):
                    world = step_world(world, config)
                    if number % LOOK_EVERY == 0:
                        met += look(world)
                    if look_in:
                        look_in(world)
                kept.append(summarise(world, traded, met))
                arrivals.append(newborn(world, first))
                world.time.block_until_ready()  # do not queue work far ahead: someone may start watching
            rows = np.stack(kept)
            born, real = (np.concatenate([np.asarray(part) for part in parts]) for parts in zip(*arrivals, strict=True))
            if not np.isfinite(rows).all():
                raise FloatingPointError(f"the world blew up before step {int(world.time)}")
            stats.writerows([f"{value:.7g}" for value in row] for row in rows)
            births.writerows([f"{value:.7g}" for value in row] for row in born[real])
            stats_file.flush()
            births_file.flush()
            save_snapshot(world, folder / "snapshots" / f"{int(world.time):012d}.npz")
            if not world.spores.alive.any():
                break
    founders, counts = next_founders(world, config, seed)
    save_founders(founders, folder / "founders.npz")
    (folder / "founders.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return world


def replay_world(folder: Path, step: int) -> tuple[World, WorldConfig]:
    """The world exactly as it was at a solver step (rounded down to a decision), recomputed from the last snapshot."""
    info = read_info(folder)
    if (info.jax_version, info.device) != this_machine():
        raise RuntimeError(
            f"this run was made with JAX {info.jax_version} on {info.device}, but this is JAX {this_machine()[0]} on "
            f"{this_machine()[1]}: the replay would drift away from what happened"
        )
    if info.code != fingerprint():
        raise RuntimeError("the laws have changed since this run, so it can no longer be replayed")
    snapshots = sorted((folder / "snapshots").glob("[0-9]*[0-9].npz"))
    earlier = [path for path in snapshots if int(path.stem) <= step]
    if not earlier:
        raise ValueError(f"no snapshot at or before step {step} in {folder}")
    world = load_snapshot(earlier[-1], info.config)
    for _ in range((step - int(earlier[-1].stem)) // info.config.steps_per_decision):
        world = step_world(world, info.config)
    return world, info.config


def moments_to_watch(folder: Path) -> dict[str, int]:
    """Steps where the statistics were most extreme, skipping the first tenth while the world settles."""
    with (folder / "stats.csv").open(encoding="utf-8") as file:
        rows = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(file)]
    rows = rows[len(rows) // 10 :]
    picks = {
        "Most scavenging": max(rows, key=lambda row: row["scavenged"]),
        "Most biting": max(rows, key=lambda row: row["bitten"]),
        "Most built": max(rows, key=lambda row: row["built"]),
        "Fewest alive": min(rows, key=lambda row: row["alive"]),
        "Most alive": max(rows, key=lambda row: row["alive"]),
        "Most gathered together": max(rows, key=lambda row: row["crowding"]),
        "End of the run": rows[-1],
    }
    found = {name: int(row["step"]) for name, row in picks.items()}
    (folder / "moments.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
    return found
