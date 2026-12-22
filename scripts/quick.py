"""A quick test of the rules: several small worlds side by side, from saved evolved spores, and a short summary.

    wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/quick.sh [src=...] [setting=value ...]

`setting` is any field of `Quick` below or of `WorldConfig`. `src` picks another copy of the rules, such as `runs/hunting/src`.
It answers "does this change break something or shift how spores live"; it is too small and short to show evolution.

Short runs used to spend most of their time compiling, and most of that went on births. So births are compiled apart from the
rest of a decision and both are kept on disk: a change to the rules then compiles only the half it touches. The rules
themselves are the ones in the source, unchanged, but the arithmetic is ordered differently: runs here cannot be replayed.
"""

import hashlib
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import sporeling.world as rules
from sporeling.config import WorldConfig
from sporeling.life import Founders, present_body
from sporeling.grid import sample
from sporeling.world import World


class Quick(BaseModel):
    """Settings of a quick test."""

    model_config = ConfigDict(extra="forbid")

    decisions: int = Field(default=1500, ge=100)
    seeds: int = Field(default=4, ge=1)  # worlds side by side, each with its own water, light and spores
    # full: the real water. simple: pushes linger and spread but make no pressure and carry nothing along.
    # drift: only the slow current, so nobody leaves a wake.
    water: Literal["full", "simple", "drift"] = "full"
    # auto: carry on from the saved worlds, or found new ones with their longest-lived spores if a changed setting only
    # matters when a world is made. saved, founders and random force one of the three.
    start: Literal["auto", "saved", "founders", "random"] = "auto"


# ---- settings ----
SMALL: dict[str, int] = {"nx": 160, "ny": 128, "n_spores": 60, "start_spores": 30, "suns": 10}  # the same room and light each as the real world
WARM_UP = 4000  # decisions from random spores that make the saved worlds
SAVED_SEEDS = 4  # worlds saved; more `seeds` than this reuse them with other random numbers
CHECK_EVERY = 100  # decisions between checks for numbers that are not finite
OUTPUT = Path(__file__).resolve().parents[1] / "runs" / "quick"
CACHE = Path.home() / ".cache" / "sporeling-quick"  # compiled code
# settings that do nothing, or not all they should, once a world exists
MAKING: tuple[str, ...] = (
    "nx", "ny", "n_spores", "start_spores", "regions_x", "regions_y", "wall", "gap", "habitat_size", "calm", "fast", "rocks",
    "rock_size", "matter", "suns", "start_growth", "start_energy",
)  # fmt: skip


class Sums(BaseModel):
    """What happened in each world, one number per seed."""

    alive_at_start: list[int]
    alive: list[int]
    births: list[int]
    killed: list[int]
    starved: list[int]
    aged: list[int]
    awake: list[float]  # share of the living, averaged over the run, as are the next two
    eating: list[float]  # share of awake spores with food under them that they are taking
    speed: list[float]  # through the water, cells per step
    from_light_food: list[float]  # share of the energy eaten, before the gut takes its toll
    from_dark_food: list[float]
    from_carcasses: list[float]  # flesh and the energy left in it
    bitten: list[float]  # wounds bitten, compared with the energy eaten; the biter gets none
    parts: list[float]  # pieces per living spore at the end, as are the next two
    muscle: list[float]  # length of limb, counted by share of muscle
    generation: list[float]


def thin_water(mode: str) -> None:
    """Swap the solver for a cheaper one that keeps only density and velocity, as `World.f` of shape (3, ny, nx)."""

    def spread(f: jax.Array, omega: float, force: jax.Array) -> jax.Array:
        u = f[1:] + force
        around = sum(jnp.roll(u, shift, axis) for shift in (1, -1) for axis in (1, 2))
        return f.at[1:].set(u + (1 / omega - 0.5) / 3 * (around - 4 * u))

    rules.stream = lambda f, solid: f
    rules.moments = lambda f: (f[0], f[1], f[2])
    rules.collide = spread if mode == "simple" else lambda f, omega, force: f


def current(world: World, config: WorldConfig) -> jax.Array:
    """The undisturbed current as thin water."""
    velocity, _ = rules._stirring(config, world.stirring_phase, world.flow)
    return jnp.concatenate([jnp.ones((1, config.ny, config.nx)), velocity * ~world.solid])


def split_step(config: WorldConfig, water: str) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """A decision in two halves, for many worlds at once: all but the births, and the births."""
    bear = rules.reproduce
    asked: list[tuple[Any, ...]] = []

    def later(key: jax.Array, spores: Any, tally: Any, *rest: Any) -> tuple[Any, Any]:
        asked.append((key, *(part for part in rest if isinstance(part, jax.Array))))
        return spores, tally

    def live(world: World) -> tuple[World, tuple[Any, ...], jax.Array]:
        asked.clear()
        if water == "drift":
            world = world._replace(f=current(world, config))
        rules.reproduce = later
        try:
            new = rules.advance(world, config)
        finally:
            rules.reproduce = bear
        old, now = world.spores, new.spores
        body = present_body(old, config)
        under = (now.eaten - old.eaten) / (config.bite * config.steps_per_decision * jnp.pi * body.radius**2)
        _, ux, uy = rules.moments(new.f)
        slip = now.motion.velocity - sample(jnp.stack([ux, uy], axis=-1), now.motion.position)
        seen = [now.alive, old.awake, old.awake & (under > 0.05), old.awake * jnp.linalg.norm(slip, axis=-1)]
        return new, asked[0], jnp.stack([part.sum().astype(jnp.float32) for part in seen])

    def births(world: World, wish: tuple[Any, ...]) -> World:
        key, *rest = wish
        spores, tally = bear(key, world.spores, world.tally, *rest, config)
        return world._replace(spores=spores, tally=tally)

    def births_if_any(worlds: World, wish: tuple[Any, ...]) -> World:
        # a birth needs a wish above 0, so most decisions can skip the slow growing of bodies
        spores = worlds.spores
        few = spores.alive.sum(axis=1) < config.min_spores
        likely = (spores.awake & (wish[1] > 0) & (spores.energy > 0.5 * config.birth_energy * least(worlds))).any() | few.any()
        return jax.lax.cond(likely, jax.vmap(births), lambda worlds, wish: worlds, worlds, wish)

    def least(worlds: World) -> jax.Array:
        return jax.vmap(lambda world: rules.reserve(present_body(world.spores, config), config))(worlds)

    return jax.vmap(live), births_if_any


def make(keys: jax.Array, config: WorldConfig, founders: Founders | None) -> World:
    """New worlds, one per key."""
    if founders is None:
        return jax.jit(jax.vmap(lambda key: rules.create(key, config)))(keys)
    return jax.jit(jax.vmap(lambda key, own: rules.create(key, config, own)))(keys, founders)


def broken(worlds: World) -> jax.Array:
    """Which leaves hold a number that is not finite."""
    leaves = jax.tree.leaves(worlds._replace(key=jnp.zeros(())))
    return jnp.stack([~jnp.isfinite(leaf).all() for leaf in leaves])


def run(worlds: World, config: WorldConfig, decisions: int, water: str) -> tuple[World, Sums, str, dict[str, float]]:
    """Run every world and count what happened. Also what went wrong, if anything, and the seconds each part took."""
    begun = time.perf_counter()
    live, births = split_step(config, water)
    new, wish, _ = jax.eval_shape(live, worlds)
    jobs = [jax.jit(live).lower(worlds), jax.jit(births).lower(new, wish), jax.jit(broken).lower(worlds)]
    traced = time.perf_counter()
    with ThreadPoolExecutor(len(jobs)) as pool:
        live, births, broken_now = pool.map(lambda job: job.compile(), jobs)
    compiled = time.perf_counter()

    first, totals, wrong = worlds, 0.0, ""
    for number in range(1, decisions + 1):
        worlds, wish, seen = live(worlds)
        worlds, totals = births(worlds, wish), totals + seen
        if number % CHECK_EVERY == 0 or number == decisions:
            bad = np.flatnonzero(np.asarray(broken_now(worlds)))
            if bad.size:
                names = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(worlds)]
                wrong = f"not finite by decision {number}: " + ", ".join(names[i] for i in bad[:8])
                break
    alive, awake, eating, speed = np.asarray(totals).T
    gone = {name: np.asarray(getattr(worlds.tally, name) - getattr(first.tally, name)) for name in ("births", "killed", "starved", "aged")}
    traded = np.asarray(worlds.tally.traded - first.tally.traded)
    plants, dark, flesh = config.energy_per_food * traded[:, 0], config.energy_per_dark * traded[:, 3], config.energy_per_carcass * traded[:, 1] + traded[:, 5]
    meals = np.maximum(plants + dark + flesh, 1e-9)
    body, here = worlds.spores.body, np.asarray(worlds.spores.alive)
    each = lambda values: ((np.asarray(values) * here).sum(axis=1) / np.maximum(here.sum(axis=1), 1)).tolist()  # noqa: E731
    sums = Sums(
        alive_at_start=np.asarray(first.spores.alive.sum(axis=1)).tolist(),
        alive=np.asarray(worlds.spores.alive.sum(axis=1)).tolist(),
        **{name: count.tolist() for name, count in gone.items()},
        awake=(awake / np.maximum(alive, 1)).tolist(),
        eating=(eating / np.maximum(awake, 1)).tolist(),
        speed=(speed / np.maximum(awake, 1)).tolist(),
        from_light_food=(plants / meals).tolist(),
        from_dark_food=(dark / meals).tolist(),
        from_carcasses=(flesh / meals).tolist(),
        bitten=(traded[:, 2] / meals).tolist(),
        **{name: each(values) for name, values in {"parts": (body.size > 0).sum(axis=2), "muscle": (body.size * body.muscle).sum(axis=2), "generation": worlds.spores.generation}.items()},
    )
    seconds = {"trace": traced - begun, "compile": compiled - traced, "run": time.perf_counter() - compiled}
    return worlds, sums, wrong, seconds


def saved_worlds() -> tuple[World, WorldConfig]:
    """Worlds of evolved spores that fit these rules, made now if there are none."""
    config = WorldConfig(**SMALL)
    keys = jax.random.split(jax.random.key(0), SAVED_SEEDS)
    shape = jax.eval_shape(jax.vmap(lambda key: rules.create(key, config)), keys)
    # the names matter as well as the sizes: two rules could keep different things in arrays of the same size
    parts = [f"{jax.tree_util.keystr(path)}{leaf.shape}{leaf.dtype}" for path, leaf in jax.tree_util.tree_leaves_with_path(shape)]
    path = OUTPUT / "starts" / f"{hashlib.sha256(''.join(parts).encode()).hexdigest()[:12]}.npz"
    if not path.exists():
        print(f"No saved worlds fit these rules: evolving {SAVED_SEEDS} for {WARM_UP} decisions first (only this once)", flush=True)
        worlds, sums, wrong, _ = run(make(keys, config, None), config, WARM_UP, "full")
        if wrong or min(sums.alive) == 0:
            raise RuntimeError(f"cannot make saved worlds: {wrong or 'a world died out'}. Try start=random")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        leaves = jax.tree.leaves(worlds._replace(key=jax.random.key_data(worlds.key)))
        np.savez_compressed(partial, *(np.asarray(leaf) for leaf in leaves))
        path.with_suffix(".json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
        partial.replace(path)
    with np.load(path) as saved:
        leaves = [jnp.asarray(saved[f"arr_{i}"]) for i in range(len(saved.files))]
    worlds = jax.tree.unflatten(jax.tree.structure(shape), leaves)
    made_with = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    known = {name: value for name, value in made_with.items() if name in WorldConfig.model_fields}
    return worlds._replace(key=jax.random.wrap_key_data(worlds.key)), WorldConfig(**known)


def begin(quick: Quick, config: WorldConfig) -> tuple[World, str]:
    """The worlds a test starts from, and how to describe them."""
    keys = jax.random.split(jax.random.key(1), quick.seeds)
    if quick.start == "random":
        return make(keys, config, None), "new worlds of random spores"
    worlds, before = saved_worlds()
    turn = jnp.arange(quick.seeds) % SAVED_SEEDS
    changed = [name for name in MAKING if getattr(config, name) != getattr(before, name)]
    if quick.start == "founders" or (quick.start == "auto" and changed):
        hall = jax.tree.map(lambda leaf: leaf[turn, 0], worlds.hall)
        lived = int((np.asarray(hall.score) >= 0).sum(axis=1).min())  # places in the hall that every world has filled
        founders = Founders(jax.tree.map(lambda gene: gene[:, :lived], hall.genes), jnp.zeros((quick.seeds, lived), jnp.int32), hall.family[:, :lived])
        why = f" ({', '.join(changed)} changed: compare with start=founders)" if changed else ""
        return make(keys, config, founders), f"new worlds founded by {lived} evolved spores each{why}"
    if changed:
        print(f"Warning: {', '.join(changed)} cannot take full effect in saved worlds", flush=True)
    worlds = jax.tree.map(lambda leaf: leaf[turn], worlds)
    return worlds._replace(key=jax.random.split(jax.random.key(2), quick.seeds)), "saved worlds of evolved spores"


def report(sums: Sums) -> str:
    """The numbers of every seed and their average, as text."""
    lines = [f"{'':24}{'mean':>8}   each seed"]
    for name, values in sums.model_dump().items():
        style = "{:.4f}" if name == "speed" else "{:.2f}" if name in ("parts", "muscle", "generation") else "{:.1%}" if isinstance(values[0], float) else "{:.0f}"
        mean = f"{np.mean(values):.1f}" if style == "{:.0f}" else style.format(np.mean(values))
        lines.append(f"{name.replace('_', ' '):24}{mean:>8}   {'  '.join(style.format(value) for value in values)}")
    return "\n".join(lines)


def run_quick(given: dict[str, str]) -> Sums:
    """Test the rules with these settings, print a summary and keep it."""
    begun = time.perf_counter()
    jax.config.update("jax_compilation_cache_dir", str(CACHE))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    quick = Quick(**{name: value for name, value in given.items() if name in Quick.model_fields})
    changes = {name: value for name, value in given.items() if name not in Quick.model_fields}
    config = WorldConfig(**{**SMALL, **changes})
    worlds, origin = begin(quick, config)
    if quick.water != "full":
        thin_water(quick.water)
        worlds = worlds._replace(f=jax.vmap(lambda world: current(world, config))(worlds))
    ready = time.perf_counter()
    _, sums, wrong, seconds = run(worlds, config, quick.decisions, quick.water)

    source = Path(rules.__file__).parent
    print(f"\nRules in {source}; changed: {', '.join(f'{k}={v}' for k, v in changes.items()) or 'nothing'}")
    print(f"{quick.seeds} {origin}, {config.nx} x {config.ny}, {quick.decisions} decisions, {quick.water} water\n")
    print(report(sums))
    print(f"\n{'BROKEN: ' + wrong if wrong else 'Every number stayed finite.'}")
    spent = {"start": ready - begun, **seconds}
    print(f"{time.perf_counter() - begun:.0f} s: " + ", ".join(f"{name} {value:.0f}" for name, value in spent.items()))
    folder = OUTPUT / "results"
    folder.mkdir(parents=True, exist_ok=True)
    kept = {"rules": str(source), "quick": quick.model_dump(), "changes": changes, "origin": origin, "wrong": wrong, "seconds": spent}
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({**kept, "sums": sums.model_dump()}, indent=2), encoding="utf-8")
    return sums


if __name__ == "__main__":
    run_quick(dict(pair.split("=", 1) for pair in sys.argv[1:]))
