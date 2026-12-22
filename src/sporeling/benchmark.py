"""Measure how many learning spores this machine can run: `python -m sporeling.benchmark`.

Every spore senses, thinks, learns, swims and eats in one shared world. The box grows with the population, so each
spore keeps the same room. Results go to `runs/benchmark/`.
"""

import json
import time
from pathlib import Path

import jax
from pydantic import BaseModel

from sporeling.config import WorldConfig
from sporeling.world import World, create, step_world

# ---- settings ----
OUTPUT = Path(__file__).resolve().parents[2] / "runs" / "benchmark"
SIDES = [128, 256, 512, 1024]  # box sizes tried, in cells
CELLS_PER_SPORE = 64  # room for each spore, 8 x 8 cells
SECONDS = 5.0  # least time measured for each size
SEED = 0


class Result(BaseModel):
    """Speed of one world size."""

    device: str
    n_spores: int
    side: int
    steps_per_second: float  # solver steps
    decisions_per_second: float  # by each spore


def measure(side: int) -> Result:
    """Time a square world after compiling it."""
    config = WorldConfig(nx=side, ny=side, n_spores=side * side // CELLS_PER_SPORE, regions_x=1, regions_y=1)
    chunk = 10

    def run(world: World) -> World:
        for _ in range(chunk):
            world = step_world(world, config)
        return world

    world = jax.block_until_ready(run(create(jax.random.key(SEED), config)))
    decisions, start = 0, time.perf_counter()
    while time.perf_counter() - start < SECONDS:
        world = jax.block_until_ready(run(world))
        decisions += chunk
    rate = decisions / (time.perf_counter() - start)
    return Result(
        device=jax.devices()[0].device_kind,
        n_spores=config.n_spores,
        side=side,
        steps_per_second=rate * config.steps_per_decision,
        decisions_per_second=rate,
    )


def run_benchmark() -> None:
    """Measure every size, print a table and save it."""
    results: list[Result] = []
    print(f"{'spores':>7} {'box':>11} {'steps/s':>9} {'decisions/s each':>17}")
    for side in SIDES:
        try:
            r = measure(side)
        except Exception as error:  # noqa: BLE001 - JAX raises backend-specific types when memory runs out
            print(f"{side * side // CELLS_PER_SPORE:>7} {side:>5}x{side:<5} failed: {str(error)[:80]}")
            break
        results.append(r)
        print(f"{r.n_spores:>7} {side:>5}x{side:<5} {r.steps_per_second:>9.0f} {r.decisions_per_second:>17.1f}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{jax.default_backend()}.json"
    path.write_text(json.dumps([r.model_dump() for r in results], indent=2), encoding="utf-8")
    print(f"{jax.devices()[0].device_kind}: saved {path}")


if __name__ == "__main__":
    run_benchmark()
