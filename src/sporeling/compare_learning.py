"""Does learning help? The same worlds with learning off and on: `python -m sporeling.compare_learning`.

Worlds with the same seed start identical, so each learning rate is compared with no learning seed by seed.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from pydantic import BaseModel

from sporeling.config import WorldConfig
from sporeling.life import present_body, reserve
from sporeling.world import World, advance, create

# ---- settings ----
OUTPUT = Path(__file__).resolve().parents[2] / "runs" / "learning"
WORLD = WorldConfig()
LEARN_RATES = [0.0, 3e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2]
DECISIONS = 8000
MEASURED = 2000  # the averages cover the last this many decisions


class Outcome(BaseModel):
    """Averages over spores and the measured decisions."""

    learn_rate: float
    seed: int
    awake: float
    energy: float
    food_eaten: float  # per spore per 1000 solver steps


def live(learn_rate: float, seed: int) -> Outcome:
    """One world from birth to the end of the measurement."""
    config = WORLD.model_copy(update={"learn_rate": learn_rate})

    def one(world: World, _: None) -> tuple[World, jax.Array]:
        world = advance(world, config)
        return world, jnp.stack([world.spores.awake.mean(), (world.spores.energy / reserve(present_body(world.spores, config), config)).mean()])

    @jax.jit
    def whole(world: World) -> tuple[jax.Array, jax.Array]:
        world = jax.lax.fori_loop(0, DECISIONS - MEASURED, lambda _, w: advance(w, config), world)
        end, rows = jax.lax.scan(one, world, None, length=MEASURED)
        return rows.mean(axis=0), (end.spores.eaten - world.spores.eaten).mean()

    (awake, energy), eaten = whole(create(jax.random.key(seed), config))
    return Outcome(
        learn_rate=learn_rate,
        seed=seed,
        awake=float(awake),
        energy=float(energy),
        food_eaten=float(eaten) / (MEASURED * config.steps_per_decision) * 1000,
    )


def run_compare_learning() -> None:
    """Run every combination, printing and saving as they finish."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outcomes: list[Outcome] = []
    for seed in SEEDS:
        for learn_rate in LEARN_RATES:
            outcomes.append(live(learn_rate, seed))
            print(outcomes[-1], flush=True)
            record = {"world": WORLD.model_dump(), "outcomes": [o.model_dump() for o in outcomes]}
            (OUTPUT / "outcomes.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_compare_learning()
