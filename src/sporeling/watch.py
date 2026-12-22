"""Run a world and write a replay page to watch: `python -m sporeling.watch`."""

from pathlib import Path

import jax

from sporeling.config import WorldConfig
from sporeling.recording import record
from sporeling.world import create, step_world

# ---- settings ----
OUTPUT = Path(__file__).resolve().parents[2] / "runs" / "watch" / "replay.html"
WORLD = WorldConfig()  # change the world here, e.g. WorldConfig(n_spores=800, food_growth=4e-4)
WARM_UP = 0  # decisions to run before recording starts
N_FRAMES = 500
DECISIONS_PER_FRAME = 2
SEED = 0


def run_watch(output: Path = OUTPUT, config: WorldConfig = WORLD, n_frames: int = N_FRAMES) -> Path:
    """Create a world, run it unrecorded for the warm-up, then record it."""
    world = create(jax.random.key(SEED), config)
    for _ in range(WARM_UP):
        world = step_world(world, config)
    learning = "learn as they go" if config.learn_rate > 0 else "do not learn in this run"
    _, recording = record(
        world,
        config,
        title="A new world",
        note=f"It starts with {config.start_spores} unrelated spores with random bodies and brains, which {learning}.",
        n_frames=n_frames,
        decisions_per_frame=DECISIONS_PER_FRAME,
    )
    return recording.save_html(output)


if __name__ == "__main__":
    print(f"Open {run_watch()}")
