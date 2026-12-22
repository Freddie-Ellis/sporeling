"""Render any moment of a fast run: `python -m sporeling.replay`.

The water and everything else are recomputed exactly from the snapshot before the moment.
"""

from pathlib import Path

from sporeling.history import moments_to_watch, read_info, replay_world
from sporeling.recording import record

# ---- settings ----
RUNS = Path(__file__).resolve().parents[2] / "runs" / "history"
ROUND: str | None = None  # such as "20261221-150000-seed0/round-003"; None takes the newest round that finished
STEP: int | None = None  # solver step to centre on; None renders every moment the round flagged
N_FRAMES = 300
DECISIONS_PER_FRAME = 2


def run_replay() -> list[Path]:
    """Write one replay page for each moment, next to the round it came from."""
    place = RUNS / ROUND if ROUND else max(RUNS.glob("*/round-*/longest_lived.npz")).parent
    moments = moments_to_watch(place) if STEP is None else {"Chosen moment": STEP}
    config = read_info(place).config
    pages: list[Path] = []
    for name, step in moments.items():
        half = N_FRAMES // 2 * DECISIONS_PER_FRAME * config.steps_per_decision
        world, _ = replay_world(place, max(0, step - half))
        note = f"Around step {step} of {place.parent.name}, {place.name}. Recomputed exactly from a saved snapshot."
        _, recording = record(world, config, name, note, N_FRAMES, DECISIONS_PER_FRAME)
        pages.append(recording.save_html(place / "replays" / f"step-{step}.html"))
        print(f"{name}: {pages[-1]}", flush=True)
    return pages


if __name__ == "__main__":
    run_replay()
