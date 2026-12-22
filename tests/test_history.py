"""Fast runs can be replayed exactly."""

from pathlib import Path

import jax
import numpy as np
import pytest

from sporeling.config import WorldConfig
from sporeling.history import RunInfo, moments_to_watch, read_info, replay_world, run_history
from sporeling.recording import record
from sporeling.world import World, create, step_world

CONFIG = WorldConfig(regions_x=1, regions_y=1, nx=64, ny=48, n_spores=64, start_spores=30, start_energy=0.9, start_growth=1.0, lifespan=4000)


def same(a: World, b: World) -> bool:
    plain = [jax.tree.leaves(w._replace(key=jax.random.key_data(w.key))) for w in (a, b)]
    return all(np.array_equal(x, y) for x, y in zip(*plain, strict=True))


def test_replay_matches_the_original_bit_for_bit(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    run_history(folder, CONFIG, seed=3, decisions=400, decisions_per_stat=10, stats_per_snapshot=20)
    assert len(list((folder / "snapshots").iterdir())) == 3
    step = 330 * CONFIG.steps_per_decision
    replayed, _ = replay_world(folder, step)

    original = create(jax.random.key(3), CONFIG)
    for _ in range(330):  # never touched a snapshot
        original = step_world(original, CONFIG)
    assert int(replayed.time) == step
    assert same(replayed, original)
    assert int(original.tally.births) > 0 and int(original.tally.aged) > 0  # it covers births and deaths
    assert set(moments_to_watch(folder).values()) <= {10 * 8 * i for i in range(1, 41)}


def test_recording_does_not_change_what_happens() -> None:
    world = create(jax.random.key(1), CONFIG)
    recorded, _ = record(world, CONFIG, "t", "n", n_frames=20, decisions_per_frame=2)
    for _ in range(40):
        world = step_world(world, CONFIG)
    assert same(recorded, world)


def test_replay_on_another_kind_of_device_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    run_history(folder, CONFIG, seed=0, decisions=10, decisions_per_stat=5, stats_per_snapshot=2)
    info: RunInfo = read_info(folder).model_copy(update={"device": "another"})
    (folder / "run.json").write_text(info.model_dump_json(), encoding="utf-8")
    with pytest.raises(RuntimeError, match="drift"):
        replay_world(folder, 0)
