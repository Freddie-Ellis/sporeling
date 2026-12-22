"""The replay page and the live server send the viewer what it expects."""

import base64
import gzip
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sporeling.body import N_PARTS, to_nerves
from sporeling.brain import CORE, decide
from sporeling.config import WorldConfig
from sporeling.fast import evolve
from sporeling.history import run_history
from sporeling.live import Window, make_server
from sporeling.recording import INFLUENCES, TRACKS, Recording, mind_of, record, snapshot_frame
from sporeling.senses import SENSES
from sporeling.world import create, sense, sorted_senses, step_world

CONFIG = WorldConfig(regions_x=1, regions_y=1, nx=32, ny=32, n_spores=16, start_spores=10)


def small_recording(title: str = "t") -> Recording:
    return record(create(jax.random.key(0), CONFIG), CONFIG, title, "note", n_frames=3)[1]


def test_page_round_trips_the_run(tmp_path: Path) -> None:
    recording = small_recording("a </script> title")
    page = recording.save_html(tmp_path / "new" / "replay.html").read_text(encoding="utf-8")
    data = json.loads(page.split('id="recording">')[1].split("</script>")[0])
    assert data["title"] == recording.title
    blob = gzip.decompress(base64.b64decode(data["blob"]))
    for name in ("position", "energy", "fin_size", "id"):
        want, info = recording.tracks[name], data["arrays"][name]
        got = np.frombuffer(blob, "<f4", count=want.size, offset=info["offset"]).reshape(info["shape"])
        np.testing.assert_array_equal(got, want)
    food, info = recording.fields["food"], data["arrays"]["food"]
    got = np.frombuffer(blob, np.int8, count=food.size, offset=info["offset"]) / 127 * info["scale"]
    np.testing.assert_allclose(got, np.minimum(food, info["scale"]).ravel(), atol=info["scale"] / 200)


def test_a_run_that_blew_up_is_refused() -> None:
    recording = small_recording()
    values = {name: getattr(recording, name) for name in Recording.model_fields}
    with pytest.raises(ValueError, match="blew up"):
        Recording(**(values | {"tracks": recording.tracks | {"energy": np.full_like(recording.tracks["energy"], np.nan)}}))


def test_the_page_sets_the_pace_and_follows_into_the_next_world() -> None:
    window, seen = Window(CONFIG), []
    server = make_server(window, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base, stop = f"http://127.0.0.1:{server.server_port}", threading.Event()

    def run() -> None:
        for number in (1, 2):
            window.begin(number, number > 1)
            world = create(jax.random.key(number), CONFIG)
            for _ in range(40 if number == 1 else 10**6):
                if stop.is_set():
                    return
                window.look_in(world)
                world = step_world(world, CONFIG)
            seen.append(number)

    runner = threading.Thread(target=run)
    runner.start()
    try:
        page = urllib.request.urlopen(f"{base}/").read()
        assert b'"live": true' in page and b'"round": ' in page
        per_spore = sum(int(np.prod(extra)) for extra in TRACKS.values())
        fields = 11 * (16 * 16) + 32 * 32
        mind = 4 + len(SENSES) + CORE + int(np.prod(INFLUENCES))
        everyone = 4 * (2 + per_spore * CONFIG.n_spores)  # the step and the fastest flow come first
        names = list(TRACKS)
        before_id = sum(int(np.prod(TRACKS[name])) for name in names[: names.index("id")])
        steps: dict[str, list[float]] = {}
        for _ in range(30):
            with urllib.request.urlopen(f"{base}/next?decisions=2&spore=3") as reply:
                frame, number = reply.read(), reply.headers["X-Round"]
            assert len(frame) == fields + everyone + 4 * mind
            whose, when = np.frombuffer(frame, "<f4", count=2, offset=fields + everyone)
            ids = np.frombuffer(frame, "<f4", count=CONFIG.n_spores, offset=fields + 8 + 4 * CONFIG.n_spores * before_id)
            assert whose == ids[3] and when == np.frombuffer(frame, "<f4", count=1, offset=fields)[0]
            # what a paused page asks for belongs to the frame it still shows, however far the world has run on
            again = np.frombuffer(urllib.request.urlopen(f"{base}/mind?spore=3").read(), "<f4")
            np.testing.assert_allclose(again, np.frombuffer(frame, "<f4", offset=fields + everyone), atol=1e-4)  # worked out twice, so rounding differs
            steps.setdefault(number, []).append(float(np.frombuffer(frame, "<f4", count=1, offset=fields)[0]))
        assert set(steps) == {"1", "2"} or set(steps) == {"2"}
        assert seen == [1]
        np.testing.assert_array_equal(np.diff(steps["2"]), 16)  # two decisions each: it waited for the page every time
        with pytest.raises(urllib.error.HTTPError, match="400"):
            urllib.request.urlopen(f"{base}/next?decisions=lots")
    finally:
        stop.set()
        runner.join(timeout=30)
        server.shutdown()


def test_wishes_are_what_the_brain_asks_for_next() -> None:
    steady = CONFIG.model_copy(update={"explore": 1e-9})  # but unrelated spores explore at least a little
    world = create(jax.random.key(3), steady)
    for _ in range(5):
        world = step_world(world, steady)
    spores = world.spores
    wished = np.asarray(snapshot_frame(world, steady, 2)["wishes"])
    explore = spores.genes.explore
    minds, action = jax.vmap(decide, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))(
        spores.mind, spores.genes.wiring, spores.genes.weights, spores.genes.learn_rate, explore, sorted_senses(world, sense(world, steady), steady), spores.reward,
        jax.random.split(jax.random.key(0), CONFIG.n_spores), steady,
    )  # fmt: skip
    action = jnp.concatenate([to_nerves(action[:, :N_PARTS], spores.body), action[:, N_PARTS:]], axis=1)
    awake = np.asarray(spores.awake)
    assert awake.any() and not wished[~awake].any()
    np.testing.assert_allclose(wished[awake], np.asarray(action)[awake], atol=5 * float(explore.max()))
    row = np.asarray(mind_of(world, steady, int(np.argmax(awake))))
    first = 4 + len(SENSES)
    np.testing.assert_allclose(row[first : first + CORE], minds.hidden[int(np.argmax(awake))], atol=1e-5)


def test_watching_does_not_change_history(tmp_path: Path) -> None:
    window = Window(CONFIG)
    window.begin(1, False)
    alone = run_history(tmp_path / "a", CONFIG, 1, 20, 5, 2)
    watched = run_history(tmp_path / "b", CONFIG, 1, 20, 5, 2, look_in=window.look_in)
    for a, b in zip(jax.tree.leaves(alone.spores), jax.tree.leaves(watched.spores), strict=True):
        np.testing.assert_array_equal(a, b)
    assert window.world is watched


def test_the_longest_lived_found_the_next_world_by_themselves(tmp_path: Path) -> None:
    begun: list[tuple[int, bool]] = []
    doomed = CONFIG.model_copy(update={"lifespan": 200, "birth_energy": 1.0})
    folder = evolve(doomed, None, 2, 5000, 0, runs=tmp_path, begin=lambda number, founded: begun.append((number, founded)))
    assert begun == [(1, False), (2, True)]
    for place in ("round-001", "round-002"):
        assert int((folder / place / "stats.csv").read_text().splitlines()[-1].split(",")[0]) < 5000 * 8  # it ended early
