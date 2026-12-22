"""Watch evolution as it happens: `python -m sporeling.live`.

This is the same run as `python -m sporeling.fast`, with a window onto it. While a page is playing, the world runs at the
speed the page asks for. When nobody is watching, or the page is paused, it runs as fast as it can. A round ends when its
time is up or everything has died, and a mix of its spores and new ones found the next by themselves; the page follows.
Only this computer can reach the page. Stop it with Ctrl+C.
"""

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.brain import ACTIONS, SIZE
from sporeling.config import WorldConfig
from sporeling.fast import evolve, newest_survivors
from sporeling.recording import DATA_MARK, FIELDS, INFLUENCES, TRACKS, VIEWER, mind_of, pack_rocks, snapshot_frame, viewer_rules
from sporeling.senses import SENSES
from sporeling.world import World

# ---- settings ----
CACHE = Path(__file__).resolve().parents[2] / "runs" / "compiled"  # safe to delete
WORLD = WorldConfig()  # change the world here
DECISIONS = 30_000  # most in one round
SEED = 0
USE_SURVIVORS = True  # carry on from the last finished round, if there are any
PORT = 8766
BLOCK = 2  # cells averaged into one pixel, each way
OPEN_BROWSER = True
MAX_DECISIONS_PER_FRAME = 64
PATIENCE = 0.4  # seconds the world waits for a watching page to ask for its next frame
STARTING = 300.0  # seconds a page waits for a world that is still being made


class Window:
    """Shows a running world to a page, and lets the page set the pace while it is playing."""

    def __init__(self, config: WorldConfig) -> None:
        self.config = config
        self.viewer = VIEWER.read_text(encoding="utf-8")  # kept, so later changes to the file cannot break this world
        self.world: World | None = None
        self.number = 0  # of the round
        self.founded = False
        self._changed = threading.Condition()
        self._wanted: int | None = None  # decisions until the frame a page is waiting for
        self._spore = 0  # place of the spore whose mind goes with that frame
        self._last_shown: World | None = None  # the world of the last frame, which a paused page still shows
        self._frame_bytes: bytes | None = None
        self._last_asked = -1e9
        self._paced = True
        self._frame = jax.jit(lambda w: snapshot_frame(w, config, BLOCK))
        self._packed = jax.jit(self._pack)
        self._mind = jax.jit(lambda w, spore: mind_of(w, config, spore))
        # fixed colour scales, so colours keep their meaning while watching
        self.scales: dict[str, float] = {
            "food": 1.0,
            "dark_food": 1.0,
            "built": 1.0,
            "light": config.daylight + (1 - config.daylight) * config.sun_light,  # the middle of a spot in shallow water
            "rot": 0.01 * config.carcass_smell,  # about twice what a fresh carcass smells like close by
            "flow_x": 1.0,  # a share of the fastest flow, which comes with each frame
            "flow_y": 1.0,
            "food_cells": 1.0,
            "carcass": 0.3,
            "smell": min(3 * config.matter, 1.0),
            "swirl": max(config.current, 0.01) / 3,  # wakes stay below full colour, so their shape shows
            "scent": 10 * config.scent_release,
        }

    # ---- called by the run ----
    def begin(self, number: int, founded: bool) -> None:
        """A new round is about to be made."""
        with self._changed:
            self.world, self.number, self.founded = None, number, founded

    def look_in(self, world: World) -> None:
        """The world after another decision. Waits for the page if it is playing and has not asked for more yet."""
        with self._changed:
            self.world = world
            self._changed.notify_all()
            if self._paced:
                left = PATIENCE - (time.monotonic() - self._last_asked)
                self._changed.wait_for(lambda: self._wanted is not None, timeout=max(left, 0))
            if self._wanted is None:
                return
            self._wanted -= 1
            if self._wanted <= 0:
                self._frame_bytes, self._wanted = np.asarray(self._packed(world, self._spore)).tobytes(), None
                self._last_shown = world
                self._last_asked = time.monotonic()
                self._changed.notify_all()

    # ---- called by the page ----
    def next_frame(self, decisions: int, paced: bool = True, spore: int = 0) -> tuple[bytes, int]:
        """The world this many decisions from now with the mind of one spore, and the number of its round."""
        with self._changed:
            self._frame_bytes, self._wanted, self._paced, self._spore = None, decisions, paced, spore
            self._last_asked = time.monotonic()
            self._changed.notify_all()
            if not self._changed.wait_for(lambda: self._frame_bytes is not None, timeout=STARTING):
                self._wanted = None
                raise TimeoutError("the world has not moved for a long time")
            assert self._frame_bytes is not None
            return self._frame_bytes, self.number

    def _present(self) -> World:
        with self._changed:
            if not self._changed.wait_for(lambda: self.world is not None, timeout=STARTING):
                raise TimeoutError("the world is not ready yet")
            assert self.world is not None
            return self.world

    def page(self) -> bytes:
        """The viewer in live mode."""
        world = self._present()
        frame = jax.eval_shape(lambda w: snapshot_frame(w, self.config, BLOCK), world)
        arrays = {name: {"shape": [1, *value.shape], "scale": self.scales.get(name)} for name, value in frame.items()}
        arrays["brains"] = {"shape": [1, self.config.n_spores, *INFLUENCES], "scale": None}
        origin = (
            "founded by a mix from the world before it: mutated offspring of its survivors and longest-lived, its most different spores, and new random ones"
            if self.founded
            else "started from unrelated spores with random bodies and brains"
        )
        data = {
            "live": True,
            "round": self.number,
            "title": f"Evolution, world {self.number}",
            "note": f"This world was {origin}. While you watch, it runs at the speed you choose; paused or closed, it runs flat out.",
            "size": [self.config.nx, self.config.ny],
            "senses": SENSES,
            "rocks": pack_rocks(np.asarray(world.solid)),
            "actions": ACTIONS,
            "cluster": SIZE,
            "rules": viewer_rules(self.config),
            "arrays": arrays,
        }
        return self.viewer.replace(DATA_MARK, json.dumps(data)).encode("utf-8")

    def _pack(self, world: World, spore: jax.Array) -> jax.Array:
        """A frame and one spore's mind as one run of bytes, laid out as `as_bytes` would: one transfer from the GPU
        instead of fifty.
        """
        frame = snapshot_frame(world, self.config, BLOCK)
        parts: list[jax.Array] = []
        for name in (*FIELDS, "steps", "flow_top", *TRACKS):
            scale, values = self.scales.get(name), frame[name].reshape(-1)
            if scale is None:
                parts.append(jax.lax.bitcast_convert_type(values.astype(jnp.float32), jnp.uint8).reshape(-1))
            else:
                small = jnp.round(jnp.clip(values / scale, -1, 1) * 127).astype(jnp.int8)
                parts.append(jnp.pad(jax.lax.bitcast_convert_type(small, jnp.uint8), (0, -small.size % 4)))
        parts.append(jax.lax.bitcast_convert_type(mind_of(world, self.config, spore), jnp.uint8).reshape(-1))
        return jnp.concatenate(parts)

    def mind(self, spore: int) -> bytes:
        """The mind of one spore, see `mind_of`, in the frame a page got last: the world itself may have run on since."""
        world = self._last_shown
        return np.asarray(self._mind(self._present() if world is None else world, spore)).astype("<f4").tobytes()

    def place(self, query: dict[str, list[str]]) -> int:
        """The place in the world a page asks about."""
        return min(max(int(query.get("spore", ["0"])[0]), 0), self.config.n_spores - 1)


def make_server(window: Window, port: int) -> HTTPServer:
    """A server for one viewer, reachable from this computer only."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - name set by the standard library
            url = urlparse(self.path)
            query = parse_qs(url.query)
            try:
                if url.path == "/":
                    self._reply(200, window.page(), "text/html; charset=utf-8")
                elif url.path == "/next":
                    decisions = min(max(int(query["decisions"][0]), 1), MAX_DECISIONS_PER_FRAME)
                    frame, number = window.next_frame(decisions, "flat" not in query, window.place(query))
                    self._reply(200, frame, "application/octet-stream", number)
                elif url.path == "/mind":
                    self._reply(200, window.mind(window.place(query)), "application/octet-stream")
                else:
                    self._reply(404, b"not found", "text/plain")
            except (KeyError, ValueError) as error:
                self._reply(400, f"bad request: {error}".encode(), "text/plain")
            except TimeoutError as error:
                self._reply(503, str(error).encode(), "text/plain")
            except ConnectionError:
                pass  # the page was closed while it waited

        def _reply(self, status: int, body: bytes, kind: str, number: int | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if number is not None:
                self.send_header("X-Round", str(number))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - name set by the standard library
            """Stay quiet: there is a request for every frame."""

    return HTTPServer(("127.0.0.1", port), Handler)


def run_live() -> None:
    """Evolve until stopped, with the page open."""
    CACHE.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(CACHE))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    address, window = f"http://localhost:{PORT}", Window(WORLD)
    try:
        server = make_server(window, PORT)
    except OSError as error:
        print(f"Could not open {address}: {error}. Is another world already running? Close it, or change PORT.")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Watch at {address}. The first start takes a minute or so before the page fills. Ctrl+C stops the run.", flush=True)
    if OPEN_BROWSER:
        webbrowser.open(address)
    founders = newest_survivors(WORLD) if USE_SURVIVORS else None
    try:
        evolve(WORLD, founders, None, DECISIONS, SEED, begin=window.begin, look_in=window.look_in)
    except KeyboardInterrupt:
        print("Stopped. Finished rounds are kept.")


if __name__ == "__main__":
    run_live()
