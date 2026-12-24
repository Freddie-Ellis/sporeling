"""Eyes and noses."""

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.body import N_EYES, N_NERVES, N_PARTS, N_SENSORS, Motion, pose
from sporeling.config import WorldConfig
from sporeling.contact import find_near
from sporeling.plan import grow_bodies, random_recipes
from sporeling.senses import SEEN, SENSES, look_out, tables

CONFIG = WorldConfig(regions_x=1, regions_y=1, nx=64, ny=32).model_copy(update={"n_spores": 2})


def view(
    where: tuple[float, float], eye: tuple[float, float, float] = (0.0, 0.5, 8.0), wall: float | None = None, **other: object
) -> dict[str, float]:
    """What spore 0, at (62, 16) facing +x with one eye, sees of spore 1 at `where`. `eye` is place, half-width, range."""
    body = grow_bodies(random_recipes(jax.random.key(0), 2, CONFIG))
    one = jnp.zeros((2, N_EYES)).at[0, 0]
    body = body._replace(
        radius=jnp.array([1.0, 1.5]),
        length=jnp.ones(2),
        eye_place=one.set(eye[0]),
        eye_width=jnp.full((2, N_EYES), eye[1]),
        eye_range=one.set(eye[2]),
    )
    position = jnp.array([[62.0, 16.0], where])
    velocity = jnp.array([[0.0, 0.0], other.get("velocity", (0.0, 0.0))])
    motion = Motion(position, velocity, jnp.zeros(2), jnp.zeros(2), jnp.zeros((2, N_NERVES)), jnp.zeros((2, N_NERVES)), jnp.zeros(2), jnp.zeros((2, N_PARTS)), jnp.zeros((2, N_PARTS)))
    solid = jnp.zeros((CONFIG.ny, CONFIG.nx))
    solid = solid if wall is None else solid.at[:, int(wall)].set(1.0).at[:, int(wall) + 1].set(1.0)
    built = jnp.zeros_like(solid) if "built" not in other else jnp.zeros_like(solid).at[:, int(other["built"])].set(0.9).at[:, int(other["built"]) + 1].set(0.9)
    carcass = jnp.zeros_like(solid)
    if "carcass" in other:
        carcass = carcass.at[other["carcass"][1], other["carcass"][0]].set(0.1)
    beating = jnp.array([0.0, float(other.get("beating", 0.0))])
    near = find_near(position, jnp.ones(2, dtype=bool), CONFIG)
    seen = look_out(body, motion, jnp.array([0.2, 0.75]), jnp.zeros((2, 2)), beating, near, solid, built, carcass, CONFIG)
    return dict(zip(SEEN, np.asarray(seen)[0, 0].tolist(), strict=True))


def test_an_eye_sees_only_within_its_cone_and_range_even_across_the_edge() -> None:
    assert abs(view((2.0, 16.0))["spore"] - 0.5) < 1e-5  # 4 cells away, half its range
    assert not any(view((62.0, 20.0)).values())  # to the side
    assert view((62.0, 20.0), eye=(np.pi / 2, 0.5, 8.0))["spore"] > 0  # unless the eye points there
    assert not any(view((2.0, 16.0), eye=(0.0, 0.5, 3.0)).values())  # too far
    assert not any(view((2.0, 16.0), eye=(0.0, 0.5, 0.0)).values())  # no eye


def test_an_eye_sees_what_the_other_is_like_and_is_doing() -> None:
    plain = view((2.0, 16.0))
    np.testing.assert_allclose([plain["colour"], plain["tint"]], [0.0, -1.0], atol=1e-5)  # three quarters round the colour circle
    assert plain["size"] == 0.75 and abs(plain["closing"]) + abs(plain["crossing"]) + plain["beating"] == 0
    busy = view((2.0, 16.0), beating=0.5, velocity=(-0.04, 0.04))
    assert busy["beating"] == 0.5 and busy["closing"] > 0.5 and busy["crossing"] > 0.5


def test_thick_built_matter_is_seen_and_hides_what_is_behind_it() -> None:
    assert view((4.0, 16.0), built=0)["spore"] == 0 < view((4.0, 16.0), built=0)["built"]


def test_rock_hides_what_is_behind_it() -> None:
    assert view((4.0, 16.0))["spore"] > 0
    assert view((4.0, 16.0), wall=0)["spore"] == 0


def test_an_eye_sees_rock() -> None:
    assert view((30.0, 5.0))["rock"] == 0
    assert view((30.0, 5.0), wall=3)["rock"] > 0


def test_an_eye_sees_a_carcass_anywhere_in_its_view_unless_rock_hides_it() -> None:
    away = (30.0, 5.0)  # the other spore is out of sight
    ahead, further = view(away, carcass=(1, 16)), view(away, carcass=(4, 16))
    assert ahead["carcass"] > further["carcass"] > 0 == ahead["spore"] == ahead["rock"]
    assert view(away, carcass=(2, 18))["carcass"] > 0  # to one side of the middle
    assert view(away, carcass=(62, 21))["carcass"] == 0  # beside the spore, outside the view
    assert view(away, carcass=(14, 16))["carcass"] == 0  # too far
    assert view(away, carcass=(1, 16), eye=(0.0, 0.5, 0.0))["carcass"] == 0  # no eye
    assert view(away, carcass=(5, 16), wall=1)["carcass"] == 0 < view(away, carcass=(5, 16))["carcass"]


def test_an_eye_with_the_widest_and_longest_view_misses_no_carcass() -> None:
    for angle in np.linspace(-1.35, 1.35, 23):
        x, y = 62 + 9.5 * np.cos(angle), 16 + 9.5 * np.sin(angle)
        assert view((30.0, 16.0), eye=(0.0, 1.5, 10.0), carcass=(round(x) % 64, round(y) % 32))["carcass"] > 0, angle


def test_tables_say_what_each_part_of_the_body_is_and_feels() -> None:
    n = 40
    body = grow_bodies(random_recipes(jax.random.key(3), n, CONFIG))
    nose = body.nose.at[:, 0].set(0.0).at[:, 1].set(1.0)
    body = body._replace(nose=nose, nose_on=body.nose_on.at[:, 1].set(jnp.where(body.size[:, 0] > 0, 0, -1)), eye_range=body.eye_range.at[:, 0].set(0.0))
    none = jnp.zeros((n, N_NERVES))
    motion = Motion(jnp.full((n, 2), 16.0), jnp.zeros((n, 2)), jnp.linspace(0, 6, n), jnp.zeros(n), none + 0.7, none, jnp.zeros(n), jnp.zeros((n, N_PARTS)) + 0.3, jnp.zeros((n, N_PARTS)))
    felt = jnp.tile(jnp.arange(1.0, len(SENSES) + 1), (n, 1))
    pieces, eyes, noses, whole = tables(felt, body, motion, jnp.zeros((n, N_PARTS)), CONFIG)
    missing = np.asarray(body.size == 0)
    assert missing.any() and not missing.all()
    assert not np.asarray(pieces)[missing].any() and (np.asarray(pieces)[~missing][:, 0] == 1).all()
    assert not np.asarray(eyes)[:, 0].any() and not np.asarray(noses)[:, 0].any()
    assert float(jnp.abs(pieces[..., :19]).max()) <= 1.001
    np.testing.assert_allclose(np.asarray(pieces)[~missing][:, [9, 10, 11, 14, 16, 17]].sum(axis=1), 1.0, atol=1e-5)
    # the second nose sits on the tip of the first part, seen from the heading
    carries = ~missing[:, 0]
    np.testing.assert_allclose(np.asarray(noses)[carries, 1, 5:], np.asarray(pieces)[carries, 0, 1:3], atol=1e-5)
    tip = np.asarray(pose(body, motion, CONFIG).tip)[:, 0]
    np.testing.assert_allclose(np.asarray(pieces)[carries, 0, 1], (tip[:, 0] * np.cos(motion.heading) + tip[:, 1] * np.sin(motion.heading))[carries] / np.linalg.norm(tip, axis=1)[carries], atol=1e-4)
    # every sense lands in its own place
    name = lambda value: SENSES[int(value) - 1]  # noqa: E731
    assert [name(v) for v in noses[0, 1, :5]] == ["Pressure 2", "Food smell 2", "Dark food smell 2", "Carcass smell 2", "Scent 2"]
    seen = np.asarray(eyes)[np.asarray(body.eye_range[:, 1] > 0)]
    assert not len(seen) or [name(v) for v in seen[0, 1, : len(SEEN)]] == [f"Eye 2 {what}" for what in SEEN]
    assert [name(v) for v in np.asarray(pieces)[carries][0, 0, 19:]] == ["Water ahead 1", "Water left 1"]
    kept = [sense for sense in SENSES if not sense[-1].isdigit() and not sense.startswith("Eye")]
    assert [name(v) for v in whole[0]] == kept and noses.shape[1] == N_SENSORS
