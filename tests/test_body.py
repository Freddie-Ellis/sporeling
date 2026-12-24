"""Swimming comes out of the forces on the body."""

import jax
import jax.numpy as jnp
import numpy as np

from sporeling.body import MAX_DEPTH, MAX_REACH, N_NERVES, N_PARTS, Body, Load, Motion, Push, extent, grown, half_axes, joints, mass, pose, sharpness, solve, swim, to_nerves
from sporeling.config import WorldConfig
from sporeling.plan import N_LIMBS, grow_bodies, mutate_recipe, random_recipes

CONFIG = WorldConfig(regions_x=1, regions_y=1, nx=64, ny=64)
SHAPE = (CONFIG.ny, CONFIG.nx)
UNTOUCHED = Push(jnp.zeros((1, 2)), jnp.zeros(1))
UNLOADED = Load(jnp.zeros((1, 2 * N_PARTS, 2)), jnp.zeros((1, 2 * N_PARTS)), jnp.zeros((1, 2 * N_PARTS)))


def limbs(*genes: dict[str, float | tuple[float, ...]], radius: float = 1.0, length: float = 1.0, armour: float = 0.0) -> Body:
    """One body grown from these limb genes. Unless told otherwise each makes a mirrored pair of broad, soft, muscular blades that hold
    the water on the way to the tail."""
    recipe = random_recipes(jax.random.key(0), 1, CONFIG)
    usual = {
        "size": 0.0, "onto": -1, "place": np.pi / 2, "lean": 0.0, "repeat": 1.0, "chain": 0.0, "step": 0.0, "taper": 1.0, "mirror": 1.0,
        "at_end": 0.0, "width": 1.0, "tissue": (0.8, 0.0, 0.0, 0.0, 0.0, 0.0), "hinge": 1.0, "lag": 0.0, "steer": 0.0, "nerves": (0, 1),
    }  # fmt: skip
    rows = [usual | gene for gene in (*genes, *[{}] * (N_LIMBS - len(genes)))]
    grown_from = {name: jnp.array([[row[name] for row in rows]], old.dtype) for name, old in recipe.limbs._asdict().items()}
    recipe = recipe._replace(
        radius=jnp.array([radius]), length=jnp.array([length]), armour=jnp.array([armour]), limbs=recipe.limbs._replace(**grown_from)
    )
    return grow_bodies(recipe)


def at_rest() -> Motion:
    """Still, facing +x."""
    none = jnp.zeros((1, N_NERVES))
    return Motion(jnp.full((1, 2), 32.0), jnp.zeros((1, 2)), jnp.zeros(1), jnp.zeros(1), none, none, jnp.zeros(1), jnp.zeros((1, N_PARTS)), jnp.zeros((1, N_PARTS)))


def spore(fin: float = 1.0, radius: float = 1.0, hard: bool = False, length: float = 1.0, armour: float = 0.0, hinge: float = 1.0) -> tuple[Body, Motion]:
    """One spore facing +x with a limb at each side, on nerves 1 and 2."""
    made_of = {"width": 0.0, "tissue": (0.3, 0.7, 0.0, 0.0, 0.0, 0.0)} if hard else {}
    return limbs({"size": fin, "hinge": hinge, **made_of}, radius=radius, length=length, armour=armour), at_rest()


def travel(
    body: Body,
    motion: Motion,
    effort: tuple[float, float] = (0.0, 0.0),
    current: float = 0.0,
    n: int = 1000,
    strength: float = 1.0,
    steer: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Distance moved, angle turned and work done in water that moves uniformly and is not disturbed."""
    ux, still = jnp.full(SHAPE, current), jnp.zeros(SHAPE)
    efforts = jnp.zeros((1, N_NERVES)).at[0, :2].set(jnp.array(effort))
    alive = jnp.ones(1, dtype=bool)

    def one(motion: Motion, _: None) -> tuple[Motion, tuple[jax.Array, jax.Array, jax.Array]]:
        motion, _, work, _, _, _ = swim(
            body, alive, motion, pose(body, motion, CONFIG), efforts, jnp.array([steer]), ux, still, UNTOUCHED, UNLOADED, jnp.array([strength]), CONFIG
        )
        return motion, (motion.velocity[0], motion.spin[0], work[0])

    _, (velocity, spin, work) = jax.lax.scan(one, motion, None, length=n)
    return np.asarray(velocity.sum(axis=0)), float(spin.sum()), float(work.sum())


def test_even_strokes_swim_straight_and_uneven_ones_turn() -> None:
    forward, turned, work = travel(*spore(), (1.0, 1.0))
    assert forward[0] > 5 and abs(forward[1]) < 0.3 * forward[0] and abs(turned) < 0.6
    assert work > 0
    backward, _, _ = travel(*spore(hinge=-1.0), (1.0, 1.0))  # hairs that give the other way
    assert backward[0] < -5
    _, left_fin_only, _ = travel(*spore(), (1.0, 0.0))
    _, right_fin_only, _ = travel(*spore(), (0.0, 1.0))
    assert abs(left_fin_only) > 1
    np.testing.assert_allclose(left_fin_only, -right_fin_only, rtol=5e-2)


def test_limbs_and_muscle_decide_speed() -> None:
    normal = travel(*spore(), (1.0, 1.0))[0][0]
    assert travel(*spore(fin=2.0), (1.0, 1.0))[0][0] > 1.2 * normal
    assert travel(*spore(hard=True), (1.0, 1.0))[0][0] < 0.2 * normal  # what makes a good spike makes a poor paddle
    assert travel(*spore(fin=0.0), (1.0, 1.0))[0][0] == 0
    assert travel(*spore(), (1.0, 1.0), strength=0.5)[0][0] < 0.7 * normal


def test_the_joint_solver_solves() -> None:
    root = np.random.default_rng(0).normal(size=(5, N_PARTS, N_PARTS))
    matrix = root @ root.transpose(0, 2, 1) + 0.5 * np.eye(N_PARTS)
    wanted = np.random.default_rng(1).normal(size=(5, N_PARTS))
    np.testing.assert_allclose(solve(jnp.array(matrix), jnp.array(wanted)), np.linalg.solve(matrix, wanted[..., None])[..., 0], rtol=2e-2, atol=2e-3)


def swing(tissue: tuple[float, ...]) -> float:
    """How far a limb swings in all, at full effort."""
    body, motion, efforts, still = limbs({"mirror": 0.0, "size": 1.0, "tissue": tissue}), at_rest(), jnp.ones((1, N_NERVES)), jnp.zeros(SHAPE)

    def one(motion: Motion, _: None) -> tuple[Motion, jax.Array]:
        motion = swim(body, jnp.ones(1, bool), motion, pose(body, motion, CONFIG), efforts, jnp.zeros(1), still, still, UNTOUCHED, UNLOADED, jnp.ones(1), CONFIG)[0]
        return motion, motion.angle[0, 0]

    _, angles = jax.lax.scan(one, motion, None, length=300)
    return float(angles[100:].max() - angles[100:].min())


def test_a_weak_muscle_or_a_stiff_joint_swings_less() -> None:
    """Nothing sets the swing: it is what the muscle manages against the water and the spring of the joint."""
    usual = swing((0.8, 0.0, 0.2, 0.0, 0.0, 0.0))
    assert 0.5 < usual < 2 * (CONFIG.joint_range + 0.5)
    assert swing((0.05, 0.0, 0.95, 0.0, 0.0, 0.0)) < 0.6 * usual
    assert swing((0.3, 0.7, 0.0, 0.0, 0.0, 0.0)) < 0.5 * usual


def test_a_limb_without_muscle_trails_in_the_current() -> None:
    body, still = limbs({"mirror": 0.0, "size": 2.0, "tissue": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0), "hinge": 0.0}), jnp.zeros(SHAPE)
    motion, ux = at_rest(), jnp.full(SHAPE, 0.05)
    for _ in range(150):
        moved = swim(body, jnp.ones(1, bool), motion, pose(body, motion, CONFIG), jnp.zeros((1, N_NERVES)), jnp.zeros(1), ux, still, UNTOUCHED, UNLOADED, jnp.ones(1), CONFIG)[0]
        motion = motion._replace(angle=moved.angle, rate=moved.rate)  # the trunk is held still
    assert float(motion.angle[0, 0]) < -0.15  # it stands up on the left, so the current from the tail bends it towards the nose


def test_the_water_on_a_limb_pushes_the_way_it_flows_and_not_at_all_when_both_are_still() -> None:
    """What a limb feels is the force that moves the body: with the push on the trunk it adds up to all the water gets back."""
    body, motion, still = limbs({"size": 2.0, "hinge": 0.0}), at_rest(), jnp.zeros(SHAPE)

    def felt(ux: jax.Array) -> tuple[np.ndarray, np.ndarray]:
        moved, *_, push = swim(body, jnp.ones(1, bool), motion, pose(body, motion, CONFIG), jnp.zeros((1, N_NERVES)), jnp.zeros(1), ux, still, UNTOUCHED, UNLOADED, jnp.ones(1), CONFIG)
        return np.asarray(push[0]), np.asarray(mass(body)[0] * moved.velocity[0])

    pushes, gained = felt(jnp.full(SHAPE, 0.03))
    there = np.asarray(body.size[0] > 0)
    assert there.sum() == 2 and (pushes[there, 0] > 0).all() and not pushes[~there].any()
    assert pushes[:, 0].sum() < gained[0]  # the trunk gets the rest
    np.testing.assert_allclose(felt(jnp.full(SHAPE, -0.03))[0], -pushes, atol=1e-6)
    assert not felt(still)[0].any()


def test_armour_slows_swimming_and_turning() -> None:
    bare, plated = spore(), spore(armour=0.9)
    assert travel(*plated, (1.0, 1.0))[0][0] < 0.85 * travel(*bare, (1.0, 1.0))[0][0]
    assert abs(travel(*plated, (1.0, 0.0), n=300)[1]) < 0.95 * abs(travel(*bare, (1.0, 0.0), n=300)[1])


def glide(length: float, way: tuple[float, float], spin: float = 0.0) -> tuple[float, float]:
    """How far a push carries a finless body, and how far it turns."""
    body, motion = spore(fin=0.0, length=length)
    moved, turned, _ = travel(body, motion._replace(velocity=jnp.array([way]), spin=jnp.array([spin])), n=200)
    return float(np.hypot(*moved)), turned


def test_long_bodies_glide_forward_but_not_sideways_and_are_slow_to_turn() -> None:
    push = 0.08
    round_body, long_ahead, long_aside = (glide(k, v)[0] for k, v in ((1, (push, 0)), (2.5, (push, 0)), (2.5, (0, push))))
    assert long_ahead > 1.15 * round_body > 1.15 * long_aside
    np.testing.assert_allclose(glide(1, (push, 0))[0], glide(1, (0, push))[0], rtol=1e-3)

    def turning(length: float) -> float:
        body, motion = spore(length=length)
        return abs(travel(body, motion, (1.0, 0.0), n=300)[1])

    assert turning(2.5) < 0.95 * turning(1.0)


def test_shape_and_growth_keep_their_meaning() -> None:
    body, _ = spore(length=2.0, radius=1.2)
    long, wide = half_axes(body)
    np.testing.assert_allclose([long[0] / wide[0], np.pi * long[0] * wide[0]], [2.0, mass(body)[0]], rtol=1e-5)
    np.testing.assert_allclose(extent(body, jnp.array([[0.0, jnp.pi / 2]]))[0], [long[0], wide[0]], rtol=1e-5)
    np.testing.assert_allclose(mass(grown(body, jnp.array([0.25]))), 0.25 * mass(body), rtol=1e-5)


def test_a_still_spore_is_carried_at_the_speed_of_the_water() -> None:
    body, motion = spore()
    late = travel(body, motion, current=0.05, n=2000)[0] - travel(body, motion, current=0.05)[0]
    np.testing.assert_allclose(late, [50.0, 0.0], atol=0.5)


def test_one_gene_grows_rows_chains_pairs_and_branches() -> None:
    pair = limbs({"size": 1.0})
    assert int((pair.size > 0).sum()) == 2 and pair.place[0, 0] == -pair.place[0, 1]
    row = limbs({"size": 1.0, "repeat": 3.0, "step": 0.5, "mirror": 0.0, "place": 1.0})
    np.testing.assert_allclose(row.place[0, :3], [1.0, 1.5, 2.0], rtol=1e-6)
    tail = limbs({"size": 1.0, "repeat": 3.0, "chain": 1.0, "mirror": 0.0, "place": np.pi})
    np.testing.assert_array_equal(tail.parent[0, :3], [-1, 0, 1])
    tips = pose(tail, at_rest(), CONFIG).tip[0, :3, 0]
    np.testing.assert_allclose(tips, [-2.0, -3.0, -4.0], atol=1e-5)  # in a line behind a trunk of radius 1
    claw = limbs({"size": 1.0, "repeat": 2.0, "chain": 1.0, "mirror": 0.0}, {"size": 0.5, "onto": 0, "lean": 0.5, "at_end": 1.0})
    assert int((claw.size > 0).sum()) == 4  # a forearm, and a fork at the end of it
    np.testing.assert_array_equal(claw.parent[0, :4], [-1, 0, 1, 1])
    assert int((limbs({"size": 1.0, "onto": 3}).size > 0).sum()) == 0  # it grows on a limb that is not there


def test_mutation_finds_many_plans_within_the_limits() -> None:
    recipes = first = random_recipes(jax.random.key(0), 200, CONFIG)
    change = jax.jit(jax.vmap(lambda key, recipe: mutate_recipe(key, recipe, CONFIG)))
    for number in range(80):
        recipes = change(jax.random.split(jax.random.key(number), 200), recipes)
    before, after = grow_bodies(first), grow_bodies(recipes)
    assert joints(after).max() == MAX_DEPTH and joints(before).max() < MAX_DEPTH
    assert len(np.unique((after.size > 0).sum(axis=1))) > 6
    parts = np.asarray(after.size > 0)
    assert (np.asarray(after.parent) < np.arange(N_PARTS)).all()  # nothing grows on something that comes later
    np.testing.assert_allclose(np.asarray(after.muscle + after.hard + after.fat + after.soak + after.glue + after.jet)[parts], 1.0, rtol=1e-5)
    assert np.asarray(after.jet)[parts].max() == 0  # hollow pieces are switched off
    many = Motion(*(jnp.zeros((200, *leaf.shape[1:])) for leaf in at_rest()))
    assert float(jnp.linalg.norm(pose(after, many, CONFIG).tip, axis=-1).max()) <= MAX_REACH + 1e-4
    assert np.isfinite(np.concatenate([np.asarray(leaf, float).ravel() for leaf in jax.tree.leaves(after)])).all()


def test_tissue_and_width_decide_what_a_piece_can_do() -> None:
    needle, blade, soft = (limbs({"size": 1.0, "width": w, "tissue": t}) for w, t in ((0.0, (0, 1, 0, 0, 0, 0)), (1.0, (0, 1, 0, 0, 0, 0)), (0.0, (1, 0, 0, 0, 0, 0))))
    assert float(sharpness(needle)[0, 0]) > 0.95 and float(sharpness(blade)[0, 0]) == 0 and float(sharpness(soft)[0, 0]) < 0.05
    rowing = {"size": 1.0, "nerves": (0, 0)}
    soft_oar, hard_oar = (travel(limbs(rowing | {"tissue": t}), at_rest(), (1.0, 1.0))[0][0] for t in ((0.8, 0.0, 0.0, 0.0, 0.0, 0.0), (0.7, 0.7, 0.0, 0.0, 0.0, 0.0)))
    assert soft_oar > 2 * hard_oar > 0  # a stiff blade swings less and has fewer hairs, so it rows itself back again


def test_a_rippling_tail_swims_and_steers() -> None:
    tail = limbs({"size": 1.0, "repeat": 3.0, "chain": 1.0, "mirror": 0.0, "place": np.pi, "lag": -1.0, "steer": 1.0, "hinge": 0.0}, length=1.8)
    moved, turned, _ = travel(tail, at_rest(), (1.0, 1.0))
    assert moved[0] > 5 and abs(turned) < 1.5
    one_way, other_way = (travel(tail, at_rest(), (1.0, 1.0), steer=way, n=300)[1] for way in (1.0, -1.0))
    assert one_way * other_way < 0 and min(abs(one_way), abs(other_way)) > 0.5


def test_a_jet_kicks_once_and_must_refill() -> None:
    config = CONFIG.model_copy(update={"jets": True})
    body = limbs({"size": 2.0, "mirror": 0.0, "place": np.pi, "tissue": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)})
    motion, still = at_rest()._replace(tank=jnp.ones((1, N_NERVES))), jnp.zeros(SHAPE)
    full = jnp.ones((1, N_NERVES))
    speed, tank = [], []
    for _ in range(80):
        motion, _, _, _, _, _ = swim(body, jnp.ones(1, bool), motion, pose(body, motion, config), full, jnp.zeros(1), still, still, UNTOUCHED, UNLOADED, jnp.ones(1), config)
        speed.append(float(motion.velocity[0, 0]))
        tank.append(float(motion.tank[0, 0]))
    assert max(speed) > 0.05 and tank[40] == 0 and speed[-1] < 0.5 * max(speed)


def test_a_light_body_with_many_limbs_is_never_thrown_about() -> None:
    """Its limbs grip far more water than it weighs, which once made each step overshoot the last until the water blew up."""
    rows = {"size": 2.5, "repeat": 4.0, "step": 0.4, "place": 0.8, "tissue": (0.2, 0.0, 0.8, 0.0, 0.0, 0.0)}
    body, still = limbs(rows, {"size": 2.0, "onto": 0}, radius=0.3), jnp.zeros(SHAPE)
    for speed, effort, most in ((0.0, 1.0, 0.2), (0.3, 0.0, 0.31)):
        motion, efforts = at_rest()._replace(velocity=jnp.array([[speed, 0.0]])), jnp.full((1, N_NERVES), effort)
        for _ in range(100):
            motion, _, _, _, _, _ = swim(body, jnp.ones(1, bool), motion, pose(body, motion, CONFIG), efforts, jnp.ones(1), still, still, UNTOUCHED, UNLOADED, jnp.ones(1), CONFIG)
            assert float(jnp.linalg.norm(motion.velocity)) < most


def test_a_nerve_follows_the_average_of_its_parts() -> None:
    body = limbs({"size": 1.5, "nerves": (0, 0)})
    wanted = jnp.zeros((1, N_PARTS)).at[0, :2].set(jnp.array([1.0, 0.5])).at[0, 5].set(-1.0)  # there is no sixth part
    effort = to_nerves(wanted, body)
    assert float(effort[0, body.nerve[0, 0]]) == 0.75 and float(jnp.abs(effort).sum()) == 0.75
