"""Birth and death.

The world has room for a fixed number of spores (`n_spores`). A place is empty until a child is born into it, and empty
again when that spore dies.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sporeling.body import MAX_DEPTH, N_EYES, N_NERVES, N_PARTS, Body, Motion, direction, grown, larder, mass, sinew
from sporeling.brain import Mind, newborn
from sporeling.config import WorldConfig
from sporeling.contact import Touch
from sporeling.genes import Genes, mix, mutate, random_genes
from sporeling.plan import grow_bodies
from sporeling.senses import SEEN

GOLDEN: float = 0.61803399
HALL: int = 32  # longest-lived spores remembered in each region
HALL_ENTRIES: int = 4  # most spores that can enter the hall of one region in one decision
BIRTHS: int = 8  # most children born in the whole world in one decision; other parents wait for the next one


class Spores(NamedTuple):
    """One entry per place in the world."""

    genes: Genes
    body: Body  # what its genes grow into, full-grown; see `present_body`
    motion: Motion
    touch: Touch
    squirting: jax.Array  # (n, N_PARTS) jets at work in the last decision
    look: jax.Array  # (n, 2) chosen colour shift and pattern, see `display`
    sights: jax.Array  # (n, N_EYES, len(SEEN)) what its eyes last saw
    water_push: jax.Array  # (n, N_PARTS, 2) average force of the water on each part over the last decision, towards the nose and to the left
    wound: jax.Array  # energy it will take to heal; too deep a one kills, see `reserve`
    muscle: jax.Array  # 0 to 1, grows with use
    tired: jax.Array  # share of its stamina that is spent, 0 to 1; see `stamina_room`
    tip_on: jax.Array  # (n, N_PARTS) what the tip of each part touches, see `contact.against`
    whole: jax.Array  # (n, N_PARTS) how much of each part is there, 0 to 1: a lost one grows back
    limb_wound: jax.Array  # (n, N_PARTS) energy it will take to heal each part; too deep a one severs it
    mind: Mind
    alive: jax.Array
    awake: jax.Array  # only ever true if alive
    energy: jax.Array  # at most its `reserve`
    age: jax.Array  # solver steps
    born_at_age: jax.Array  # 0, except that founders start at a spread of ages
    killed: jax.Array  # by others; stays true in an empty place, until a new spore is born there
    resting: jax.Array  # solver steps since it last had energy
    eaten: jax.Array  # plant food taken in its life
    scavenged: jax.Array  # carcass eaten in the last decision
    flesh: jax.Array  # matter in its body, which becomes a carcass when it dies
    reward: jax.Array  # energy gained less energy spent over the last decision, scaled
    id: jax.Array  # never reused
    parent: jax.Array  # id, or -1 for a spore that drifted in
    family: jax.Array  # number of its line of descent, by its dividing parents: it carries on from world to world, see `Founders`
    generation: jax.Array
    children: jax.Array


class Hall(NamedTuple):
    """Genes of the longest-lived spores of each region so far, to found the same region of another world with."""

    score: jax.Array  # (regions, HALL) see `longevity`; negative where nothing has entered yet
    genes: Genes
    family: jax.Array  # (regions, HALL) see `Spores.family`


class Founders(NamedTuple):
    """Spores to start a world with."""

    genes: Genes
    home: jax.Array  # region each comes from, and is returned to
    family: jax.Array  # line of descent each belongs to, which its descendants carry on; unrelated spores each begin a new one


class Tally(NamedTuple):
    """Counts since the world began."""

    next_id: jax.Array
    next_family: jax.Array  # number for the next line of descent to begin
    births: jax.Array
    arrivals: jax.Array  # unrelated spores that drifted in because few were left
    killed: jax.Array  # by deep wounds, or bitten to death while resting
    starved: jax.Array
    aged: jax.Array
    traded: jax.Array  # (6,) light food eaten, carcass eaten, wounds bitten, dark food eaten, wounds given by spikes, and energy the dead had left that was eaten


def settle(key: jax.Array, genes: Genes, position: jax.Array, energy: jax.Array, first_id: jax.Array, body: Body | None = None) -> Spores:
    """New spores at rest, with nothing learnt yet and consecutive ids."""
    n = position.shape[0]
    keys = jax.random.split(key, 2)
    zeros, whole = jnp.zeros(n), jnp.zeros(n, dtype=jnp.int32)
    return Spores(
        genes=genes,
        body=grow_bodies(genes.body) if body is None else body,
        motion=Motion(
            position=position,
            velocity=jnp.zeros((n, 2)),
            heading=jax.random.uniform(keys[0], (n,), maxval=2 * jnp.pi),
            spin=zeros,
            beat=jax.random.uniform(keys[1], (n, N_NERVES), maxval=2 * jnp.pi),
            tank=jnp.zeros((n, N_NERVES)),
            bend=zeros,
            angle=jnp.zeros((n, N_PARTS)),
            rate=jnp.zeros((n, N_PARTS)),
        ),
        touch=Touch(jnp.zeros((n, 2)), zeros, zeros, whole, zeros, zeros, zeros, zeros, jnp.zeros(n, dtype=bool), zeros, zeros),
        squirting=jnp.zeros((n, N_PARTS), dtype=bool),
        look=jnp.zeros((n, 2)),
        sights=jnp.zeros((n, N_EYES, len(SEEN))),
        water_push=jnp.zeros((n, N_PARTS, 2)),
        wound=zeros,
        muscle=zeros,
        tired=zeros,
        tip_on=jnp.full((n, N_PARTS), -1, dtype=jnp.int32),
        whole=jnp.ones((n, N_PARTS)),
        limb_wound=jnp.zeros((n, N_PARTS)),
        mind=jax.vmap(newborn)(genes.weights),
        alive=jnp.ones(n, dtype=bool),
        awake=jnp.ones(n, dtype=bool),
        energy=energy,
        age=whole,
        born_at_age=whole,
        killed=jnp.zeros(n, dtype=bool),
        resting=whole,
        eaten=zeros,
        scavenged=zeros,
        flesh=zeros,
        reward=zeros,
        id=first_id + jnp.arange(n, dtype=jnp.int32),
        parent=whole - 1,
        family=first_id + jnp.arange(n, dtype=jnp.int32),
        generation=whole,
        children=whole,
    )


def region_of(position: jax.Array, config: WorldConfig) -> jax.Array:
    """Number of the region at each position, row by row."""
    column = (position[..., 0] * config.regions_x / config.nx).astype(jnp.int32) % config.regions_x
    row = (position[..., 1] * config.regions_y / config.ny).astype(jnp.int32) % config.regions_y
    return row * config.regions_x + column


def allotted(spores: Spores, config: WorldConfig) -> jax.Array:
    """The age at which each spore dies of old age."""
    luck = (spores.id * GOLDEN) % 1.0  # spread evenly over 0 to 1, so that spores born together do not die together
    return config.lifespan * (0.7 + 0.6 * luck)


def longevity(spores: Spores, config: WorldConfig) -> jax.Array:
    """Share of its own allotted time a spore has lived in this world; children decide between those that lived all of it.

    One that began the world at some age gets no credit for the time before.
    """
    lived = (spores.age - spores.born_at_age) / allotted(spores, config)
    return jnp.clip(lived, 0, 1) + 1e-3 * jnp.minimum(spores.children, 900)


def remember(hall: Hall, spores: Spores, who: jax.Array, config: WorldConfig, entries: int = HALL_ENTRIES) -> Hall:
    """Let the longest-lived of `who` into the hall of the region they are in, if they beat those in it."""
    here, lived = region_of(spores.motion.position, config), longevity(spores, config)

    def one(region: jax.Array, old: Hall) -> Hall:
        score, places = jax.lax.top_k(jnp.where(who & (here == region), lived, -1.0), min(entries, who.shape[0]))
        genes = jax.tree.map(lambda kept, new: jnp.concatenate([kept, new[places]]), old.genes, spores.genes)
        best, order = jax.lax.top_k(jnp.concatenate([old.score, score]), HALL)
        return Hall(best, jax.tree.map(lambda gene: gene[order], genes), jnp.concatenate([old.family, spores.family[places]])[order])

    return jax.vmap(one)(jnp.arange(hall.score.shape[0]), hall)


def full_grown(spores: Spores, config: WorldConfig) -> jax.Array:
    """Matter in the body of each spore once it has finished growing."""
    body = spores.body
    trunk = config.body_matter * (mass(body) * (1 + 0.5 * body.armour) + 0.3 * body.jaw)
    return trunk + limb_matter(body, config).sum(axis=1)


def limb_matter(body: Body, config: WorldConfig) -> jax.Array:
    """Matter in each part, (n, N_PARTS)."""
    return 0.3 * config.body_matter * body.size * (0.4 + 0.6 * body.width) * (1 + body.hard + body.fat)


def growth(spores: Spores, config: WorldConfig) -> jax.Array:
    """Share of its full body each spore has built, 0 to 1."""
    return jnp.clip(spores.flesh / jnp.maximum(full_grown(spores, config), 1e-9), 0, 1)


def present_body(spores: Spores, config: WorldConfig) -> Body:
    """The body each spore has now: what its genes describe, as far as it has grown and without the limbs it lost."""
    body = grown(spores.body, growth(spores, config))
    return body._replace(size=body.size * spores.whole)


def reserve(body: Body, config: WorldConfig) -> jax.Array:
    """Most energy each spore can store in the body it has now, see `present_body`."""
    return toughness(body, config) + config.store_room * larder(body).sum(axis=1)


def toughness(body: Body, config: WorldConfig) -> jax.Array:
    """What a trunk alone can store, which wounds are measured against: fat holds energy but does not make a spore harder to kill."""
    return config.reserve * body.radius**2


def stamina_room(body: Body, config: WorldConfig) -> jax.Array:
    """Most energy the fast store of each spore holds. Limbs with more muscle hold more, as limbs with more fat add to `reserve`."""
    return config.stamina * body.radius**2 + config.muscle_stamina * sinew(body).sum(axis=1)


def stamina_left(spores: Spores, config: WorldConfig) -> jax.Array:
    """Energy in the fast store of each spore."""
    return (1 - spores.tired) * stamina_room(present_body(spores, config), config)


def spent_share(store: jax.Array, body: Body, config: WorldConfig) -> jax.Array:
    """How tired a spore with this much in its fast store is."""
    return jnp.clip(1 - store / stamina_room(body, config), 0, 1)


def lose_limbs(spores: Spores, torn: jax.Array, config: WorldConfig) -> tuple[Spores, jax.Array]:
    """Add new wounds to limbs, (n, N_PARTS), and take off each part that is wounded too deeply, with everything beyond it.

    What is lost grows back slowly, never ahead of the part it grows on. Its matter is gone from the body, so it has to be eaten
    again. Also returns that matter.
    """
    body, steps = spores.body, config.steps_per_decision
    now = body.size * spores.whole
    wound = spores.limb_wound * (1 - config.healing) ** steps + torn
    off = (now > 0) & (wound > config.sever * now * (1 + body.hard))
    parent = jnp.maximum(body.parent, 0)
    inner = lambda values, first: jnp.where(body.parent < 0, first, jnp.take_along_axis(values, parent, axis=1))  # noqa: E731
    for _ in range(MAX_DEPTH - 1):
        off |= inner(off, False)
    whole = jnp.where(off, 0.0, jnp.minimum(spores.whole + config.regrow * steps * spores.awake[:, None], 1.0))
    for _ in range(MAX_DEPTH - 1):
        whole = jnp.minimum(whole, inner(whole, 1.0))
    left = spores.flesh * (limb_matter(body, config) * spores.whole * off).sum(axis=1) / jnp.maximum(full_grown(spores, config), 1e-9)
    left = jnp.where(off.any(axis=1), left, 0.0)
    return spores._replace(whole=whole, limb_wound=jnp.where(off, 0.0, wound), flesh=spores.flesh - left), left


def die(spores: Spores, tally: Tally, hall: Hall, config: WorldConfig) -> tuple[Spores, Tally, Hall, jax.Array, jax.Array]:
    """Remove spores with a wound too deep to live with, that rested too long without food, or that reached the end of their lifespan.

    Also returns the matter and the energy each dead spore leaves behind.
    """
    mortal = spores.wound > config.lethal_wound * toughness(present_body(spores, config), config)
    worn_out = spores.resting > config.rest_limit
    killed = spores.alive & (mortal | worn_out & (spores.touch.mauled > 0))
    starved = spores.alive & worn_out & ~killed
    aged = spores.alive & ~starved & ~killed & (spores.age > allotted(spores, config))
    hall = remember(hall, spores, starved | aged | killed, config)
    alive = spores.alive & ~starved & ~aged & ~killed
    motion = spores.motion._replace(velocity=spores.motion.velocity * alive[:, None], spin=spores.motion.spin * alive)
    tally = tally._replace(killed=tally.killed + killed.sum(), starved=tally.starved + starved.sum(), aged=tally.aged + aged.sum())
    left, fat = spores.flesh * ~alive, config.fat_kept * (spores.energy + stamina_left(spores, config)) * spores.alive * ~alive
    spores = spores._replace(
        alive=alive, awake=spores.awake & alive, energy=spores.energy * alive, flesh=spores.flesh * alive, motion=motion,
        killed=jnp.where(spores.alive, killed, spores.killed),
    )
    return spores, tally, hall, left, fat


def reproduce(
    key: jax.Array, spores: Spores, tally: Tally, wish: jax.Array, partner: jax.Array, config: WorldConfig
) -> tuple[Spores, Tally]:
    """Spores that wish to and can afford it split in two: a share of the energy and body goes to a child with mutated
    genes, a bigger one the stronger the wish. Some of its genes come from `partner`, the place of a spore stuck to its
    parent, or the parent's own.

    If fewer than `min_spores` are left, one unrelated spore also drifts in at each decision.
    """
    n = config.n_spores
    keys = jax.random.split(key, 5)
    enough = spores.energy >= config.birth_energy * reserve(present_body(spores, config), config)
    able = spores.awake & (wish > 0) & enough & (growth(spores, config) >= config.birth_growth)
    # parents take turns in random order, or the same places would always go first when there is a queue
    parents = jnp.argsort(jnp.where(able, jax.random.uniform(keys[0], (n,)), 2.0))[:BIRTHS]
    places = jnp.argsort(spores.alive, stable=True)[: BIRTHS + 1]  # empty ones first
    empty = n - spores.alive.sum()
    born = jnp.arange(BIRTHS) < jnp.minimum(able.sum(), empty)
    arrives = (spores.alive.sum() < config.min_spores) & (born.sum() < empty)

    # ---- children ----
    of_parents = jax.tree.map(lambda gene: gene[parents], spores.genes)
    passed_on = jax.tree.map(
        lambda born, now: born + config.inherit_learnt * (now[parents] - born), of_parents.weights, spores.mind.weights
    )
    other = jax.tree.map(lambda gene: gene[partner[parents]], spores.genes)
    mixed = jax.vmap(mix, in_axes=(0, 0, 0, None))(jax.random.split(jax.random.fold_in(keys[1], 1), BIRTHS), of_parents._replace(weights=passed_on), other, config)
    genes = jax.vmap(mutate, in_axes=(0, 0, None))(
        jax.random.split(keys[1], BIRTHS), mixed, config
    )
    part = config.child_least + (config.child_most - config.child_least) * jnp.clip(wish, 0, 1)
    share = (spores.energy * part)[parents]
    stamina = stamina_left(spores, config)  # that is split too, or a birth would fill it for nothing
    behind = spores.motion.position[parents] - config.birth_gap * direction(spores.motion.heading[parents])

    # ---- one that drifts in ----
    box = jnp.array([config.nx, config.ny], jnp.float32)
    stranger = random_genes(keys[2], 1, config)
    somewhere = jax.random.uniform(keys[3], (1, 2)) * box

    everyone = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), genes, stranger)
    # most decisions see no birth, and growing a body takes longer than anything else here
    nobody = lambda recipe: jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), jax.eval_shape(grow_bodies, recipe))  # noqa: E731
    new = settle(
        keys[4],
        everyone,
        jnp.concatenate([behind % box, somewhere]),
        jnp.append(share * config.birth_kept, 0.0),
        tally.next_id,
        jax.lax.cond(born.any() | arrives, grow_bodies, nobody, everyone.body),
    )
    new = new._replace(
        parent=jnp.append(spores.id[parents], -1),
        generation=jnp.append(spores.generation[parents] + 1, 0),
        look=jnp.concatenate([spores.look[parents], jnp.zeros((1, 2))]),
        flesh=jnp.append((spores.flesh * part)[parents], 0.0),
        # a child moves with its parent at first, or a birth would destroy momentum
        motion=new.motion._replace(velocity=jnp.concatenate([spores.motion.velocity[parents], jnp.zeros((1, 2))])),
    )
    new = new._replace(energy=new.energy.at[-1].set(config.start_energy * reserve(present_body(new, config), config)[-1]))
    new = new._replace(tired=spent_share(jnp.append((stamina * part)[parents], jnp.inf), present_body(new, config), config))
    real = jnp.append(born, arrives)
    ids = tally.next_id + jnp.cumsum(real) - 1
    new = new._replace(id=ids, family=jnp.append(spores.family[parents], tally.next_family))
    # the one that drifts in takes the place after the last child
    slots = jnp.append(places[:BIRTHS], places[jnp.minimum(born.sum(), BIRTHS)])
    slots = jnp.where(real, slots, n)

    pay = jnp.where(born, parents, n)
    spores = spores._replace(
        energy=spores.energy.at[pay].add(-share, mode="drop"),
        flesh=spores.flesh.at[pay].multiply(1 - part[parents], mode="drop"),
        children=spores.children.at[pay].add(1, mode="drop"),
    )
    spores = spores._replace(tired=spores.tired.at[pay].set(spent_share(stamina * (1 - part), present_body(spores, config), config)[parents], mode="drop"))
    spores = jax.tree.map(lambda old, fresh: old.at[slots].set(fresh, mode="drop"), spores, new)
    tally = tally._replace(
        next_id=tally.next_id + real.sum(),
        next_family=tally.next_family + arrives,
        births=tally.births + born.sum(),
        arrivals=tally.arrivals + arrives,
    )
    return spores, tally
