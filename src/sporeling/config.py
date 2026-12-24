"""Every tunable number in the world. `docs/laws.md` explains the laws they belong to.

Units: lengths in cells, times in solver steps, food as a fraction of the most one cell can hold. Energy is in units of its
own; `reserve` says how much of it a body can store, and settings that call themselves a share are shares of that. The defaults were chosen by trial, not measured from nature.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorldConfig(BaseModel):
    """Settings of one world. Change any of them with `WorldConfig(name=value)`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # ---- size ----
    nx: int = Field(default=256, ge=32)  # smaller boxes would meet the same neighbour twice
    ny: int = Field(default=160, ge=32)
    n_spores: int = Field(default=120, ge=16)  # most the world has room for; sets the cost of a step
    start_spores: int = Field(default=60, ge=1)  # shared evenly between the regions
    steps_per_decision: int = Field(default=8, ge=2, multiple_of=2)  # solver steps between a spore's decisions

    # ---- regions ----
    regions_x: int = Field(default=1, ge=1)  # regions side by side, with a wall of rock between; 1 for no walls across
    regions_y: int = Field(default=1, ge=1)
    wall: float = Field(default=9.0, gt=0)  # typical thickness of the walls
    gap: float = Field(default=12.0, ge=0)  # width of the one opening between two regions, per shared side; 0 seals them

    # ---- habitats: deep and shallow, calm and fast water, in shapes that blend into each other ----
    habitat_size: float = Field(default=30.0, gt=0)  # typical width of one stretch of habitat, cells
    calm: float = Field(default=0.3, ge=0)  # stirring in the calmest water, times `current`
    fast: float = Field(default=2.5, ge=0)  # and in the fastest
    deep_spot: float = Field(default=0.4, gt=0)  # size of a sunlit spot in the deepest water, times `sun_size`: a small rich vent
    shallow_spot: float = Field(default=1.6, gt=0)  # and in the shallowest: a broad bright bed

    # ---- water ----
    viscosity: float = Field(default=0.01, ge=0.005, le=0.5)  # below 0.005 the solver is unreliable
    current: float = Field(default=0.01, ge=0, le=0.08)  # typical speed of the stirred water, cells per step
    start_flow: float = Field(default=0.2, ge=0, le=1)  # speed of the water in a new world, compared with the full stirring pattern; settled water is about this slow
    current_change: float = Field(default=2e-4, ge=0)  # how fast the stirring pattern shifts, radians per step

    # ---- rocks ----
    rocks: int = Field(default=7, ge=0)  # in each region
    rock_size: float = Field(default=8.0, gt=0)  # typical radius

    # ---- swimming ----
    beat_rate: float = Field(default=0.14, ge=0, le=0.2)  # rhythm of a nerve at full effort, radians of phase per step
    muscle_strength: float = Field(default=0.12, ge=0)  # turning force of a joint whose piece is all muscle, 1 cell long and as wide as can be
    muscle_speed: float = Field(default=0.12, gt=0)  # radians per step at which a joint turns too fast for its muscle to pull
    hold_cost: float = Field(default=0.002, ge=0)  # work counted per step for each unit of pull, moving or not
    joint_spring: float = Field(default=0.04, ge=0)  # force per radian that brings such a joint back to rest; a soft one has 0.3 of it and a hard one 2.3
    joint_range: float = Field(default=1.0, ge=0, le=1.5)  # radians each way a joint turns freely
    joint_stop: float = Field(default=0.5, ge=0)  # force per radian beyond that
    joint_speed: float = Field(default=0.3, gt=0)  # most a joint can turn in a step; only a safeguard
    fin_drag: float = Field(default=4.0, ge=0, le=10)  # drag coefficient of an open fin
    folded: float = Field(default=0.05, ge=0, le=1)  # drag of a soft blade whose hairs lie flat, compared with open
    flap_speed: float = Field(default=0.01, gt=0)  # speed of the water that opens or folds them
    fin_inertia: float = Field(default=1.0, ge=0)  # water that turns with each fin, per unit of fin length
    bulk_drag: float = Field(default=0.15, ge=0)  # drag of a broad part that is all fat, compared with an open paddle
    steer_rate: float = Field(default=0.04, ge=0, le=1)  # share of the way to where it wants to steer a limb bends per step
    softness: int = Field(default=2, ge=0, le=8)  # how many times pushes on the water are averaged with the cells around them
    trunk_drag: float = Field(default=0.8, ge=0, le=10)  # drag on the width a trunk turns to the water, with speed squared
    armour_drag: float = Field(default=1.5, ge=0)  # extra drag of a trunk covered in armour, compared with a bare one

    # ---- jets ----
    jets: bool = False  # whether hollow, squirting pieces can evolve
    squirt_at: float = Field(default=0.5, ge=0, lt=1)  # effort above which a jet squirts
    jet_room: float = Field(default=0.32, ge=0)  # water a jet of length 1 holds, cells^2; grows with the square of its length
    jet_speed: float = Field(default=1.5, ge=0)  # speed at which it leaves at full effort, cells per step
    jet_limit: float = Field(default=0.25, gt=0, le=0.4)  # water already rushing this fast cannot be pushed on
    jet_empty: float = Field(default=32.0, ge=1)  # steps a full jet lasts at full effort
    jet_refill: float = Field(default=400.0, ge=1)  # steps to fill an empty one

    # ---- pace ----
    slowest: float = Field(default=0.15, gt=0, le=1)  # pace of a spore that slows down as far as it can, or rests: of its upkeep, strokes, bites, healing, refill and eating

    # ---- strength and stamina: a fast store that strokes use first, filled from the slow one, energy ----
    muscle_gain: float = Field(default=0.5, ge=0, le=1)  # how much faster fully trained fins beat
    muscle_train: float = Field(default=1.2e-4, ge=0)  # how fast muscle grows towards the effort a spore makes, per step
    muscle_fade: float = Field(default=6e-5, ge=0)  # how fast unused muscle is lost, per step
    muscle_upkeep: float = Field(default=6e-5, ge=0)  # per step, for full muscle on a trunk of radius 1
    stamina: float = Field(default=0.06, gt=0)  # energy the fast store of a trunk of radius 1 holds; grows with its area
    muscle_stamina: float = Field(default=0.02, ge=0)  # the same on top, per unit of limb length, for one that is all muscle and as wide as can be
    refill: float = Field(default=7e-4, ge=0, le=0.1)  # share of the fast store refilled from energy per step, whatever the spore is doing; trained muscle speeds it up as it does the beat
    tired_loss: float = Field(default=0.7, ge=0, le=1)  # share of its beat a spore with no stamina loses; it loses little until the store runs low
    armour_tiring: float = Field(default=2.0, ge=0)  # how much armour slows the refill: 2 is a third of the rate at a cover of 1

    # ---- sensing ----
    sense_reach: float = Field(default=0.6, ge=0)  # sensors sit this far outside the trunk
    pressure_sense_scale: float = Field(default=2e-3, gt=0)  # pressure difference that nearly saturates a sensor
    push_sense_scale: float = Field(default=1e-3, gt=0)  # force of the water on a piece of a limb that it feels as three quarters of the most it can
    carcass_seen: float = Field(default=0.02, ge=0)  # least carcass in a cell that eyes can see; a fresh one of a trunk of radius 1 has about 0.1 in each of four cells

    # ---- looks ----
    look_change: float = Field(default=0.02, ge=0, le=1)  # share of the way to its chosen look a spore gets per decision
    look_firmness: float = Field(default=0.4, ge=0)  # how much its brain must insist before the look changes at all
    look_cost: float = Field(default=0.03, ge=0)  # energy for half a turn of the colour circle, or two patterns

    # ---- food and scent ----
    matter: float = Field(default=0.18, gt=0, le=1)  # in foods, nutrients, waste, spores, built matter and carcasses, average per cell; never changes
    suns: int = Field(default=20, ge=1)  # sunlit spots in each region, which they never leave; food grows best there
    sun_light: float = Field(default=0.5, ge=0, le=1)  # brightness of the middle of a spot in midsummer
    daylight: float = Field(default=0.1, ge=0, le=1)  # light outside the spots in the shallowest water; it falls evenly to none in the deepest
    sun_size: float = Field(default=6.0, gt=0)  # cells from the middle of a spot to where light is 60% as strong
    sun_speed: float = Field(default=1e-3, ge=0, le=0.05)  # cells per step that a spot wanders
    sun_turn: float = Field(default=0.02, ge=0)  # how sharply it changes direction, radians per decision
    spot_stay: float = Field(default=1500.0, gt=0)  # decisions a spot stays, on average, before it starts to hand over to a new one
    spot_fade: int = Field(default=10_000, ge=1)  # steps it takes to fade while the new one brightens
    spot_hop: float = Field(default=2.0, ge=0)  # how far ahead the new one is, times the size of the old one, so their edges overlap
    # TODO: how long, how near and how often are guesses; watch in a long run whether spores follow, and whether it is too easy
    food_growth: float = Field(default=3e-3, ge=0, le=0.1)  # share of the nutrients turned to food per step in full light
    food_decay: float = Field(default=2e-4, ge=0, le=0.1)  # share of uneaten food that dissolves into nutrients per step
    food_drift_decay: float = Field(default=1e-3, ge=0, le=0.1)  # the same on top for food in the dark, so what drifts away from the light does not last
    food_spread: float = Field(default=0.005, ge=0, le=0.08)  # diffusion, cells^2 per step
    nutrient_spread: float = Field(default=0.05, ge=0, le=0.08)
    smell_spread: float = Field(default=0.08, ge=0, le=0.08)  # with smell_fade, food is smelt about 10 cells away
    smell_fade: float = Field(default=1e-3, gt=0, le=1)
    scent_spread: float = Field(default=0.02, ge=0, le=0.08)
    scent_fade: float = Field(default=1e-3, ge=0, le=1)  # fraction lost per step
    scent_release: float = Field(default=0.02, ge=0)  # at full release, per step

    fake_smell: float = Field(default=0.005, ge=0)  # the same for each of the smells of food and flesh that a spore can give off itself
    harm: float = Field(default=1.5e-3, ge=0)  # wound per step, in energy to heal, per unit of scent above `harm_at`, on a trunk of radius 1 with no tolerance
    harm_at: float = Field(default=0.3, ge=0)  # scent that does nothing to anyone

    # ---- a second food, grown from the waste of the first ----
    useful_waste: float = Field(default=0.7, ge=0, le=1)  # share of the light food eaten that becomes waste, not nutrients
    dark_growth: float = Field(default=3e-3, ge=0, le=0.1)  # share of the waste turned to dark food per step, in the deepest, darkest water
    dark_depth: float = Field(default=0.5, ge=0, lt=1)  # depth above which dark food grows
    waste_decay: float = Field(default=2e-4, ge=0, le=0.1)  # share of the waste that turns to nutrients by itself per step
    energy_per_dark: float = Field(default=0.18, ge=0)  # more than light food, as it is found only in the deeps

    # ---- seasons ----
    season: float = Field(default=0.3, ge=0, le=1)  # share of its light the world loses in midwinter
    year: int = Field(default=24_000, ge=1)  # steps from one midsummer to the next

    # ---- building with body matter ----
    build_rate: float = Field(default=2e-4, ge=0, le=0.01)  # share of its body a spore lays down per step at full effort
    build_least: float = Field(default=0.3, ge=0, le=1)  # share of its full body below which it has none to spare
    built_decay: float = Field(default=2e-5, ge=0, le=0.1)  # share of what is built that dissolves per step
    built_half: float = Field(default=0.15, gt=0)  # matter in a cell at which it is half as solid as can be
    built_drag: float = Field(default=0.5, ge=0, le=1)  # share of its speed that water loses per step in the most solid cell
    energy_per_built: float = Field(default=0.3, ge=0)  # of eating it; must stay below `growth_energy`, or eating oneself would pay

    # ---- bodies and carcasses ----
    body_matter: float = Field(default=0.15, ge=0)  # matter in a full-grown body, per cell of trunk area
    growth_share: float = Field(default=0.05, ge=0, le=1)  # share of what a spore eats that builds its body
    growth_energy: float = Field(default=0.35, ge=0)  # energy to build a unit of body; must exceed what eating enough carcass to build it gives back
    birth_growth: float = Field(default=0.4, ge=0, le=1)  # share of its full body a spore needs before it can split
    start_growth: float = Field(default=0.5, gt=0, le=1)  # the same for the founders of a world
    carcass_smell: float = Field(default=30.0, ge=0)  # smell of a carcass compared with as much plant food
    carcass_bite: float = Field(default=0.012, ge=0, le=0.1)  # share of the carcass under its body that a spore eats per step: a meal takes time
    carcass_tear: float = Field(default=0.04, ge=0, le=0.1)  # the same for a full bite by a jaw of 1, on top, of all the carcass in front of the mouth
    tear_reach: float = Field(default=3.0, ge=0)  # cells from the mouth that such a bite reaches
    meat_growth: float = Field(default=0.3, ge=0, le=1)  # share of the carcass a spore eats that builds its body; flesh is easier to turn into flesh than plants are
    diet_trade: float = Field(default=0.5, ge=0)  # what a gut gets out of a food is its share for it to this power: 1 is an even swap, more makes halfway worse than either end, 0 lets every gut use all of them fully
    diet_change: float = Field(default=0.03, ge=0, le=1)  # chance per birth that the gut is drawn afresh, on top of small changes
    blood_smell: float = Field(default=15.0, ge=0)  # smell of a wound, of the kind carcasses have, per unit of energy it will take to heal
    rest_smell: float = Field(default=30.0, ge=0)  # smell of a resting body, of the same kind, compared with as much plant food; `carcass_smell` for the dead
    carcass_decay: float = Field(default=1e-4, ge=0, le=0.1)  # share that rots into nutrients per step
    mauling: float = Field(default=40.0, ge=0)  # steps of rest that one step of a full bite or stab takes from a resting spore

    fat_kept: float = Field(default=0.8, ge=0, le=1)  # share of the energy a spore had left that its carcass holds

    # ---- energy (per step) ----
    reserve: float = Field(default=0.5, gt=0)  # most energy a trunk of radius 1 can store; grows with its area
    bite: float = Field(default=0.06, ge=0, le=0.1)  # share of the food at its skin that a spore takes in per step, when water passes fast
    trickle: float = Field(default=0.1, ge=0, le=1)  # the same in water that does not pass at all, compared with that; 1 makes moving no help
    flow_half: float = Field(default=0.02, gt=0)  # speed of the water past the skin, cells per step, that brings in half of the rest
    soak_gain: float = Field(default=2.0, ge=0)  # how much better soaking tissue takes in food than the skin of a trunk
    energy_per_food: float = Field(default=0.12, gt=0)
    energy_per_carcass: float = Field(default=1.0, ge=0)
    upkeep: float = Field(default=5e-5, ge=0)  # for a trunk of radius 1, in proportion to its area
    nose_upkeep: float = Field(default=2e-6, ge=0)  # per step, for each nose at full strength
    eye_upkeep: float = Field(default=1e-5, ge=0)  # per step, for an eye that sees as far and as wide as it can
    fin_upkeep: float = Field(default=2e-6, ge=0)  # per unit of fin length
    spike_upkeep: float = Field(default=2e-5, ge=0)  # the same on top, for a part as sharp as can be
    jet_upkeep: float = Field(default=1e-5, ge=0)  # the same, for a part that is all jet
    limb_muscle_upkeep: float = Field(default=1e-6, ge=0)  # the same, for one that is all muscle
    fat_upkeep: float = Field(default=2e-6, ge=0)  # the same, for one that is all fat and as wide as can be
    soak_upkeep: float = Field(default=2e-6, ge=0)  # the same, for one that is all soaking tissue
    glue_upkeep: float = Field(default=2e-6, ge=0)  # the same, for one that is all glue
    tolerance_upkeep: float = Field(default=3e-5, ge=0)  # per step, for full tolerance of scent on a trunk of radius 1
    store_room: float = Field(default=0.1, ge=0)  # energy such a part holds per unit of length
    work_cost: float = Field(default=0.007, ge=0)  # energy per unit of work muscles do at a gentle beat, and jets always
    sprint_cost: float = Field(default=0.035, ge=0)  # the same on top at full effort; grows with the square of the effort
    scent_cost: float = Field(default=1e-5, ge=0)
    brain_cost: float = Field(default=2e-8, ge=0)  # per connection
    start_energy: float = Field(default=0.7, gt=0, le=1)  # share of a full reserve, as are the next but one and `birth_energy`
    wake_energy: float = Field(default=0.25, gt=0, le=1)  # a resting spore, one that ran out of energy and stamina, wakes at this reserve

    # ---- touching ----
    stiffness: float = Field(default=0.02, ge=0, le=0.2)  # push per cell of overlap between two trunks
    rock_push: float = Field(default=0.08, ge=0, le=0.3)  # push of rock and built matter on a trunk that is fully inside; half as much on the middle and tip of each piece of a limb
    mouth_reach: float = Field(default=0.6, ge=0, le=0.7)  # how far past the nose a spore can bite another
    bite_strength: float = Field(default=5e-4, ge=0)  # a full bite by a trunk of radius 1, per step; grows with its area.
    stab_strength: float = Field(default=4e-3, ge=0)  # wound per step from a full-length spike on a trunk of radius 1; grows with its area
    charge_speed: float = Field(default=0.04, gt=0)  # closing speed at which a stab does its full damage; faster does up to double
    stick_strength: float = Field(default=0.05, ge=0, le=0.2)  # pull per cell of gap of all the glue a spore can use at once
    jaw_upkeep: float = Field(default=1e-5, ge=0)  # per step, for a jaw of strength 1
    armour_upkeep: float = Field(default=1e-4, ge=0)  # per step, for full armour on a trunk of radius 1
    bite_tear: float = Field(default=2.0, ge=0)  # wound a bite leaves, in the energy it takes to heal, compared with `bite_strength`
    rest_tear: float = Field(default=3.0, ge=0)  # how much deeper bites and stabs go in a resting spore, which cannot flinch or turn away
    limb_push: float = Field(default=0.02, ge=0, le=0.05)  # push per cell of overlap between a limb and a trunk or another limb; 0 lets limbs pass through
    sever: float = Field(default=0.05, ge=0)  # wound that bites a piece of 1 cell off, in energy; twice that if it is all hard. 0 keeps every limb whole
    regrow: float = Field(default=1e-4, ge=0, le=0.1)  # share of a lost piece that grows back per step
    wound_slow: float = Field(default=0.5, ge=0, le=1)  # share of its beat a spore loses when its wounds are nearly deep enough to kill
    healing: float = Field(default=1e-3, ge=0, le=0.1)  # share of a wound healed per step, paid for in energy
    lethal_wound: float = Field(default=0.5, gt=0)  # a wound that would take this share of a full reserve to heal kills
    bite_cost: float = Field(default=5e-5, ge=0)  # per step at full bite, whether or not it hits

    # ---- life and death ----
    lifespan: int = Field(default=60_000, ge=1)  # steps, on average; each spore gets 0.7 to 1.3 times this
    rest_limit: int = Field(default=4_000, ge=0)  # steps a starved spore can rest before it dies
    min_spores: int = Field(default=0, ge=0)  # below this, unrelated spores drift in; 0 allows extinction
    birth_energy: float = Field(default=0.3, gt=0, le=1)  # least energy for splitting in two
    child_least: float = Field(default=0.1, gt=0, lt=1)  # share of its energy and body a spore gives a child when it hardly wants to split
    child_most: float = Field(default=0.9, gt=0, lt=1)  # and when it wants to as much as it can
    mix: float = Field(default=1.0, ge=0, le=1)  # how evenly the genes of a child come from its parent and a spore stuck to it; 0 takes the parent's only
    birth_kept: float = Field(default=0.9, ge=0, le=1)  # share of the energy given to a child that survives the birth
    birth_gap: float = Field(default=3.0, ge=0)  # cells behind its parent that a child appears

    # ---- who founds the next world, as shares of `start_spores`; new random spores make up the rest. See `founding` ----
    found_alive: float = Field(default=0.4, ge=0, le=1)  # mutated from spores alive at the end
    found_longest: float = Field(default=0.2, ge=0, le=1)  # mutated from the longest-lived
    found_different: float = Field(default=0.2, ge=0, le=1)  # copies of the most different ones
    family_most: float = Field(default=0.25, gt=0, le=1)  # most from one family, which is counted across worlds, however well it did

    # ---- mutation ----
    mutation: float = Field(default=1.0, ge=0)  # scales every mutation; 0 makes exact copies
    plan_change: float = Field(default=0.04, ge=0, le=1)  # chance per birth that a limb gene is copied, and of each other change of plan
    cluster_change: float = Field(default=0.03, ge=0, le=1)  # chance per birth that a core cluster is copied, and that one is lost
    neuron_change: float = Field(default=0.05, ge=0, le=1)  # chance per birth that a core neuron is gained or lost
    connection_change: float = Field(default=0.01, ge=0, le=1)  # the same for each possible connection
    inherit_learnt: float = Field(default=0.0, ge=0, le=1)  # share of what a parent learnt that its child is born with

    # ---- brains ----
    # Learning rate and exploration are inherited; these set the typical values of unrelated spores.
    explore: float = Field(default=0.3, gt=0)  # spread of the random variation around each chosen action
    learn_rate: float = Field(default=1e-3, ge=0)  # 0 turns learning off
    forget: float = Field(default=0.1, ge=0)  # pull of every connection towards its strength at birth, relative to the learning rate
    discount: float = Field(default=0.99, ge=0, lt=1)  # per decision; with trace_decay, credit reaches back about 17 decisions
    trace_decay: float = Field(default=0.95, ge=0, lt=1)
    reward_scale: float = Field(default=40.0, gt=0)  # a decision spent in the thickest food is then worth about 1

    @model_validator(mode="after")
    def _regions_fit(self) -> Self:
        for cells, count in ((self.nx, self.regions_x), (self.ny, self.regions_y)):
            if cells % count or (count > 1 and cells // count < 64):
                raise ValueError(f"{cells} cells do not divide into {count} regions of a whole number of cells, at least 64 each")
        if self.found_alive + self.found_longest + self.found_different > 1 + 1e-9:
            raise ValueError("the shares of founders add up to more than 1")
        return self
