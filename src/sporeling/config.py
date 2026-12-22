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
    current_change: float = Field(default=2e-4, ge=0)  # how fast the stirring pattern shifts, radians per step

    # ---- rocks ----
    rocks: int = Field(default=7, ge=0)  # in each region
    rock_size: float = Field(default=8.0, gt=0)  # typical radius

    # ---- swimming ----
    beat_rate: float = Field(default=0.14, ge=0, le=0.2)  # fin beat at full effort, radians of phase per step
    fin_swing: float = Field(default=1.0, ge=0, le=1.5)  # how far the most mobile limb sweeps each way, radians
    fin_drag: float = Field(default=4.0, ge=0, le=10)  # drag coefficient of an open fin
    folded: float = Field(default=0.05, ge=0, le=1)  # drag of a folded fin compared with an open one
    fin_inertia: float = Field(default=1.0, ge=0)  # water that turns with each fin, per unit of fin length
    bulk_drag: float = Field(default=0.15, ge=0)  # drag of a broad part that is all fat, compared with an open paddle
    give: float = Field(default=0.4, ge=0, le=1)  # hold on the water that a perfectly soft blade loses by bending on the power stroke
    steer_angle: float = Field(default=0.8, ge=0, le=1.5)  # how far the most steerable limb bends, radians
    steer_rate: float = Field(default=0.04, ge=0, le=1)  # share of the way to where it wants to steer a limb bends per step
    softness: int = Field(default=2, ge=0, le=8)  # how many times pushes on the water are averaged with the cells around them
    trunk_drag: float = Field(default=0.8, ge=0, le=10)  # drag on the width a trunk turns to the water, with speed squared
    armour_drag: float = Field(default=1.5, ge=0)  # extra drag of a trunk covered in armour, compared with a bare one

    load_drag: float = Field(default=1.0, ge=0)  # extra drag of a trunk with a full load, compared with an empty one

    # ---- jets ----
    jets: bool = False  # whether hollow, squirting pieces can evolve
    squirt_at: float = Field(default=0.5, ge=0, lt=1)  # effort above which a jet squirts
    jet_room: float = Field(default=0.32, ge=0)  # water a jet of length 1 holds, cells^2; grows with the square of its length
    jet_speed: float = Field(default=1.5, ge=0)  # speed at which it leaves at full effort, cells per step
    jet_limit: float = Field(default=0.25, gt=0, le=0.4)  # water already rushing this fast cannot be pushed on
    jet_empty: float = Field(default=32.0, ge=1)  # steps a full jet lasts at full effort
    jet_refill: float = Field(default=400.0, ge=1)  # steps to fill an empty one

    # ---- strength and tiredness ----
    muscle_gain: float = Field(default=0.5, ge=0, le=1)  # how much faster fully trained fins beat
    muscle_train: float = Field(default=1.2e-4, ge=0)  # how fast muscle grows towards the effort a spore makes, per step
    muscle_fade: float = Field(default=6e-5, ge=0)  # how fast unused muscle is lost, per step
    muscle_upkeep: float = Field(default=6e-5, ge=0)  # per step, for full muscle on a trunk of radius 1
    cruise: float = Field(default=0.4, ge=0, le=1)  # effort an untrained spore can keep up for ever; muscle adds up to 0.2
    tiring: float = Field(default=9e-3, ge=0)  # tiredness per step, times the square of the effort above cruising
    recovery: float = Field(default=7e-4, ge=0)  # share of its tiredness a still spore loses per step
    tired_loss: float = Field(default=0.7, ge=0, le=1)  # share of its beat an exhausted spore loses; thrust falls with the square
    armour_tiring: float = Field(default=2.0, ge=0)  # how much faster full armour tires: 2 is three times as fast at a cover of 1

    # ---- sensing ----
    sense_reach: float = Field(default=0.6, ge=0)  # sensors sit this far outside the trunk
    pressure_sense_scale: float = Field(default=2e-3, gt=0)  # pressure difference that nearly saturates a sensor

    # ---- looks ----
    look_change: float = Field(default=0.02, ge=0, le=1)  # share of the way to its chosen look a spore gets per decision
    look_firmness: float = Field(default=0.4, ge=0)  # how much its brain must insist before the look changes at all
    look_cost: float = Field(default=0.03, ge=0)  # energy for half a turn of the colour circle, or two patterns

    # ---- food and scent ----
    matter: float = Field(default=0.12, gt=0, le=1)  # in food, nutrients, spores and carcasses, average per cell; never changes
    suns: int = Field(default=10, ge=1)  # sunlit spots in each region, which they never leave; food grows best there
    daylight: float = Field(default=0.0, ge=0, le=1)  # light everywhere else, compared with the middle of a spot
    sun_size: float = Field(default=8.0, gt=0)  # cells from the middle of a spot to where light is 60% as strong
    sun_speed: float = Field(default=1e-3, ge=0, le=0.05)  # cells per step that a spot wanders
    sun_turn: float = Field(default=0.02, ge=0)  # how sharply it changes direction, radians per decision
    spot_stay: float = Field(default=1500.0, gt=0)  # decisions a spot stays, on average, before it moves to a random place in its region
    food_growth: float = Field(default=3e-3, ge=0, le=0.1)  # share of the nutrients turned to food per step in full light
    food_decay: float = Field(default=2e-4, ge=0, le=0.1)  # share of uneaten food that dissolves into nutrients per step
    food_spread: float = Field(default=0.005, ge=0, le=0.08)  # diffusion, cells^2 per step
    nutrient_spread: float = Field(default=0.05, ge=0, le=0.08)
    smell_spread: float = Field(default=0.08, ge=0, le=0.08)  # with smell_fade, food is smelt about 10 cells away
    smell_fade: float = Field(default=1e-3, gt=0, le=1)
    scent_spread: float = Field(default=0.02, ge=0, le=0.08)
    scent_fade: float = Field(default=1e-3, ge=0, le=1)  # fraction lost per step
    scent_release: float = Field(default=0.02, ge=0)  # at full release, per step

    # ---- carrying ----
    store_smell: float = Field(default=0.2, ge=0)  # smell of food put down, compared with as much growing food
    store_decay: float = Field(default=2e-5, ge=0, le=0.1)  # share of food put down that dissolves per step
    load_size: float = Field(default=0.4, ge=0)  # most matter a spore can carry, per cell of trunk area
    drop_rate: float = Field(default=0.02, ge=0, le=0.1)  # share of its load a spore lets go per step
    carry_cost: float = Field(default=2e-5, ge=0)  # per step, for a full load on a trunk of radius 1

    # ---- bodies and carcasses ----
    body_matter: float = Field(default=0.15, ge=0)  # matter in a full-grown body, per cell of trunk area
    growth_share: float = Field(default=0.05, ge=0, le=1)  # share of what a spore eats that builds its body
    growth_energy: float = Field(default=0.35, ge=0)  # energy to build a unit of body; must exceed what eating enough carcass to build it gives back
    birth_growth: float = Field(default=0.7, ge=0, le=1)  # share of its full body a spore needs before it can split
    start_growth: float = Field(default=0.5, gt=0, le=1)  # the same for the founders of a world
    carcass_smell: float = Field(default=30.0, ge=0)  # smell of a carcass compared with as much plant food
    carcass_bite: float = Field(default=0.012, ge=0, le=0.1)  # share of the carcass under its body that a spore eats per step: a meal takes time
    meat_growth: float = Field(default=0.3, ge=0, le=1)  # share of the carcass a spore eats that builds its body; flesh is easier to turn into flesh than plants are
    diet_trade: float = Field(default=1.0, ge=0)  # how much a gut that suits one food loses on the other: 1 is an even swap, more makes halfway worse than either end, 0 lets every gut use both fully
    diet_change: float = Field(default=0.03, ge=0, le=1)  # chance per birth that the gut is drawn afresh, on top of small changes
    blood_smell: float = Field(default=15.0, ge=0)  # smell of a wound, of the kind carcasses have, per unit of energy it will take to heal
    carcass_decay: float = Field(default=2e-4, ge=0, le=0.1)  # share that rots into nutrients per step
    mauling: float = Field(default=40.0, ge=0)  # steps of rest that one step of a full bite or stab takes from a resting spore

    fat_kept: float = Field(default=0.8, ge=0, le=1)  # share of the energy a spore had left that its carcass holds

    # ---- energy (per step) ----
    reserve: float = Field(default=0.5, gt=0)  # most energy a trunk of radius 1 can store; grows with its area
    bite: float = Field(default=0.06, ge=0, le=0.1)  # share of the food under its body that a spore eats per step
    energy_per_food: float = Field(default=0.08, gt=0)
    energy_per_carcass: float = Field(default=1.0, ge=0)
    upkeep: float = Field(default=5e-5, ge=0)  # for a trunk of radius 1, in proportion to its area
    nose_upkeep: float = Field(default=2e-6, ge=0)  # per step, for each nose at full strength
    eye_upkeep: float = Field(default=1e-5, ge=0)  # per step, for an eye that sees as far and as wide as it can
    fin_upkeep: float = Field(default=2e-6, ge=0)  # per unit of fin length
    spike_upkeep: float = Field(default=2e-5, ge=0)  # the same on top, for a part as sharp as can be
    jet_upkeep: float = Field(default=1e-5, ge=0)  # the same, for a part that is all jet
    limb_muscle_upkeep: float = Field(default=1e-6, ge=0)  # the same, for one that is all muscle
    fat_upkeep: float = Field(default=2e-6, ge=0)  # the same, for one that is all fat and as wide as can be
    store_room: float = Field(default=0.1, ge=0)  # energy such a part holds per unit of length
    work_cost: float = Field(default=0.025, ge=0)  # energy per unit of work limbs do on the water at a gentle beat, and jets always
    sprint_cost: float = Field(default=0.125, ge=0)  # the same on top at full effort; grows with the square of the effort
    scent_cost: float = Field(default=1e-5, ge=0)
    brain_cost: float = Field(default=2e-8, ge=0)  # per connection
    start_energy: float = Field(default=0.7, gt=0, le=1)  # share of a full reserve, as are the next but one and `birth_energy`
    rest_upkeep: float = Field(default=0.05, ge=0, le=1)  # upkeep while resting, as a fraction of normal
    wake_energy: float = Field(default=0.25, gt=0, le=1)  # a resting spore wakes at this reserve

    # ---- touching ----
    stiffness: float = Field(default=0.02, ge=0, le=0.2)  # push per cell of overlap between two trunks
    rock_push: float = Field(default=0.08, ge=0, le=0.3)  # push of a rock on a trunk that is fully inside it
    mouth_reach: float = Field(default=0.6, ge=0, le=0.7)  # how far past the nose a spore can bite or feed another
    bite_strength: float = Field(default=5e-4, ge=0)  # a full bite by a trunk of radius 1, per step; grows with its area. Also the energy a full gift hands over
    stab_strength: float = Field(default=4e-3, ge=0)  # wound per step from a full-length spike on a trunk of radius 1; grows with its area
    charge_speed: float = Field(default=0.04, gt=0)  # closing speed at which a stab does its full damage; faster does up to double
    grab_strength: float = Field(default=0.05, ge=0, le=0.2)  # pull per cell of a grab at full strength
    grab_cost: float = Field(default=2e-5, ge=0)  # per step at full grab
    jaw_upkeep: float = Field(default=1e-5, ge=0)  # per step, for a jaw of strength 1
    armour_upkeep: float = Field(default=1e-4, ge=0)  # per step, for full armour on a trunk of radius 1
    bite_tear: float = Field(default=2.0, ge=0)  # wound a bite leaves, in the energy it takes to heal, compared with `bite_strength`
    bite_hold: float = Field(default=0.5, ge=0)  # how firmly a full bite holds on, compared with a full grab, for a jaw of strength 1
    wound_slow: float = Field(default=0.5, ge=0, le=1)  # share of its beat a spore loses when its wounds are nearly deep enough to kill
    healing: float = Field(default=1e-3, ge=0, le=0.1)  # share of a wound healed per step, paid for in energy
    lethal_wound: float = Field(default=0.5, gt=0)  # a wound that would take this share of a full reserve to heal kills
    bite_cost: float = Field(default=5e-5, ge=0)  # per step at full bite, whether or not it hits

    # ---- life and death ----
    lifespan: int = Field(default=60_000, ge=1)  # steps, on average; each spore gets 0.7 to 1.3 times this
    rest_limit: int = Field(default=8_000, ge=0)  # steps a starved spore can rest before it dies
    min_spores: int = Field(default=0, ge=0)  # below this, unrelated spores drift in; 0 allows extinction
    birth_energy: float = Field(default=0.6, gt=0, le=1)  # least energy for splitting in two
    birth_kept: float = Field(default=0.9, ge=0, le=1)  # share of the child's half that survives the birth
    birth_gap: float = Field(default=3.0, ge=0)  # cells behind its parent that a child appears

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
        return self
