# The laws of the world

Every number named here is a setting in [`config.py`](../src/sporeling/config.py), where its default and unit are given.
The defaults were chosen by trial; they are not measured from nature. Lengths are in cells and times in solver steps.
Energy has units of its own: a trunk of radius 1 can store `reserve` of it, and a bigger one more, in proportion to its area.

## 1. The world wraps, and can be divided into regions

There are no walls at the edges: whatever leaves one side comes back at the opposite one (tested: moving the whole world
half a box over changes nothing). No spore is told where it is.

By default it is one open world. Uneven walls of rock (`wall`) can divide it into regions (`regions_x` by `regions_y`). Every side that two regions share has one
narrow opening (`gap`) at a random place, which water, food, smells and spores can all pass through. The regions begin alike,
with the same number of rocks, sunlit spots and spores, so any lasting difference between them is evolution's doing. With one
region there are no walls.

### Habitats

Two smooth random patterns, about `habitat_size` across and with no edges, give every place a depth and a flow. They blend
into each other, so there are shallows and deeps, streams and calm water, and every mix between (tested).

- **Depth** sets the sunlit spots (law 6): broad bright beds in shallow water (`shallow_spot`), small rich vents in deep water
  (`deep_spot`). The water between is dim in the shallows, dark in the deeps, and poor.
- **Flow** sets how hard the water is stirred, from `calm` to `fast` times `current`.

## 2. Water and rock

The water is a real 2D fluid simulation (lattice Boltzmann, D2Q9, BGK) with a set `viscosity`. A gentle force stirs it
into large eddies of typical speed `current`, times the flow of each place (law 1), and the pattern shifts slowly (`current_change`).
A new world starts with the same pattern at a fifth of that speed (`start_flow`; tested), about as slow as settled water: the force alone does not keep the water at `current`.

Each region has its own rocks (`rocks`, `rock_size`), which never block an opening. Water flows round them, so there are eddies and still places behind
them. Food, smells and spores, limbs included, cannot pass through (`rock_push`; tested), and
neither can sight (tested): a spore can hide behind a rock.

## 3. Every push has an equal and opposite push

A spore moves only through forces from the water, from rock, and from others. Whatever the water gives a spore, the spore
gives back to the water. Without rock or built matter, total momentum is conserved (tested), apart from the stirring, which adds none
overall. This is why wakes exist.

**A push acts where it touches**, so it turns a spore as well as moving it (tested): one on the side of a long trunk or on the tip of a limb spins the body round.
Between spores this creates no motion and no spin: what one gets, the other gives up (tested).

## 4. Bodies

- **Trunk:** an ellipse from round to 2.5 times longer than wide, with the density of water. Water resists being pushed
  aside more than being slid past, so a long body glides forward easily, resists moving sideways and is slow to turn
  (tested). Drag from pushing water aside grows with speed squared (`trunk_drag`), which makes hurrying expensive. Armour adds to all of a trunk's
  drag (`armour_drag`), so an armoured spore is slower and clumsier (tested).
- **Limbs** are made of pieces, joined end to end or branching. A piece is a mix of tissues, and the mix decides what it does:

| Tissue | What it is for |
|---|---|
| Muscle | Turns the joint of the piece, with effort from the brain, and holds stamina |
| Hard | Makes its joint stiff. A hard, narrow piece has a tip that wounds (law 9). It costs more to build |
| Fat | Stores energy |
| Soak | Takes in food from the water that passes (law 6) |
| Glue | Holds what the tip touches (law 9) |
| Hollow | A jet, switched off for now (`jets`) |

  The shares add up to 1, so more of one is less of another.
- **Joints:** every piece turns about the place where it is attached. Its muscle, a spring (`joint_spring`), the water, whatever it touches and the pieces beyond it
  all turn that joint, and how far it swings is what comes out (tested). A soft joint without muscle trails in the current (tested). It moves freely for `joint_range` each way and is
  then held back (`joint_stop`).
- **Muscles have limited strength** (`muscle_strength`), more in a long, broad piece, and pull less the faster they shorten (`muscle_speed`). So a weak limb gives way to a heavy
  load instead of moving it. The brain sets how hard the muscles pull, and they pull to and fro in a rhythm that quickens with effort (`beat_rate`). A negative effort runs the rhythm backwards.
- **Hairs** can grow along one edge of a soft piece (the gene `hinge`). They open when the piece pushes water one way and lie flat when it goes the other way (`folded`, `flap_speed`), which is what
  makes a rowing stroke push (tested). Which way they open, and how much, is inherited: a rower whose hairs open the other way swims tail first (tested). A line of pieces that ripples swims without hairs (tested).
- **Nerves:** the brain asks for an effort from every piece, and pieces on one nerve do the average of what they want (tested).
- **Thrust:** nothing sets a swimming speed. It follows from the forces on this body in this water.

Unrelated spores have random bodies with limbs in mirrored pairs. Mutation is free to break the symmetry.

## 5. Growing

A spore is born with whatever share of its parent's matter the parent gave it (law 12) and grows only as it eats: a small share of the food it eats
becomes body (`growth_share`), and more of a carcass or of built matter (`meat_growth`), and that costs energy (`growth_energy`). Its genes set the
shape it grows towards. Longer limbs, hard stuff, fat, a bigger jaw and armour all take more to build. Growing is not a choice; a spore that eats
little stays small.

## 6. Matter goes round in two steps

The world holds a fixed amount of matter (`matter`): in two foods, in nutrients and waste dissolved in the water, in the bodies of spores, in what they
build and in carcasses. The total never changes (tested).

- **Light food** grows from nutrients (`food_growth`), faster the brighter the light. The light has two parts, so that no single place feeds most of the world (tested):
  - A **dim background** (`daylight`), brightest in the shallowest water and none in the deepest.
  - Many small **sunlit spots** (`suns`, `sun_size`), up to five times as bright (`sun_light`). Their size depends on the depth (law 1).
- **Spots move on:** they drift slowly and never leave their region (`sun_speed`, `sun_turn`). Now and then (`spot_stay`) one hands over: it fades over `spot_fade` steps while a new one
  brightens at the same pace, `spot_hop` times its size away, so that their edges overlap. The new one lies the way the old one was drifting, unless there is rock (tested). So a
  patch cannot be waited at for ever, but it can be followed.
- **Dark food** grows from waste (`dark_growth`), only in water that is both dark and deeper than `dark_depth` (tested).
- **Waste** is what is left of light food after a meal: `useful_waste` of what the eater does not build with (tested). What is left of everything else goes
  back as nutrients. Waste slowly turns to nutrients by itself (`waste_decay`), so light food does not depend on anyone eating the dark kind.
- **Seasons:** all light swells and fades over a `year`, and midwinter has `season` less of it (tested). Every world begins in midsummer.
- **Food comes with the water.** Skin takes in both foods from the water that passes it: a trickle in still water (`trickle`), more the faster it flows,
  levelling off (`flow_half`; tested). So swimming, waving a limb and holding on in a current all feed a spore. Where several want more
  than there is, all get the same share.
- **What eats:** the trunk, less where armour covers it, and limbs with soak tissue, which takes in more than bare skin (`soak_gain`; tested).
- **Uneaten food dissolves** (`food_decay`), faster where it cannot grow (`food_drift_decay`; tested), so little of what drifts off a patch lasts.
- **Carcasses:** a dead spore's body lies where it fell, can be eaten at the mouth, a little at a time (`carcass_bite`), gives more energy than food
  (`energy_per_carcass`), smells far stronger than as much food (`carcass_smell`) and rots (`carcass_decay`). A chosen bite tears at it from further away and faster (law 9). It also holds most of the energy
  its owner had left (`fat_kept`), so a well-fed victim is a richer meal than a starved one (tested). Building body costs more energy than
  eating it gives back, or a population could live on its own dead (tested).
- **Diet:** the gut of a spore has three shares that add up to 1: for light food, dark food and flesh. The smaller a share, the less it gets from that
  food (`diet_trade`; tested). A nearly full spore leaves the rest of a carcass for later (tested).

### Building

A spore can lay down matter of its own body as hard stuff behind it (`build_rate`), as long as it keeps `build_least` of its full body (tested). The energy it took to
grow that matter is gone. Built matter stays where it is put. The more of it in a cell (`built_half`), the more it slows the water (`built_drag`), pushes
trunks out and, once thick, hides what is behind it. It crumbles slowly into nutrients (`built_decay`), and any mouth can eat it (`energy_per_built`),
for less energy than it took to make.

## 7. Energy

| Gains | Costs |
|---|---|
| Light food (`energy_per_food`), dark food (`energy_per_dark`), carcass (`energy_per_carcass`) and built matter (`energy_per_built`), each less for a gut that does not suit it | Staying alive, by size (`upkeep`), and every part carried: limbs by their tissues, jaw, armour, muscle, noses, eyes, brain, tolerance |
| | The work muscles do in turning joints, and a little for pulling without moving (`hold_cost`), times `work_cost`, which costs far more per unit when sprinting (`sprint_cost`). It comes out of stamina first |
| | Growing, healing, changing looks, giving off smells, and biting |

A full spore wastes what it eats beyond a full reserve. A reserve grows with the body, and splitting halves both.

**Pace** matters: work costs more per unit the harder a spore tries. Before limbs had joints, a cell travelled cost a plain rower least at 40% to 60% effort and about twice as
much flat out, upkeep included. TODO: measure this again with joints.

**Slowing down:** a spore can slow its whole life, down to `slowest`: its upkeep, strokes, bites, eating, healing and refill of stamina all slow by the
same share (tested). Ageing does not. So it can wait out a bad time, at the price of doing little in it.

**Muscle** grows towards the effort a spore usually makes and fades when unused (`muscle_train`, `muscle_fade`). It makes
limbs stronger and their beat faster (`muscle_gain`), refills stamina faster, and costs upkeep.

**Stamina** is a small, fast store beside the slow one, energy. Strokes use it first, and only what it cannot cover comes from energy.
- **Size:** a little for the trunk (`stamina`) and more for limbs with a lot of muscle (`muscle_stamina`), just as fat in limbs holds more energy. So
  bodies can evolve towards sprinting or towards lasting.
- **Refill:** a steady share of the store per step (`refill`), whether the spore swims, glides or is still, and slower under armour
  (`armour_tiring`; tested). It is taken from energy, so stamina is never free (tested). A gentle stroke uses no more than the refill; a sprint does.
- **Empty:** muscles weaken and the beat slows, by up to `tired_loss` (tested), but the spore need not stop. It loses little strength until the store runs low.
- Splitting halves it, and what is left when a spore dies goes to the carcass.

## 8. Resting, starving, bleeding and growing old

A spore without energy lives on its stamina, and can still act (tested). When both are gone it collapses into rest, wounded or not. It drifts, stops
thinking and learning, and still absorbs the food that passes. Rest is the slowest pace
of life (`slowest`), forced on it: its upkeep is low, and so is what it takes in. At `wake_energy` it wakes with everything it had learnt. After
`rest_limit` steps it dies. Every spore also dies of old age, at 0.7 to 1.3 times `lifespan`.

**Wounds** add up. They heal slowly (`healing`), and healing is paid for in energy, so a wounded spore drains for a long
time after the fight. Resting spores do not heal. A spore dies on the spot once healing its wounds would take a set share of a
full reserve (`lethal_wound`), however much energy it has left, so a bigger spore can take more. A scratch never kills (tested).
Wounds also weaken its limbs and slow their beat, by up to `wound_slow`, and bleed a smell like that of a carcass (`blood_smell`; tested).

If everything dies, the world stays empty (`min_spores` can change that).

## 9. Touching

- **Bumping:** overlapping trunks push apart (`stiffness`), square to their edges, so a long body hit near one end swings round (tested).
- **Biting:** wounds the spore at the mouth (`bite_strength`, `bite_tear`) and takes no energy, so what the victim has stored is
  still in its carcass (tested). A bigger trunk and jaw bite harder, but a bigger victim can take more. Biting does not hold on.
  The same bite also tears at any carcass up to `tear_reach` in front of the mouth, on top of the slow eating of what the mouth is on (`carcass_tear`; tested). A stronger jaw tears faster.
  The gut still decides how fast and for how much, a full spore takes none, and a collapsed one cannot bite.
- **Glue:** while a spore wants to stick, each tip with glue holds what it touches: rock, built matter or another spore. The hold is a pull that grows with
  the gap (`stick_strength`), the same on both (tested), so a hunter can be held by its prey. A spore has one full grip to share
  between all its tips, and lets go when it stops wanting to. Holding rock slows the tip to a stop, not the
  body, so a spore can hang on while the current brings its food, swing round its hold (tested) or pull itself along.
- **Limbs** push on trunks and on other limbs (`limb_push`), equally both ways, except that sharp ones slide in (tested). They are stopped by rock and built matter and can
  push off them, as hard as their muscles can (tested). Pushing on what they touch costs muscles work as pushing water does (law 7; tested). A bite or stab into a limb wounds that limb. Once the
  wound is too deep for its size (`sever`; harder pieces take more), the piece comes off with everything that grows on it, and becomes carcass (tested). It
  grows back slowly (`regrow`), from matter that has to be eaten again.

- **Stabbing:** a sharp tip wounds whatever trunk or limb it is in, whoever moved into whom (`stab_strength`). A long, hard, narrow piece
  does far more harm than an ordinary bite, and a charge does up to eight times as much as standing still
  (`charge_speed`). A bigger
  body drives its sharp tips in harder, and they cost more upkeep than soft limbs (`spike_upkeep`).
- **Attacking pays only through a carcass**, or an enemy kept away. Eating the dead is the only way to live off others, besides eating what they built.
- **Armour** stops a share of every bite and stab.
- **Easy prey:** a resting spore cannot fight back. It smells like a carcass (`rest_smell`; tested), so it can be found from afar, bites and stabs go deeper in
  it (`rest_tear`; tested), and each also hurries its death (`mauling`).

## 10. Senses

| Sense | What it tells | What evolves |
|---|---|---|
| Smell | Light food, dark food, flesh and scent, each separately: differences between six noses, and overall strength | Place and strength of each nose |
| Sight | For each of up to four eyes, the closest spore in view that nothing hides: how close, its colour, pattern and size, how fast it comes closer and crosses the view, and how hard its limbs beat. Also how close rock and built matter are straight ahead of it, and how close the nearest carcass in its view is, if neither hides it (`carcass_seen`; tested). Food cannot be seen | Direction, width and range of each eye |
| Taste | Light food, dark food and flesh where it is, and how bright it is there | |
| Touch | Contact, water pressure at the noses, whether anyone is at the mouth, being held by glue, the position of each limb and whether its tip touches something. Each piece also feels how hard the water pushes it, towards the nose or tail and to the left or right (`push_sense_scale`; tested), averaged over a decision | |
| Pain | How badly it is wounded, and being bitten now | |
| Body | Hunger, tiredness (the share of its stamina that is spent), strength, growth, turning, and its own colour | |

Noses and eyes cost energy (`nose_upkeep`, `eye_upkeep`), so a spore keeps only the senses that pay. Eyes
give no judgements: whether another is kin, resting or dangerous is for the brain to work out from what it sees. A carcass looks like a carcass and a collapsed spore like a spore, though both smell of flesh.

## 11. Chemicals and looks

A spore can give off four smells, each at a cost (`scent_cost`). Three are the smells of light food, dark food and flesh (`fake_smell`), the same as the real ones,
so anyone who follows them can be misled. The fourth, scent, comes only from spores. It drifts and fades, and where it is thick (`harm_at`) it wounds
everyone in it (`harm`), its maker too, less the more tolerance they were born with (tested). Tolerance costs energy (`tolerance_upkeep`).
 
Relatives are born with similar colours, and a brain can shift its
spore's colour and choose one of four patterns. It has to insist (`look_firmness`), the change is slow (`look_change`) and
it costs energy (`look_cost`). Neither smells nor looks mean anything by themselves. Groups, alliances, warnings and
disguises can only come from what spores do about them.

## 12. Children and inheritance

A spore with at least `birth_energy` that has built `birth_growth` of its body can choose to split in two. The more strongly it wants to, the bigger the
share of its energy and matter that goes to the child, from `child_least` to `child_most` (tested), so many cheap children and a few well-fed ones are both possible. The child
loses a little of the energy (`birth_kept`) and starts out moving with its parent.

**Two parents:** if the spore is stuck to another by glue, its own or the other's, the genes are first mixed in blocks (`mix`; tested): the trunk, each limb, each
sense network, the rest of the brain, and each single trait come from either one at random. The other gives nothing else. The child then inherits,
with random mutations (`mutation`):

- its diet, which nearly always stays close to its parent's but now and then is drawn afresh (`diet_change`; tested)
- its body: size, shape, limbs with their tissues and hairs, jaw, armour, noses, eyes, birth colour and tolerance
- the architecture of its brain. Every eye, nose and piece of its body goes through a small network shared by all of its kind, so
  a new one works from birth. These feed a core of up to four clusters of up to six neurons, each with its own memory, from none to
  about 150 decisions, and the core feeds separate clusters for swimming, for biting, sticking and building, for smells and looks, and for dividing and slowing down.
  Reflexes run straight from senses to actions. Which core neurons and connections exist is inherited; now and then a whole
  cluster is copied, at half strength so little changes at first, or lost (`cluster_change`, `neuron_change`, `connection_change`)
- how readily each neuron learns
- the connection strengths its parent was **born** with, not what its parent learnt (`inherit_learnt` can change that)
- how fast it learns, and how much it varies its actions

## 13. Reward and selection

Within a life, the only thing a spore learns from is the change in its own energy, not counting what it spends on growing
or gives to a child. Credit for a reward reaches back about 17 decisions (`discount`, `trace_decay`), and what is not kept up
fades back to the strengths it was born with (`forget`). There is no bonus for swimming well, fighting, staying together or having children. Selection acts on
its own: spores that gather energy and split leave more descendants.

## 14. The next world

In an evolution run, each world lasts until its time is up or everything has died. Then a mix of spores founds the next one (`founding.py`; tested):

| Share of the founders | Who |
|---|---|
| `found_alive` (40%) | Mutated offspring of spores alive at the end, picked at random, so a family that lives fast and dies young counts as much as its numbers |
| `found_longest` (20%) | Mutated offspring of the longest-lived, dead or alive |
| `found_different` (20%) | Exact copies of the spores least like everyone already picked, by body, tissues, diet and senses |
| the rest (20%) | New random spores |

A family is one line of descent, followed from world to world: everyone whose dividing ancestors go back to the same random spore. It supplies at most `family_most` (25%) of the
founders of each world, however many worlds it has won (tested). Half of the places this leaves empty go to more of the most different spores, if other families have any, and the
rest to new random ones. If everything died, the longest-lived take the share of the living too.

"Longest-lived" is the share of its own allotted time that a spore lived in this world, so one that began it at some age gets no credit for that;
among those that lived all of it, the number of children decides. Each founder starts in the region its ancestor was last in.

## Approximations

- Spores are smaller than the grid can resolve, so they act on the water at points spread over neighbouring cells, not as
  solid shapes. Limbs of the same spore, or overlapping spores, share cells and blur together.
- Limbs touch things with the middle and tip of each piece, not all along it.
- Limbs have no weight of their own beyond the water they carry along, so forces on them pass straight on to the trunk.
- Muscles follow a rhythm built into each nerve. The brain sets its effort, not every pull.
- Built matter slows the water like a thick mesh. It never becomes rock to the water, however much there is.
- A growing spore gains the mass of its new matter without its momentum changing to match, and the energy the dead had left is always
  eaten on the spot.
- Food and smells spread slightly more than set, because the scheme that carries them adds diffusion of its own.
- Each spore notices at most its 12 closest neighbours, and at most 12 per search bin.
