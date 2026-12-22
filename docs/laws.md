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
  (`deep_spot`). The water between is dark and poor.
- **Flow** sets how hard the water is stirred, from `calm` to `fast` times `current`.

## 2. Water and rock

The water is a real 2D fluid simulation (lattice Boltzmann, D2Q9, BGK) with a set `viscosity`. A gentle force stirs it
into large eddies of typical speed `current`, times the flow of each place (law 1), and the pattern shifts slowly (`current_change`).

Each region has its own rocks (`rocks`, `rock_size`), which never block an opening. Water flows round them, so there are eddies and still places behind
them. Food, smells and spores cannot pass through (`rock_push`), and
neither can sight (tested): a spore can hide behind a rock.

## 3. Every push has an equal and opposite push

A spore moves only through forces from the water, from rock, and from others. Whatever the water gives a spore, the spore
gives back to the water. Without rock, total momentum is conserved (tested), apart from the stirring, which adds none
overall. This is why wakes exist.

## 4. Bodies

- **Trunk:** an ellipse from round to 2.5 times longer than wide, with the density of water. Water resists being pushed
  aside more than being slid past, so a long body glides forward easily, resists moving sideways and is slow to turn
  (tested). Drag from pushing water aside grows with speed squared (`trunk_drag`), which makes hurrying expensive. Armour adds to all of a trunk's
  drag (`armour_drag`), so an armoured spore is slower and clumsier (tested).
- **Appendages:** up to six, each with its own place, length and sharpness. A blunt one is a paddle. It sweeps faster the
  more effort the brain gives it (`beat_rate`), open while pushing the way the brain asks and folded on the way back
  (`folded`). A sharp one is a spike: nearly useless for swimming, and a weapon (law 9).
- **Nerves:** the brain asks for an effort from every piece, and pieces on one nerve do the average of what they want (tested).
- **Thrust:** nothing sets a swimming speed. It follows from the forces on this body in this water.

Unrelated spores have random bodies with appendages in mirrored pairs. Mutation is free to break the symmetry.

## 5. Growing

A spore is born at about half its parent's matter and grows only as it eats: a small share of the plants it eats becomes body
(`growth_share`), and more of a carcass (`meat_growth`), and that costs energy (`growth_energy`). Its genes set the shape it grows towards. Longer appendages,
spikes, a bigger jaw and armour all take more to build. Growing is not a choice; a spore that eats little stays small.

## 6. Matter goes round; food comes from light

The world holds a fixed amount of matter (`matter`): in food, in nutrients dissolved in the water, in the bodies and loads
of spores, and in carcasses. The total never changes (tested).

- **Light:** nutrients turn into food (`food_growth`) only in sunlit spots, plus any `daylight` (none by default). The spots
  drift slowly and never leave their region (`suns`, `sun_size`, `sun_speed`, `sun_turn`), and now and then one goes out
  and another lights up somewhere else (`spot_stay`), so a patch cannot simply be waited at (tested). Their size depends on
  the depth (law 1).
- **Patches run out:** a spore eats a large share of what is under it (`bite`), so a patch is stripped quickly and regrows
  slowly. Finding the next one, and getting there first, is what takes the effort.
- **Eating:** a spore eats a share of what is under its body each step (`bite`), so it leaves a grazed trail, and a bigger
  body clears a wider path. If several want more than there is, all get the same share.
- **Returning:** all the matter a spore does not build with goes straight back to the water as nutrients. Uneaten food
  dissolves too (`food_decay`).
- **Carcasses:** a dead spore's body lies where it fell, can be eaten at the mouth, a little at a time (`carcass_bite`), gives more energy than plants (`energy_per_carcass`), smells far
  stronger than as much plant food (`carcass_smell`) and rots
  (`carcass_decay`). It also holds most of the energy its owner had left (`fat_kept`), so a well-fed victim is a richer meal
  than a starved one (tested). Building body costs more energy than eating it gives back, or a population could live on its own dead (tested).
- **Diet:** every spore is born with a gut somewhere between plants and meat. The better it suits meat, the less energy the spore
  gets from plants, and the closer to plants, the slower it eats carcasses (`diet_trade`; tested). A nearly full spore leaves the rest of a carcass for
  later (tested).
- **Carrying and hiding:** a spore can load up food and carcass instead of eating them, up to `load_size`, and put them down
  behind it later. Plant food put down stays exactly where it is, dissolves only slowly (`store_decay`) and smells faint
  (`store_smell`), so it can be hidden, in a crevice or a lee, and found again; anyone who finds it can eat it (tested). It pays to carry (`carry_cost`), a full load adds drag (`load_drag`), and it drops everything when it dies.

## 7. Energy

| Gains | Costs |
|---|---|
| Food (`energy_per_food`, less for a gut that suits meat) and carcass (`energy_per_carcass`) | Staying alive, by size (`upkeep`), and every part carried: appendages, jaw, armour, muscle, noses, eyes, brain |
| Gifts | The work the paddles do on the water (`work_cost`), which costs far more per unit when sprinting (`sprint_cost`) |
| | Growing, healing, changing looks, carrying, and using scent, mouth or grab |

A full spore wastes what it eats beyond a full reserve. A reserve grows with the body, and splitting halves both.

**Pace** matters: for a typical body in still water, a cell travelled costs least at about 40% effort and about three times as
much flat out, upkeep included.

**Muscle** grows towards the effort a spore usually makes and fades when unused (`muscle_train`, `muscle_fade`). It makes
paddles beat faster (`muscle_gain`), raises the pace a spore can keep up, and costs upkeep. **Tiredness** builds up when a
spore works harder than it can keep up (`cruise`, `tiring`), and faster the more armour it wears (`armour_tiring`). It slows
every limb (`tired_loss`), so an exhausted spore has less than a tenth of its thrust, and wears off as the spore eases off
(`recovery`).

## 8. Resting, starving, bleeding and growing old

A spore that runs out of energy goes dormant, wounded or not. It drifts, stops thinking and learning, spends little
(`rest_upkeep`) and absorbs the food that passes. At `wake_energy` it wakes with everything it had learnt. After
`rest_limit` steps it dies. Every spore also dies of old age, at 0.7 to 1.3 times `lifespan`.

**Wounds** add up. They heal slowly (`healing`), and healing is paid for in energy, so a wounded spore drains for a long
time after the fight. Resting spores do not heal. A spore dies on the spot once healing its wounds would take a set share of a
full reserve (`lethal_wound`), however much energy it has left, so a bigger spore can take more. A scratch never kills (tested).
Wounds also slow the beat of its limbs, by up to `wound_slow`, and bleed a smell like that of a carcass (`blood_smell`; tested).

If everything dies, the world stays empty (`min_spores` can change that).

## 9. Touching

- **Bumping:** overlapping trunks push apart (`stiffness`).
- **Biting:** wounds the spore at the mouth (`bite_strength`, `bite_tear`) and takes no energy, so what the victim has stored is
  still in its carcass (tested). A bigger trunk and jaw bite harder, but a bigger victim can take more. A bite also holds on, more
  firmly with a stronger jaw (`bite_hold`).
- **Stabbing:** a spike wounds whatever trunk its tip is in, whoever moved into whom (`stab_strength`). A full-length spike
  does far more harm than an ordinary bite, and a charge does up to eight times as much as standing still
  (`charge_speed`). A bigger
  body drives its spikes in harder, and spikes cost more upkeep than paddles (`spike_upkeep`).
- **Attacking pays only through a carcass**, or an enemy kept away. Eating the dead is the only way to live off others.
- **Armour** stops a share of every bite and stab.
- **Grabbing:** a spore can hold on to the one at its mouth, and they are pulled along together (`grab_strength`). The hold is at the mouth. Against
  a rock, the same grab holds it still in the current.
- **Giving:** the mouth can also give energy away. Nothing rewards it.
- **Easy prey:** a resting spore cannot fight back, and every bite and stab also hurries its death (`mauling`).

## 10. Senses

| Sense | What it tells | What evolves |
|---|---|---|
| Smell | Plant food, carcasses and scent, each separately: differences between six noses, and overall strength | Place and strength of each nose |
| Sight | For each of up to four eyes, the closest spore in view and not behind rock: how close, how alike, its colour, whether it is bigger, resting, approaching, attacking, wounded or carrying. Also how close rock is | Direction, width and range of each eye |
| Touch | Contact, water pressure at the noses, whether anyone is at the mouth, the position of each limb | |
| Pain | How badly it is wounded, and being bitten now | |
| Body | Hunger, tiredness, strength, growth, load, turning | |

Noses and eyes cost energy (`nose_upkeep`, `eye_upkeep`), so a spore keeps only the senses that pay.

## 11. Scent and looks

A spore can release a scent that drifts and fades. Relatives are born with similar colours, and a brain can shift its
spore's colour and choose one of four patterns. It has to insist (`look_firmness`), the change is slow (`look_change`) and
it costs energy (`look_cost`). Neither scent nor looks mean anything by themselves. Groups, alliances, warnings and
disguises can only come from what spores do about them.

## 12. Children and inheritance

A spore with at least `birth_energy` that has built `birth_growth` of its body can choose to split in two. Half its energy
and half its matter go to the child, which loses a little of the energy (`birth_kept`). The child inherits, with random
mutations (`mutation`):

- its diet, which nearly always stays close to its parent's but now and then is drawn afresh (`diet_change`; tested)
- its body: size, shape, appendages, jaw, armour, noses, eyes and birth colour
- the architecture of its brain. Every eye, nose and piece of its body goes through a small network shared by all of its kind, so
  a new one works from birth. These feed a core of up to four clusters of up to six neurons, each with its own memory, from none to
  about 150 decisions, and the core feeds separate clusters for swimming, for mouth, grab and carry, for signals, and for dividing.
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

In an evolution run, each world lasts until its time is up or everything has died. The 32 longest-lived spores, dead or
alive, of each region found the same region of the next one: an exact copy of each, then mutated copies. A spore belongs to
the region it was last in, so one that crosses over and lives long can settle its line there. "Longest-lived" is the share of its own allotted
time that a spore lived in this world, so one that began it at some age gets no credit for that; among those that lived all of it, the number of children decides.

## Approximations

- Spores are smaller than the grid can resolve, so they act on the water at points spread over neighbouring cells, not as
  solid shapes. Appendages of the same spore, or overlapping spores, share cells and blur together.
- Appendages pass through each other, through trunks and through rock. Only trunks push each other apart, and only spike
  tips wound.
- A growing spore gains the mass of its new matter without its momentum changing to match, a load adds drag but no
  mass, and the energy the dead had left is always eaten on the spot, even by a spore that carries the meat away.
- Food and smells spread slightly more than set, because the scheme that carries them adds diffusion of its own.
- Each spore notices at most its 12 closest neighbours, and at most 12 per search bin.
