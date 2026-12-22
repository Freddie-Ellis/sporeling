# Ingredients: fewer rules, lower down

22 December 2026. **Built the same day:** all ten are in `src` and switched on. This is the design as it was; `laws.md` has the rules as they are, and
`devlog.md` what changed on the way. Each ingredient still has a setting that switches it off (`tests/plain.py` lists them).

**Aim (Freddie):** a less restrictive, more explorative world, made of basic ingredients instead of finished strategies. Ten ingredients
go in, but as seven laws that replace special rules, not as ten more on top.

## The seven laws

| Law | What it says | Ingredients | What it replaces |
|---|---|---|---|
| **1. Tissue** | A piece is a mix of tissues, and the mix decides what it does. Two new ones: **soak** takes in food, **glue** sticks | 1, 2 | Eating under the whole body, the grab at the mouth |
| **2. Flow feeds** | Skin takes in food as fast as water passes it, plus a trickle | 1 | Automatic eating |
| **3. Contact holds** | Glue holds whatever its piece touches: rock, spores, built walls | 2, 10 | Grab, clinging to rock, bites that hold on |
| **4. Matter goes round in two steps** | Waste from one food feeds the other. Matter can also be laid down hard | 4, 7 | Instant recycling, carrying, hoards that keep |
| **5. Water carries signals** | A spore can release any smell, real or fake, and one chemical that harms | 5 | The single scent |
| **6. Life has a pace** | Upkeep, strokes, healing and feeding all slow down together | 6, 8 | Rest as something that only happens to you |
| **7. A child is what its parent puts in** | The parent chooses the share; genes can come from two spores | 3, 9 | The half split, copying one parent only |

## How each one works

1. **Food with the flow.** Intake = today's rate x (trickle + the rest x speed / (speed + half-speed)), where speed is that of the water past
   the trunk or piece. It levels off, so speed is never free food. The trunk soaks a little, less under armour; soak tissue does better but
   is not muscle, hard or fat. Sweeping a limb counts as flow, so fanning food in works. `TODO:` trickle 0.1 and half-speed 0.02 cells per
   step are guesses; the quick test's birth and starvation counts settle them.
2. **Child share.** The strength of the Divide action sets the share of energy and body given, from 10% to 90%. The lower limits on energy and
   growth before a birth drop to what the smallest child needs to live.
3. **Sticky surfaces.** Glue on a piece holds what its tip is in, while the Stick action is on. Tips inside trunks are already found for stabs,
   so this reuses that. The hold pulls equally both ways, so a hunter can be held by its prey.
4. **Two foods.** Food A grows in light from nutrients. Eating it leaves waste. Food B grows from waste in the dark, best in deep water,
   and eating it gives nutrients back. Each group therefore feeds the other. The gut gene becomes three shares (A, B, flesh) that add up to 1.
5. **Chemicals.** Four smells: A, B, flesh, and one that only spores make. A spore can release any of them, so lures and disguise need no
   rule of their own. The fourth harms whoever sits in enough of it, its maker included, unless they pay for a tolerance gene.
6. **Seasons.** Light swells and fades over a year. `TODO:` a year of 24,000 steps (0.4 of a life) and a swing of half are guesses.
7. **Slowing down.** The Pace action slows everything in law 6. Running out of energy is the same law with the pace forced to its lowest.
   Drifters gain from this, so it goes in only if swimmers are holding their own by then.
8. **Mixing genes.** If a spore divides while stuck to another, each block of the child's genes comes from either one at random. Blocks are the trunk,
   each limb gene, each sense network, and the brain's core as a whole. The other spore pays nothing, which leaves room for freeloaders.
9. **Building.** The Build action lays down the spore's own body matter as hard stuff. It slows water, pushes trunks out and blocks sight as it
   thickens, dissolves slowly, and jaws can eat it. It acts as drag on the water, not as new rock cells, which is far simpler and safer for the solver.
10. **Solid limbs.** Limbs push on trunks and limbs. A deep enough wound to a piece severs it, with everything beyond it, and regrowing costs
    matter and energy. With 120 spores this may be cheaper than I first said, but it gets timed before it goes in.

## What goes, stays or loosens

| Rule today | Decision |
|---|---|
| Automatic eating | **Replaced** by laws 1 and 2 |
| Half split at birth | **Loosened** to a chosen share |
| Rest only as collapse | **Loosened** into a pace |
| Giving energy by mouth | **Removed.** Feeding others is still possible by leaving them more at birth or building with edible matter |
| Carrying and hoards | **Removed.** Fat stores energy inside, building stores matter outside |
| Grab, bite hold, clinging | **Merged** into glue |
| Eyes that give conclusions | **Replaced** by raw sight, below |
| Deeper bites on resting spores, and their smell | **Kept.** Freddie asked for more reason to attack resting spores |
| 120 places | **Kept as a limit of the hardware**, but food should run out first. If a quick test sits at the limit, lower `matter` |
| Longest-lived found the next world | **Kept for now**, because Freddie chose it. The alternative is a setting: founders drawn from those alive at the end. Freddie decides |

Settings that disappear: `bite_hold`, `grab_cost`, `load_size`, `load_drag`, `drop_rate`, `carry_cost`, `store_smell`.

## Senses, actions and genes, settled once

All of these go in first, as step 0. Anything whose ingredient is not in yet reads 0 or does nothing, so the brain is reshaped once.

- **Each eye (10, as now):** how close the nearest spore is, its colour (2 numbers), pattern, size, speed towards, speed across, how fast its limbs
  beat, how close rock is, how close built matter is. Gone: likeness, resting, attacking, wounded, carrying. A spore feels its own
  colour, so telling kin apart is something to learn.
- **Each nose (5, was 4):** pressure and the four smells.
- **Each piece (3 more):** its soak, its glue, and whether it is touching something.
- **Whole body:** four smell levels; tastes of A, B and flesh; light; touch ahead and left; being held; wounds; being bitten; hunger, tiredness, strength,
  growth, turning, own colour (2).
- **Actions besides the nerves (12, was 8):** Steer, Bite, Stick, Build, Pace, Divide, Colour, Pattern, and Release for each of the four smells.
- **Genes:** soak and glue join the tissues, the gut has three shares, and tolerance is new.

Old survivors will not load after step 0. That is expected.

## Building it

Step 0, then the ten in the order above. Each step gets one quick test with and without it, a check in `tests/` (matter still adds up,
pushes stay equal and opposite), the matching change to `laws.md` and the page's legend, and an entry in `devlog.md`.

**Stop and look before going on if** a number stops being finite, a world dies out in most seeds, or drifters gain. The quick test covers
a fifth of a life, so it shows breakage, not what evolves. That needs a longer run after each group, when Freddie wants one.
