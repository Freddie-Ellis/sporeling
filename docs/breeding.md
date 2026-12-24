# Breeding swimmers: bodies evolve while brains practise

Started 23 December 2026. Freddie's idea: focus on one skill, let spores train their brains and also evolve bodies, and run many of them.
It follows [practice.md](practice.md), where one spore practised with a body that could not change. Code: `src/sporeling/breeding.py`.

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh skill=cheap
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh skill=fast
```

Runs are kept in `runs/breeding/<time>-.../`, which is not in git: `generations.json` (settings, and score, parent, family and body of every spore in every
generation), the best spore of each generation, the last parents, `compare.json` and the pages in `watch/`.

## How it works

- **The water:** 64 spores in one still, dark pool of 384 x 384 cells, each starting in a 48 x 48 room of its own. They pass through each other. Water, bodies, muscles, stamina and upkeep follow the usual laws. Energy is topped up after
  every decision, there is no food, and nobody dies.
- **A round** is 250 decisions, 2,000 steps, as in the practice experiments. Everyone starts rested, in a random room, facing a random way.
- **A generation:** 2 rounds as born (cheap swimming only, to set the price of energy), 10 rounds of practice, then 4 test rounds with learning off. The same 4 rounds are also swum without what was learnt, to show what practice was worth.
- **Pay while practising:** 5 per cell travelled, measured over a stroke. For cheap swimming, less a price on energy that makes swimming as well as it did as born worth 0. The spore is told its pay less what it usually gets.
- **Who breeds:** the best 16 live on, at most 4 from one family. The other 48 places go to their young, each a mutated copy of one parent.
- **Mutation:** the open world's own: body plan, brain layout, connection strengths, learning speed and amount of random variation all change.
- **Choice: young inherit what their parent learnt.** Otherwise 10 rounds of practice would be forgotten each time. In the open world they do not.
- **The first generation:** the best 60 of 512 random spores, and spore 869 with three mutated copies.
- **Score, cheap:** cells made good per unit of energy, upkeep included. Distance is measured between places 50 decisions apart, so tight circles earn little. Below 30 cells a round, a little more than 869 does, the score shrinks in proportion, so that drifting
  for next to nothing does not win.
- **Score, fast:** cells made good per 100 steps.
- **Nobody is carried along:** *measured* with 48 swimmers and 16 spores that never move, in a pool with rooms of 64 cells: the still ones made good 0.01 to 0.1 cells a round, the swimmers 29. With rooms of 48, still copies made good 0.2 to 0.5.

## Cheap swimming (one run, seed 0, 40 generations, 62 minutes on the T500)

Run `20261223-164502-seed0`. Scores are those the parents were chosen on.

| Generation | Best | Parents, average | Middle of all 64 | Parents: cells a round | Parents: energy a round | Trunk radius |
|---|---|---|---|---|---|---|
| 1 | 111 | 71 | 30 | 31 | 0.40 | 1.07 |
| 5 | 175 | 143 | 109 | 43 | 0.30 | 1.05 |
| 10 | 272 | 196 | 147 | 46 | 0.24 | 1.04 |
| 20 | 354 | 268 | 213 | 60 | 0.24 | 0.91 |
| 30 | 364 | 285 | 236 | 55 | 0.20 | 0.92 |
| 40 | 388 | 306 | 260 | 53 | 0.18 | 0.82 |

**Fresh tests** (`runs/breeding/compare.py`, 12 new rounds nobody was chosen on, learning off):

| Spore | Cells per unit of energy | Cells a round | Energy a round |
|---|---|---|---|
| 869 as born | 46 | 26 | 0.57 |
| best of generation 1 | 111 | 44 | 0.40 |
| family 7 | 392 | 63 | 0.16 |
| family 8 | 387 | 60 | 0.15 |
| family 4 | 274 | 49 | 0.18 |
| family 3 | 223 | 56 | 0.25 |

![The best swimmer of each family at the end of a round](images/2026-12-23-efficient-swimmers.jpg)

- **The best swim about twice as far as 869 on a little over a quarter of the energy.** 869's own family was gone from the parents by generation 3.
- **What they look like:** families 8 and 7 are small trunks with a pair of long, jointed arms, fully haired, beating together on one nerve: another breaststroke, found separately from random spores. Family 4 has a longer trunk and two nerves,
  family 3 only two pieces.
- **A trick they found: living slowly.** Spores can slow their whole life, upkeep and strokes alike, down to 15% of full pace. Families 8 and 7 do so nearly all the time. In this pool it costs nothing but speed; in the open world it also slows eating.
  With the wish to slow down cut out of the brain (`runs/breeding/slow.py`, 4 rounds, 6 or 7 copies): family 8 falls from 386 to 176, family 7 from 389 to 116, family 4 from 276 to 218 (but goes 140 cells a round instead of 49), family 3 from 222 to 196.
  869 stays at 46. So even at full pace they beat 869 by 2.5 to 4.7 times.
- **Evolution did most of the work, not practice.** In generation 1 practice helped: 46 of 64 spores did more than 2% better than without it, and 16 worse. From generation 2 on it made no difference in the middle (0.97 to 1.02 times, every generation),
  with about as many hurt as helped. The learning speed of the parents fell from 0.0018 to 0.0005 (median). See also "Without practice" below.

**To watch:** `runs/breeding/20261223-164502-seed0/watch/beside-869.html` and `families.html`. To make them for another run: `python -m sporeling.watch_breeding <folder>`.

## Fast swimming (one run, seed 0, 40 generations, 54 minutes)

Run `20261223-175155-fast-seed0`. The same 512 random spores were looked at, but others were the fastest. In cells per 100 steps:

| Generation | Best | Parents, average | Middle of all 64 | Parents: energy a round | Trunk radius |
|---|---|---|---|---|---|
| 1 | 4.4 | 2.2 | 1.2 | 0.65 | 1.11 |
| 5 | 5.5 | 3.8 | 3.1 | 0.80 | 1.29 |
| 10 | 7.0 | 5.3 | 4.1 | 0.84 | 1.32 |
| 20 | 9.0 | 7.0 | 5.7 | 0.95 | 1.44 |
| 30 | 9.8 | 7.8 | 6.6 | 0.96 | 1.44 |
| 40 | 10.5 | 8.8 | 7.5 | 1.01 | 1.42 |

**Fresh tests**, 12 rounds as above:

| Spore | Cells per 100 steps | Cells a round | Energy a round | Cells per unit of energy |
|---|---|---|---|---|
| 869 as born | 1.3 | 26 | 0.57 | 46 |
| best of generation 1 | 4.6 | 92 | 1.01 | 91 |
| family 1 | 10.4 | 208 | 0.99 | 211 |
| family 8 | 9.4 | 188 | 0.93 | 203 |
| family 10 | 8.3 | 167 | 1.31 | 128 |
| family 15 | 8.0 | 160 | 0.90 | 177 |

![The fastest swimmer of each family, halfway through a round](images/2026-12-23-fast-swimmers.jpg)

- **The best is 8 times as fast as 869,** on 1.7 times the energy, so it also gets 4.6 times as far on the same energy.
- **What they look like:** the opposite of the cheap ones. Bodies grew instead of shrinking, and limbs are mostly muscle (80% in family 1).
- **The fastest swims tail first,** *seen* in the replay: two short, broad, jointed arms at its head push it backwards. It has no core neurons left at all: it swims by reflex.
- **They live at full pace** (*seen* for family 1).
- **It may be a long sprint.** In the replay the stamina of family 1 was down to 50% halfway through a round. How fast it is once that runs out was not tested.
- **Practice again only helped at the start:** 51 of 64 did more than 2% better with it in generation 1 (1.33 times in the middle). From generation 2 on, 1.00 to 1.01 times in the middle.

## Without practice

The same two runs with `practice=0` (seed 0): `20261223-185112-cheap-seed0-no-practice` and `20261223-190443-fast-seed0-no-practice`, about 13 minutes each. Fresh tests, 12 rounds each:

| | Best with practice | Best without | Other families with | Other families without |
|---|---|---|---|---|
| Cheap, cells per unit of energy | 392 | 437 | 387, 274, 223 | 299, 298, 282 |
| Fast, cells per 100 steps | 10.4 | 10.6 | 9.4, 8.3, 8.0 | 8.7, 8.1, 6.9 |

- **Breeding alone did as well,** in under a quarter of the time. One run of each, so the small differences mean little, but there is no sign that practice was worth it.
- **For the next skill:** breed without practice first, or find out why practice stops helping. The second would tell something about learning in the open world too.

## Three skills with a target, without practice

Turning to a target, finding food and eating a carcass: the three that practice had ruined. Code: `src/sporeling/targets.py`, called by `breeding.py`. One run each, seed 0, 40 generations, about 15 minutes each on the T500.

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh skill=turn practice=0 first_look=2
```

(also `skill=food` and `skill=carcass`)

**What is the same:** 64 spores, the best 16 live on with at most 4 from one family, 4 test rounds of 250 decisions, the same mutation, and a start from the best 60 of 512 random spores plus four of 869's kind.

**What differs:**

- Every spore has still water of its own, 48 x 48 cells, so nobody smells or eats another's target. A round for 64 takes about 4 seconds.
- All meet the same targets and luck within a round. The random spores are judged on 2 rounds instead of 1.
- Nothing is learnt within a life, and nothing pays for energy saved: it is topped up after every decision.

| Skill | Set out | Score that decides who breeds |
|---|---|---|
| **turn** | a carcass 6 cells off, keeping pace with the spore; it jumps every 50 decisions, to angles spread evenly round it | average cosine of the angle to it: 1 always facing, 0 for ignoring it |
| **food** | a food patch 9 to 13 cells off; a new one once the mouth is within 2.5 cells | patches reached, plus the share of the way covered to the current one |
| **carcass** | a carcass 6 to 9 cells off; a new one once half is eaten | energy eaten, plus 0.1 for each carcass come all the way to |

The share of the way counts the closest the mouth ever came, so a wobbling head earns nothing twice.

### Results

**64 fresh rounds** with different targets and luck (`runs/breeding/many_starts.py`, seed 950), mean and standard error. "Hidden" takes away the smell and sight of the target:

| | 869 | 869, hidden | Best bred | Best bred, hidden |
|---|---|---|---|---|
| Turn: average cosine | 0.026 +- 0.008 | -0.002 +- 0.007 | **0.767 +- 0.003** | 0.007 +- 0.003 |
| Food: patches a round | 0.33 +- 0.06 | 0.30 +- 0.07 | **3.38 +- 0.12** | 0.25 +- 0.06 |
| Carcass: energy a round | 0.17 +- 0.03 | 0.14 +- 0.02 | **1.22 +- 0.02** | 0.002 +- 0.001 |

- **All three can be bred, and the winners do sense and steer.** Hidden targets take away nearly all of it.
- **869 hardly uses the target at all.** It does about as well with food or carcass hidden, so what it reaches is mostly bumped into.
- The best turner is within 45 degrees of the target 82% of the time (25% by chance).

By generation (best / average of the parents / middle of all 64), scores the parents were chosen on:

| Generation | Turn | Food | Carcass |
|---|---|---|---|
| 1 | 0.14 / 0.06 / 0.00 | 0.85 / 0.41 / 0.08 | 0.31 / 0.12 / 0.01 |
| 5 | 0.37 / 0.19 / 0.09 | 2.13 / 0.71 / 0.32 | 0.58 / 0.26 / 0.07 |
| 10 | 0.40 / 0.28 / 0.15 | 2.06 / 1.11 / 0.45 | 0.60 / 0.29 / 0.10 |
| 20 | 0.59 / 0.40 / 0.25 | 2.81 / 1.82 / 0.74 | 1.15 / 0.54 / 0.14 |
| 30 | 0.68 / 0.55 / 0.41 | 3.33 / 1.89 / 0.67 | 1.37 / 0.86 / 0.52 |
| 40 | 0.76 / 0.58 / 0.50 | 4.47 / 2.34 / 0.72 | 1.65 / 0.76 / 0.18 |

The families left at the end, 12 fresh rounds that all of them met (`runs/breeding/compare_targets.py`, seed 900), target there and hidden:

| Skill | Families, best first |
|---|---|
| Turn | 1: 0.77 (0.00), 7: 0.65 (-0.04), 2: 0.63 (-0.06), 28: 0.35 (-0.01) |
| Food | 3: 3.33 (0.25), 21: 2.50 (0.00), 38: 1.25 (0.08), 39: 0.33 (0.08) |
| Carcass | 20: 1.15 (0.00), 10: 0.84 (0.32), 2: 0.52 (0.01), 0 (869's own): 0.36 (0.29) |

- **Most young are much worse than their parents** for food and carcass: the middle stays low while the best climbs. Mutation breaks these skills easily.
- **Living slowly is not a trick here.** With the wish to slow down cut out, every family scores within 0.25 patches or 0.05 in the other two.
- **What they look like:** the best food finder is small (radius 0.80, against 1.17 for 869) with 4 limb pieces, the best turner smaller still (0.71, 8 pieces), the best carcass eater larger (1.44) with only 3 pieces and a gut that is 54% for flesh, against 27% for 869.
- **The food finder of family 21 does not face the food** (within 45 degrees 23% of the time, as by chance) and still reaches 2.5 patches, against none when hidden. How it steers was not looked at.

### What failed first: turning, with a target that stayed put

Run `20261223-195147-turn-seed0-no-practice`. The best reached 0.78 and looked like a success, but with the target hidden the four families still scored 0.66 to 0.70. They swam backwards, 90 to 101 cells a round against
26 forwards for 869 (`backwards.py`, one round), and whatever a backwards swimmer leaves behind is soon in front of it. So the target now keeps pace with the spore, which leaves turning as the only way to score. The run above is the second one. **Test every skill with the target hidden.**

**To watch:** `watch/` in `20261223-205117-turn-...`, `20261223-200737-food-...` and `20261223-202239-carcass-...`: 869 and the two best families, one page each, same start.

## When to sprint and when to glide

Freddie's aim from the start: spores that know when to swim hard and when to save energy. Code: `src/sporeling/pacing.py`, called by `breeding.py` with `skill=pace`. Run on 23 December 2026, seed 0, without practice.

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh skill=pace practice=0 first_look=3 strangers=32 generations=24 tests=5 bred=<folders, commas between>
```

**The drill (second run):**

- Each spore is alone in still, dark water, 48 x 48 cells. **Its energy is never topped up.** Upkeep and strokes drain it, only eating refills it, and one that runs out collapses, which ends its round in practice.
- A round is 500 decisions, in four spells of 125. In each, one food patch appears after 1 to 50 decisions, at any angle, and is gone 75 decisions later. Two are near (6 to 9 cells) and two far (10 to 14).
- Once the mouth is within 2.5 cells there are 5 decisions to eat in. Food gives a quarter of its usual energy. Everyone starts with half a reserve and full stamina.
- **Score:** 1 for each meal reached, plus 0.25 times the share of the way covered to each patch. Pace is recorded, never scored.
- **Who starts:** the best 60 of 128 (the last 16 parents of six earlier runs, and 32 random spores), judged on 3 rounds, plus four of 869's kind. The best 16 breed, at most 4 from one family, on 5 test rounds.

### Results (run `20261223-220656-pace-seed0-no-practice`, 24 generations, 18 minutes)

Best / average of the parents / middle of all 64: generation 1 2.85 / 2.00 / 0.80, generation 10 4.12 / 2.50 / 0.98, generation 24 4.35 / 3.31 / 1.04. The most possible is 5.

**32 fresh rounds** that all of them met (`runs/breeding/compare_pace.py`, seed 970), mean and standard error, out of 4 meals:

| | Meals | Meals, smell hidden | Share of the round awake |
|---|---|---|---|
| Family 3 | **2.84 +- 0.16** | 0.00 | 0.90 |
| Family 12 | **2.62 +- 0.17** | 0.62 +- 0.12 | 0.98 |
| Family 2 | 2.03 +- 0.16 | 0.25 +- 0.09 | 0.98 |
| Family 7 | 1.84 +- 0.21 | 0.19 +- 0.08 | 0.77 |
| Best food finder from before | 1.78 +- 0.22 | 0.16 +- 0.08 | 0.66 |
| 869 | 0.44 +- 0.13 | 0.12 +- 0.07 | 0.80 |

Families 12, 3 and 2 all come from one family of the first run below, itself from the food finders, so they are relatives and not three separate finds.

**Family 12 sprints when on course and eases off when it is not.** Strokes per decision while there is food to reach, by the way it is moving (`pace_course.py`):

| | Towards the food | A little off | More off | Away from it |
|---|---|---|---|---|
| Family 12 | 0.164 | 0.117 | 0.083 | 0.069 |
| Family 3 | 0.167 | 0.163 | 0.151 | 0.139 |

- It swims tail first (forwards in 1% of strokes), so it beats fastest with food behind its head: 0.171 there against 0.071 with food ahead. With the smell hidden it is 0.123 and 0.124: no difference.
- **Changing pace is what makes it good.** With its wish to slow down held at one level all round it reaches 0.38 (never slow), 0.75, 0.34 and 0.03 meals (wish 0, 0.3, 0.6 and 0.9) instead of 2.62. Only four levels were tried.
  Holding it also stops it steering by pace, if it does, so this does not separate the two.
- **It does not glide when there is no food.** It uses as much energy per decision without food as with it (+2% +- 3). So the saving happens during the chase, not in the wait.
- Family 2 does a little of both: 9% +- 3 more energy with food to reach, and faster strokes when it is behind. Family 3 has the most meals at a nearly steady stroke; it covers 23% more ground with food there.

### The first run: a clearer sprint, but a poor drill

Run `20261223-213854-pace-seed0-no-practice`, 40 generations, 24 minutes. Five spells of 100 decisions, food gone after 40, far food 13 to 17 cells off, and the score was only the share of the way covered.

- **It failed as a drill.** The best reached 0.59 to 0.66 of 5 meals in fresh rounds, no more than the old food finder (0.59), and the scores went up and down with luck. Near misses paid nearly as well as meals, and far food was almost never reached.
- **But one family did what was hoped for.** Family 3 uses 31% +- 1 more energy per decision and beats 39% +- 2 faster once it smells food, within a few decisions, and slows again without. With the smell hidden: 0% and 1%. It only got 0.25 meals a round, so the change of pace was not yet useful.
- In the second run its descendants became much better at reaching food, and most of this waiting and sprinting was lost.

![Family 3 of the first run speeds up when food appears](images/2026-12-23-sprint-or-glide.svg)

**Limits:** one seed each, and the two runs differ in several ways at once. Food appears at random round a spore wherever it is, so searching in the gaps never pays here, as it might in the open world. Hidden food can still be tasted by a spore on top of it.

**Loopholes looked for:** score for near misses (found in the first run, now a quarter of a meal); passing the round without eating by living slowly (869-like and cheap swimmers can, but it earns no meals); and swimming backwards, which is real here but does not win by itself, as hidden food shows.

**To watch:** `watch/` in the second run: `869.html`, `family-12.html` and `family-3.html`, the same start and luck. In that round 869 gets no meals and the other two get three each.

## Body or brain?

Freddie asked whether body mutations did the heavy lifting. Tested on finding food, 23 December 2026, without practice: `evolve=brain` gives young an exact copy of their parent's body and gut, `evolve=body` an exact copy of
its brain (wiring, strengths, learning speed, random variation). A brain is not tied to a limb layout: the same small network looks at every piece in turn, so any brain runs in any body. The runs of one seed start from the same 64 spores.

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh skill=food practice=0 first_look=2 evolve=brain
```

All runs and tests: `runs/breeding/body_or_brain.sh`, `body_or_brain_tests.sh` and `body_or_brain.py`; results in `body-or-brain.log`.

**Patches a round in 16 fresh rounds** (seed 961), mean and standard error. The best of each run's 16 last parents was picked on 16 other rounds (seed 960):

| What mutated | Seed 0, 40 generations: best | all 16 parents | Seed 1, 20 generations: best | all 16 parents |
|---|---|---|---|---|
| Only the brain | **3.62 +- 0.18** | 1.88 +- 0.08 | **2.25 +- 0.27** | 0.98 +- 0.09 |
| Both | 3.56 +- 0.29 | 1.73 +- 0.06 | 2.06 +- 0.23 | 0.84 +- 0.07 |
| Only the body | 1.31 +- 0.18 | 0.68 +- 0.05 | 2.12 +- 0.18 | 1.25 +- 0.06 |
| Parents of generation 1 | 0.25 +- 0.11 | 0.06 +- 0.02 | 0.25 +- 0.11 | 0.13 +- 0.04 |

With the target hidden the best of every run reach 0 to 0.2.

- **Bodies were not needed:** in both seeds brains alone did as well as both together (+0.06 +- 0.25 and +0.19 +- 0.26 patches).
- **Whether bodies alone are enough differs by seed:** 2.3 +- 0.3 patches behind brains alone in seed 0, level in seed 1 (0.1 +- 0.35 behind). Two seeds cannot say which is usual. The errors cover luck between rounds, not between runs.
- The seeds also differ in length, but that is not the whole reason: at generation 20 of seed 0 the best breeding scores were already 3.77 (brain) and 2.14 (body); in seed 1 they were 2.93 and 2.49.

**Swaps**, 32 fresh rounds, in the runs where both mutated. Each last family's best spore and its founder in generation 1:

| Seed, family | Founder | Evolved body, founder's brain | Founder's body, evolved brain | Evolved |
|---|---|---|---|---|
| 0, 3 | 0.19 | 0.16 | 0.09 | 3.66 |
| 0, 21 | 0.00 | 0.00 | 0.00 | 2.38 |
| 0, 38 | 0.00 | 0.09 | 0.00 | 1.44 |
| 0, 39 | 0.06 | 0.00 | 0.00 | 0.56 |
| 1, 25 | 0.06 | 0.97 | 0.56 | 2.16 |
| 1, 0 | 0.31 | 0.19 | 1.12 | 1.03 |
| 1, 56 | 0.03 | 0.00 | 0.16 | 1.00 |
| 1, 51 | 0.12 | 0.00 | 0.00 | 0.34 |

Standard errors are 0.17 or less.

- **Where both evolve they mostly come to depend on each other:** in six of eight families neither half keeps more than a sixth of the skill. So the skill cannot be split into a body share and a brain share.
- **Not always:** the brain of family 0 (seed 1) does as well in its founder's body. Across families nearly every swap reaches under 0.6, but the body of 25 with the brain of 51 reaches 2.00.

**Limits:** two seeds, one skill. Selection still picked between families with different bodies and brains in every run; only mutation was held. Energy was topped up, so a cheaper body earned nothing. Swimming fast or cheaply, where bodies changed most, was not tested.

## Limits

- One run each, one seed. Mutation, prices and rounds of practice were not tuned.
- Nothing pays the swimmers for seeing, eating or steering, so they may be helpless in the open world. Not tried, nor for the three skills with a target.
- Bodies and brains both mutate. How much each contributed was only tested for finding food, see "Body or brain?".
