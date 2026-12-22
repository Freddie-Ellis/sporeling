# Development log

How the world came to be the way it is: what we saw, why it was a problem, what changed, and what happened next. Oldest first, so
it can be turned into a write-up later. Findings with their full figures are in [site-notes.md](site-notes.md), the rules as they
stand in [laws.md](laws.md), and the state of the work in [handoff.md](handoff.md).

**How far to trust each line**

- *Measured*: a log, result file or dated note in the repo gives the number. Many are one seed, and say so.
- *Seen*: noticed by watching the live world, not counted.
- *Remembered*: from the project chat, with nothing saved to check it against.
- Saved rounds from before 22 December, 13:00 were deleted, so their figures now rest on the notes made at the time.
  `runs/` is not in git, so the numbers that matter are copied here.

**The aim:** many kinds of spore living side by side, with strategies nobody planned. A spore's only reward is its own energy.

## The thread running through it

1. Each time, evolution found the cheapest way to live that the rules allowed, and it was usually duller than hoped: shrinking,
   brawling, sitting on food, and then drifting.
2. Most of these were faults in the rules, not in the spores. Several were spotted by eye before any statistic showed them.
3. So the work moved from better brains to a better world, and to a test for every new rule (see "Ingredients, not strategies").

## 21 December 2026

### A world too kind, and water that blew up

- **Saw:** every spore filled its reserve and stayed full. Separately, crowds of swimmers made the water explode.
- **Problem:** nothing a full spore did changed its reward, so there was nothing to learn. The explosion came from working out drag
  before the water's streaming step and applying it after, which fed the finest ripples.
- **Changed:** eating now depends on the food around, and drag is worked out from the streamed water.
- **Next:** crowds stayed stable for the 2,900 to 3,800 steps tried. Learning did not help yet: slow learning made no clear difference and
  fast learning was worse, in all three seeds. *Measured.* The learning rate was made heritable, so selection could decide.

### First evolution: thrift, not skill

- **Saw:** 150 spores grew to about 290, starved down to 34, then recovered to 400. Trunks shrank almost to the smallest allowed.
  *Measured, one run.*
- **Problem:** what was selected looked like spending less, not finding more food.
- **Changed:** carcasses, spikes, jaws and armour went in, so there was more than one way to live.
- **Next:** the first world with weapons died out completely by step 136,000. *Measured, seed 1.*

### Swimmers that could not beat the current

- **Saw:** food dots stayed put when a spore swam through them, and everything drifted. *Seen* first, then measured: full effort gave 0.015
  cells a step against a current of 0.02, and a passing spore cleared only 23% of its path.
- **Changed:** stronger strokes, half the current, and grazing with the whole body.
- **Next:** over ten rounds jaws and bodies grew, but brains shrank to 0.5 hidden neurons and learning was selected against.
  *Measured, one lineage.*

### A richer world, and brains that grew

- **Problem:** the world seemed too simple to repay a brain, and about half of all matter lay uneaten.
- **Changed, all at once:** growth, muscle and tiredness, wounds, grabbing, carrying food, rocks, moving light, and noses and eyes that evolve.
- **Next:** hidden neurons rose from 4.6 to 7.8 in the first round. *Measured, one round.* So much changed together that we cannot
  say which change did it. Armour also rose to 0.87 of a possible 0.9, which looked like armoured brawling taking over.

### Following the sun

- **Saw:** spores bunched up and followed the strong patches of light. *Seen*, then measured: crowding was 9.7 times that of an even spread.
- **Problem:** everyone competed in the same few places, and variety collapsed. The last 200 births of a round came from one or two founders.
- **Changed:** weak daylight everywhere and wider, softer spots. The world was also split into four walled regions, so different
  lines could survive apart.
- **Next:** crowding fell to 1.6. *Measured, seed 1.* Whether the walls kept variety was never tested, as that comparison was stopped.

### Fixing the silly rules

- **Saw:** a review found rules that made no sense. A starving spore with a scratch was counted as killed, the dead took their energy with
  them, and spores could see through rock.
- **Changed:** only deep wounds kill, carcasses keep energy, bigger bodies store more, spikes and sprinting cost more, loads add drag,
  rock blocks sight, and learnt habits fade towards instinct.
- **Next:** deaths counted as killed fell from 88% to 41%, and old age became the main cause at 55%. *Measured, seed 0.* Earlier
  claims of "90% killed" had to be withdrawn.
- **Didn't work:** the dead still gave only about 1% of the energy eaten, and variety was no better.

### Out with the walls: one smaller, organic world

- **Saw:** the world felt crowded, and spores ate nearly all the time. *Seen*, then measured: 61% to 64% of their time.
- **Changed:** the four regions became one open world with shallows and deeps, calm and fast water, at most 120 spores, and
  rich patches with poor water between. Patches are stripped quickly, so there is something to compete for and a reason to hide food.
- **Next:** time spent eating fell to 6% with the world still full. *Measured, seed 1, 4,000 decisions.*
- **Didn't work:** simply cutting food, tried first. Survivors sat on patches and ate 67% of the time while the rest starved.

### Bodies without named parts

- **Saw:** bodies had six slots for appendages, each somewhere between a paddle and a spike, so evolution could only adjust our design.
- **Changed:** genes now grow up to 12 jointed pieces, each with its own length, width and mix of muscle, hard tissue and fat. Nothing is
  labelled fin or weapon; its shape decides what it is good for. A jet was built but left switched off.
- **Didn't work, first:** the first trial filled with values that were not numbers (NaN) and every spore was lost, in both seeds. The code now limits
  how hard many points can grip the same water, which is noted there as a cause of blow-ups.
- **Didn't work, second:** then they starved. After 6,000 decisions 50 and 54 were alive (seeds 1 and 2), against 88 and 120 with the old bodies.
  Cheaper tissue helped: 88 and 69, and 90 in seed 2 with a more generous setting still. *Measured.*
- **Decision:** Freddie chose to let them starve and adapt, not to make life easier.
- **Next:** evolved spores got about no better than with the old bodies. *Measured, seeds 1 and 2.* That was an early sign of the drifting below.

## 22 December 2026

### A clustered brain

- **Problem:** one hidden layer seemed too simple, and it was never told where its body parts were. That matters once bodies can grow new ones.
- **Changed:** small shared networks for eyes, noses and limbs feed a core of clusters that evolution can copy or drop. These drive separate
  clusters for actions.
- **Next:** in toy tests of an earlier version it was about level on a fixed body, but far better just after the body gained new eyes and limbs (0.54
  against 0.21 on a sight task, five seeds). *Measured, toy tests only.* It has not been shown to help in the real world.
- **Didn't work:** letting the core pick out one eye at a time was slower and no better. A replacement learning method (SAC) was considered and
  turned down: its store of past experience is too big for hundreds of small brains with short lives (*remembered*).

### A 40-second test

- **Problem:** every rule change needed a long trial, which was slow and overloaded the laptop.
- **Found:** the slow part was compiling the code, mostly births, and not the water.
- **Changed:** a quick test runs four small worlds from saved spores in about 40 seconds. It catches breakage and shifts in behaviour, but
  cannot show evolution.
- **Didn't work:** simpler water. It saved 7 to 10 seconds, but spores ate about 4 to 6 times as often in it, so the full water stayed.
  *Measured, four worlds.*

### Hunting that works, hunters that don't last

- **Saw:** hunting never paid. An ordinary jaw needed 707 unbroken decisions to kill, while a typical bout lasted 2. *Measured.*
- **Changed:** bites wound more deeply, hold on, slow the victim and make it smell of blood. Carcasses stay where they fall and feed more. A gene
  sets diet anywhere from plants to meat.
- **Next:** a kill now takes 36 decisions, and a staged hunt works from bite to meal.
- **Didn't work:** in the full-size world at most 2 of about 14 hand-built hunters were left after 1,800 decisions (seeds 1 and 2). Grazers
  fill the world and hunters rarely meet prey. The rules went in anyway, with this left open.

### Housekeeping

- `runs/` had filled with about 1,450 copied source files, because nothing was in git (the count is *remembered*). The project was committed, the copies and old
  rounds were deleted, and git became the only history. The cost is that older figures can no longer be checked against their data.
- The parts of the brain became typed classes. Behaviour matched the old code bit for bit in the checks made.

### The world that learnt to drift

- **Saw:** Freddie watched the live world and saw spores stop using their limbs, drift into food, and rest when there was none. Some with
  very long limbs were extremely fast, but were worn out and had to rest after every burst. *Seen.*
- **The saved run agrees, and goes further: they mostly lost their limbs.** One run, seed 0, ten rounds, each founded by the longest-lived of the last.
  Figures are averages over the first or last tenth of a round. *Measured* from its `stats.csv` files. Freddie ended it during round 10.

  | Round | Pieces per body, start to end | Total limb length in cells, start to end | Awake, whole round |
  |---|---|---|---|
  | 1 (died out) | 6.5 to 4.3 | 7.1 to 4.5 | 35% |
  | 3 | 3.9 to 0.04 | 4.4 to 0.04 | 42% |
  | 5 | 0.88 to 0.23 | 0.38 to 0.09 | 45% |
  | 7 | 0.16 to 1.9 | 0.06 to 0.83 | 47% |
  | 9 | 1.5 to 0.33 | 0.66 to 0.13 | 45% |
  | 10 (stopped early) | 0.06 to 0.46 | 0.02 to 0.20 | 47% |

  Limbs came back at times, as in round 7, but stayed short. In rounds 1 to 9 about 74% of deaths were starvation, and in every round only
  about 1% of energy came from the dead.
- **Why it was a problem:** drifting was the sensible choice, so there was nothing to learn about moving, searching or hunting. The reasons suspected:
  - **Moving cost too much.** Stroke cost shot up with length and joints. One flat-out stroke took 1.7% of a full reserve for a pair
    of short limbs, and 795% for a pair with three long pieces in a row. *Remembered:* reported in the project chat; the script is
    `runs/drifting/limbs.py`, but its output was not saved.
  - **Resting was nearly free.** A resting spore paid 5% of its normal upkeep and still absorbed food that passed.
  - **Moving was punished twice,** in energy and then in tiredness.
  - **Too much food floated by,** so waiting worked. The scent of food may also have been too weak to follow. Not settled when this was written.
  - **Resting spores were too safe,** so nobody gained by hunting the drifters.
- **What Freddie asked for:** cheaper movement, less drifting food, a check of the scent, and more reason to attack resting spores. The tiredness
  rule was to become stamina: a small, fast store that strokes use first, refilled from slow energy.
- **Outcome: open.** This is being changed now. The work on making swimming and hunting beat drifting will add its own entry.

### Ingredients, not strategies

- **Saw:** stamina is the kind of system Freddie hoped spores would discover for themselves. They cannot, because they can only combine
  what the rules already contain.
- **Principle:** add ingredients with real trade-offs, not finished strategies. Ask of every new rule: does it give them something
  to use in ways we have not planned, or does it hand them the answer?
- **Example:** no gene for "ambusher". If muscle holds fast energy and fat holds slow energy, then ambushers, long-distance
  swimmers and mixtures could each evolve from bodies that already vary. Whether they do is not known yet.

### Moving pays, resting does not

This finishes "The world that learnt to drift". Measured figures are from the scripts named, in `runs/drifting/`.

- **Saw:** in the drifting run, resting was the better job. In six late moments of it (seed 0, 300 decisions each, `budget.py`), awake spores with limbs
  gained 0.07 to 0.17 energy per 1,000 steps from plants, but lost 0.002 to 0.05 overall. Resting ones gained 0.015 to 0.043 overall, just by lying in food that
  passed. *Measured.* Only 0.5% to 1.3% of the energy eaten in a round came from the dead (`rounds.py`).
- **Scent was not broken, but drowned out.** Around a lone patch in still water it points straight at the food, and a nose picks it up from about 30 cells
  (`scent.py`). In three moments of the saved run about half of all food was adrift in the dark, so everything smelt of food: the signal fell to 0.28 out of 1, and
  pointed only roughly at the nearest thick patch (0.47 to 0.58, where 1 is straight). It does reach the brain, but blocking it changed steering by
  only 0.01 to 0.04 out of 1, as spores without limbs have little to steer. *Measured.*
- **Changed, cheaper strokes:** 40% of the old cost. That alone did not save long limbs: a gentle stroke of three long pieces in a row still took 31% of
  a reserve, and a flat-out one 318%. So past a certain arm the beat now slows in proportion: 9% and 90%. One long piece costs 0.4% and 4.8%. *Measured,* `limbs.py`.
- **Changed, stamina (Freddie's idea)** in place of tiredness: strokes draw on a small fast store that energy refills all the time. Muscle holds
  the fast store and fat the slow one, so sprinters and cruisers could evolve from tissues that already vary, with no gene for either.
- **Changed, resting:** it had cost 5% of normal upkeep and was the quickest cure for tiredness. Now it costs full upkeep, kills in half the time,
  and gives a spore away: it smells like a carcass, and wounds go three times as deep. Spores only rest once both stores are empty.
- **Changed, food:** what drifts into the dark dissolves faster. Without spores (seed 0, `adrift.py`), food in the dark fell from 0.037 to 0.007 per cell,
  and from 55% to 25% of all food.
- **Didn't work, first:** a limit that slowed long limbs sooner (2.5 cells instead of 4). Limbs of several long pieces then swam slower than a single one.
- **Didn't work, second:** all of this with meals as they were. Of 30 random spores in each of four small worlds, 6, 8, 0 and 2 were left after 2,500 decisions.
  With meals worth half as much again, 44, 11, 2 and 17 after 2,000, with births in all four. Double meals nearly filled three of the four
  worlds, so the middle setting went in. *Measured, quick test, four seeds each.*
- **Next:** in the quick test 6.0 spores were killed per world, against 1.5 under the old rules, and the dead gave 2.3% of the energy, against 0.3%. These spores had
  evolved under the old rules, so many starved. *Measured, four seeds.* Whether swimming and hunting now evolve is open until a full world has run.

### Ten ingredients in one afternoon

- **Saw:** the rules held strategies instead of parts for them. Eating, resting, splitting in half, carrying and grabbing were each done in one fixed way.
- **Problem:** spores can only combine what the rules contain, so much of what Freddie hoped to see was impossible. The design is in
  [ingredients.md](ingredients.md).
- **Changed first, once for all ten:** eyes now report what they see, not conclusions such as "kin" or "resting". Carrying, giving energy, grabbing and teeth that hold
  were removed. The brain got 12 other actions instead of 8. Older spores no longer fit.
- **How it was tested:** each rule was switched on after the ones before it, in one quick test: 4 seeds, 1,500 decisions, the same saved worlds. *Measured,*
  `runs/ingredients/quick-*.log`. Those spores evolved **without** the new rules, so this shows what breaks, not what evolves.

| Switched on, one after another | Alive at the end, of 60 | Births | Killed | Starved |
|---|---|---|---|---|
| None | 60.0 | 59.2 | 12.2 | 34.8 |
| Food with the flow | 46.5 | 55.8 | 14.0 | 43.0 |
| Child share | 51.2 | 84.5 | 22.5 | 58.5 |
| Sticky surfaces | 52.5 | 102.8 | 38.0 | 60.2 |
| Two foods, gentler | 53.8 | 99.0 | 30.5 | 62.8 |
| Chemicals | 42.2 | 87.5 | 32.2 | 61.0 |
| Seasons, milder | 35.2 | 72.2 | 20.2 | 64.8 |
| Slowing down | 30.5 | 64.5 | 26.8 | 55.2 |
| Mixing genes | 30.2 | 67.2 | 31.0 | 54.0 |
| Building | 34.5 | 63.5 | 26.0 | 51.0 |
| Solid limbs | 39.0 | 62.5 | 16.0 | 55.5 |

- **Read it with care:** seeds differ a lot (one of the four worlds died out from "slowing down" on), and most steps are smaller than that difference.
- **Didn't work, two foods as first set:** when all leftovers became waste, matter piled up where light food could not use it, and 25.0 of 60 were left. Now
  half becomes waste, and waste turns back four times as fast.
- **Didn't work, a hard winter:** half the light gone in midwinter, on top of the harsh food settings, left 15.0. It is now 30%. The two were not tested apart.
- **Didn't help:** meals worth a sixth more (49.0 alive against 53.8), so `energy_per_food` stayed.
- **Cost:** solid limbs took the run from 32 to 36 s. One run each.
- **Starting from nothing was fragile:** in small worlds of 30 random spores (4 seeds, 3,000 decisions), 1 of 4 died out with all ten rules on. Dropping seasons left 3.0 alive
  on average against 18.0, dropping "slowing down" 17.0, a stronger trickle 17.8 and meals half as big again 19.0, so none of them was the cause. *Measured,* `quick-r*.log`.
- **Changed, matter:** it now also sits in waste, dark food and buildings, so there is half as much again (`matter` 0.18). That left 50.2 alive, with no world dead. In a
  second, longer try of 4,000 decisions at least one of four still died out.
- **A birth destroyed momentum:** a child used to appear at rest while its parent lost mass. It now starts at its parent's speed, and the momentum test passes.

### Who founds the next world

- **Saw:** the longest-lived founded every new world.
- **Problem:** that shuts out families that live fast and die young, and lets one family fill the next world.
- **Changed:** Freddie asked for a mix, diverse as well as mutations of the best. Now 40% are mutated from spores alive at the end, 20% from the longest-lived, 20% are
  copies of the most different ones, and 20% are new random spores. No family may supply more than a quarter.
- **Next:** open. Checked in tests only when this was written. A live world was started from new random spores on 22 December, about 17:00.

## Adding an entry

Add it under the day's date when a change to the world is finished, including one that failed or was dropped. Keep it to a few lines:

```
### Short name for the step
- **Saw:** what happened, and whether it was measured (seed, run) or seen by eye
- **Problem:** why it mattered
- **Changed:** what was done
- **Next:** what happened afterwards, or "open"
- **Didn't work:** anything tried and dropped
```

Do not rewrite old entries when the story moves on; add a new one. This file may become public, so leave out personal details.
