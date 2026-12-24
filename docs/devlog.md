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

### The picture froze when zooming in
- **Saw:** the live page stopped drawing as soon as the view was close to a dead body. The world itself kept running.
- **Problem:** limbs gained sponge and glue that day, and the page did not pass those two on when drawing the dead. The error ended the drawing for good.
- **Changed:** dead bodies carry both values. *Checked on the live page:* 60 zooms over 20 places, 269 dead bodies drawn close up, no errors.
- **Next:** a running world keeps the page it started with, so it was stopped at about step 64,000 (seed 0) and a new one founded from its last snapshot. Only 2 families were
  left by then, so the cap of a quarter each gave 30 founders from the old world and 30 new random ones, and none counted as "most different".

### Why is it lying still?
- **Saw:** spores stopping in the middle of fights, and no way to tell why. *Seen* by eye.
- **Problem:** the page showed stamina as "Tiredness", which runs backwards, called a collapse "resting", and mentioned slowing down by choice only among a spore's wishes.
  Diet, lost limbs, the share a child gets and what glue holds were not shown at all.
- **Changed:** page only, no rule. The spore card has energy and stamina side by side at the top and says why a spore is still: collapsed, slowing down by choice, low on stamina,
  held by glue, or hardly trying. The rest is grouped in tabs, with "Habits" for the newer things. An error in one frame no longer ends the drawing for good.
- **Next:** a running world keeps its old page, so this shows from the next start of the live world.

### Two worlds died when one light went out
- **Saw:** worlds 1 and 2 of the live run (seed 0, `20261222-170304-seed0`) both ended "by step 112,000". That is only when the check runs, every 8,000 steps: the last spores died
  at about step 111,800 and 106,000.
- **Cause:** most spores lived in one crowd fed by one sunlit spot, and that spot went out. *Measured* by replaying the spots from the saved worlds, which gives the next snapshot
  exactly (`runs/ingredients/spots.py`): in world 1 it went out at step 100,584 (69 of 120 spores were within 30 cells of it at step 96,000), in world 2 at step 88,160 (48 of 58
  at step 88,000). Food eaten then fell by about 99% within 2,000 steps, and births stopped. There was plenty of food at the other spots, but the replacement lit up 54 and 77
  cells from where the nearest spore had been.
- **Not the cause:** the season (midsummer was at step 96,000), lost matter (the total stays 7,373) or matter locked in buildings (about 0.5% in world 2).
- **Next:** open, no rule changed. Idea, untested: let a spot fade over about 10,000 steps while its replacement brightens within about 30 cells.

### Swimming against the current
- **Saw:** at the start of world 4, spore 54 began near drifting food and a patch of light, clearly tried to swim against the current to stay with the light, could not, and ran
  out of energy. *Seen* by eye by Freddie, not measured.
- **Looked up afterwards:** world 4 (run `20261222-170304-seed0`, round 4) was worked out again on the CPU from its first saved moment. That is close to what happened, not exact: at
  step 8,000, 105 of the 119 spores alive in the real run were alive in both. *Measured there:* for its first 2,000 steps the water around spore 54 moved at 1.1 to 1.7 cells per 100
  steps, and it swam through the water at 0.1 to 1.2. Its energy was gone by step 2,000. In both versions it was still alive with almost none at step 8,000; in the real run it was dead by 16,000.
- **Are currents too strong?** At the start of a world, yes for most: over the first 8,000 steps an awake spore was slower than the water around it 65% of the time (swimming 0.31 in the
  middle, water 0.49). Later the water is much calmer. Every new world starts with fast water that dies down: in all five worlds of this run the middle speed was 1.0 to 1.1 at step 0,
  0.30 to 0.46 at step 8,000 and, in the four that got that far, 0.14 to 0.20 at step 40,000. *Measured* from the saved moments, one seed per world.
- **Next:** open, no rule changed. The stirring starts at full strength but its push does not keep the water at that speed. So founders meet currents that no later spore does.
  Either start the water calm, or push hard enough to hold the speed. `TODO:` Freddie to choose.
- Scripts: `runs/flow-view/` (`track.py`, `an.py`, `calm.py`).

### The flow drawn as aerodynamics
- **Saw:** the water was shown as "Swirl" or a plain blue haze. Freddie asked for speed contours and streamlines.
- **Changed:** page only, no rule. "Flow speed" is now the first view: filled contours in ten even steps of one blue, with a colour bar in cells per 100 steps (the unit on the spore
  card), and evenly spaced streamlines with arrowheads, drawn across the world's edges and around rock. Food and the edges of the sunlight are drawn on top. Swirl stays, with streamlines.
- **The colour bar** ends at 0.25, 0.5, 1, 2, 4 or 8 and only changes when the flow has clearly outgrown it, because the water at the start of a world is several times faster than later.
- **Data:** the flow is now sent as a share of each moment's fastest flow, so slow water keeps its detail and fast water is no longer cut off. The old speed layer is no longer sent, so a
  frame is about 10 KB smaller.
- **Didn't work:** the first version was jagged close up and scribbled where the water stands still. Lines are now curves, and stop at a sharp turn or once round an eddy.
- **Next:** a running world keeps its old page, so this shows from the next start of the live world.

### The first good swimmer: spore 53 of world 7
![Spore 53 with the trail of its journey](images/2026-12-22-world7-spore53.png)

- **Saw:** a spore that travelled far, had young and died. *Watched* on 22 December, about 17:49, in world 7 of the live run (seed 0, `20261222-170304-seed0`).
- **What it was:** one of the 12 new random founders, so it had no parents. *Measured* from the saves: a trunk 1.8 times longer than wide and two slim limbs of three pieces each,
  73% muscle, both on one nerve, so they beat together. They grow beside the nose, and it swims tail first with the limbs trailing. Its brain had 6 core neurons.
- **How fast:** 4.9 cells per 100 steps through the water. The median of the others was 0.36 and the next best 2.1. *Measured* by continuing the world's first save on the CPU for
  2,880 steps. That is not an exact replay, and it is one run.
- **Born, not learned:** with learning switched off and the same start, it swam at 4.6 (3,480 steps, one run). Its connections had hardly changed by step 8,000.
- **Not heading for food:** in both runs it left the lit patch it started beside, 7 cells away, and ended about 35 cells from the nearest one.
- **The end:** two young, 138 and 141, born at steps 4,512 and 4,624. At step 8,000 all three had collapsed without energy, 53 unwounded. By step 16,000 all three were dead, almost certainly
  starved. Its genes were among the 32 longest-lived until step 24,000 but were pushed out by 32,000, so they will not found the next world. They are kept in `runs/notable/`.
- **Didn't work:** fast swimming alone. It spent its energy crossing dark, empty water.
- **Next:** open. The figures come from `runs/ingredients/notable.py`.

### Brains without a core
- **Saw:** Freddie noticed brains nearing 0 neurons, with senses going straight to actions.
- **True, and sudden:** in the live run (`20261222-170304-seed0`) core neurons averaged 5.5 at the start of world 1 and 1.2 to 4.0 at the start of worlds 2 to 7. They reached 0 in
  every world, by a quarter to halfway through. *Measured.* What stays is about 1,080 connections and the small shared networks for eyes, noses, pieces and actions, which the Brain tab does not draw.
- **One family:** in the run before (`20261222-165451-seed0`), 681 of the 684 spores born without core neurons descend from one founder, spore 18. Lines without them had about twice as many
  children each. Whether that is because of the missing core or of something else they inherited is unknown.
- **Not the cause:** energy (spores without a core have as many connections or more) or lopsided mutation (-0.003 neurons per birth over 5,666 births). In the ten worlds of
  `20261222-133004-seed0`, under the older rules, neurons rose from 9 to between 15 and 20.
- **A one-way door:** by the mutation rules, a line that has lost its last core neuron can never grow one again.
- **Next:** put off by Freddie; both ideas are in [future.md](future.md). The live run was ended on 22 December, about 18:13, in world 11. Scripts: `runs/brain-review/shrinking*.py`.

### A look back over ten worlds
![Six spores from the run, at one scale](images/2026-12-22-ten-worlds-spores.png)

The live run `20261222-170304-seed0`, worlds 1 to 10 and part of 11, read from its saves without running anything on. One run, so one history. Spore numbers are the page's. *Measured*
unless it says otherwise; scripts in `runs/finds/`.

- **Nearly everyone descends from one spore: number 71 of world 1.** Its family was a loser there: 1% of the births, and gone by step 40,000, when family 8 held the whole world. But 71 lived
  long enough to be remembered, and got 12 of the 60 founder places in world 2. From world 3 on its line had 97% of all births (4,149 of 4,267). Traced by matching inborn
  connections: a founder shares about 88% of them exactly with the spore it came from, and none with strangers. Followed through the parent that divides, so genes mixed in by glue are not counted.
- **New random founders never last.** In worlds 3 to 11, 120 of them had 118 births between them, and none of their families was alive in any save from step 40,000 on. Within a world, one family
  was left at the end of all ten. The cap of a quarter per family starts afresh in every world, so it does not see that all the families are the same line.
- **All ten worlds died the same way:** a spot of light went out under the crowd. The fatal spots held 43% to 100% of the living at the save before, over 70% in eight of the ten, and the last spore died about 10,000 to
  30,000 steps later.

  | World | Spot goes out at step | Spores on it, of those alive | Last spore dead by |
  |---|---|---|---|
  | 1 | 100,584 | 69 of 120 | 111,800 |
  | 2 | 88,160 | 48 of 58 | 106,000 |
  | 3 | 146,344 | 21 of 22 | 156,000 |
  | 4 | 68,136 | 57 of 62 | 88,600 |
  | 5 | 40,928 | 49 of 54 | 57,400 |
  | 6 | 39,552 | 54 of 74 | 55,800 |
  | 7 | 74,616, after two others | 40 of 93 | 104,200 |
  | 8 | 56,272 | 27 of 27 | 68,200 |
  | 9 | 61,984 | 64 of 71 | 82,200 |
  | 10 | 46,072 | 35 of 39 | 57,600 |

  Counts are from the save before, up to 8,000 steps earlier. That the light is the cause is an inference from the timing and from food eaten, which fell with it.
- **World 3 came back from a single spore.** Number 891 was the only one alive from step 132,400 to 133,800. It then had 892, which had 893, and by step 146,800 there were 39, all from 891. Then their light
  went out too. It was the longest world.
- **Most young, and nothing to show for it:** spore 43 of world 2, a small random newcomer with four short limb pieces, had 33 young by step 25,240, the most of the run. Only 3 of them bred, and its family was
  gone by step 48,000. Of the 26 a save caught, the middle one was 12% of full size when first seen, and 14 were out of energy. Compare spore 80 of world 9: 17 young, and every spore alive there at step 64,000 came from it.
- **Nobody lived on meat.** The dead gave about 2% to 3% of the energy eaten in every world. Spores with mostly meat-eating guts still lived on plants: spore 625 of world 2, 60% meat gut, had 4 young and ate 80 units
  of plants. How much meat one spore ate is not saved, so this rests on world totals and on plants eaten.
- **Bodies are getting longer, perhaps by chance.** The line's founders had trunks 1.1 to 1.2 times longer than wide in worlds 2 to 7, then 1.45, 1.56, 1.73 and 1.88 in worlds 8 to 11. It is one line, so this
  may be drift. Whether it helps them swim was not checked.
- **Next:** open, no rule changed. Two ideas, untested: count a line across worlds when capping families, and let spots fade slowly instead of going out.

### Starving beside the dead
- **Saw:** Freddie noticed spores starving among carcasses without eating them. *Seen* by eye, then measured in every save after the first of all 11 worlds of `20261222-170304-seed0`,
  with that run's own rules, without running anything on (`runs/finds/hungry*.py`). A starving spore here is one that has collapsed or has under 10% energy.
- **It is common, and there was enough to eat:** 1,367 starving spores had a carcass worth at least a quarter of their reserve, enough to wake, within 4 cells of the mouth. 983 had already collapsed.
  A carcass keeps almost no leftover energy when its owner starved (about 2% of its value), but the body itself is worth eating.
- **What stopped them:** eating the dead needs no bite, only the mouth over the carcass. In 51% the mouth was not on it, in 24% it was but fed too slowly, 16% had a gut that gets under 15% from flesh, and 9% were
  eating fast enough. Collapsed spores cannot move and eat at 15% speed; with the mouth on the richest spot, about 80% of them would have woken in time (an estimate that ignores rot).
- **Finding it is hard:** eyes see spores, not carcasses. Collapsed spores smell the same as the dead, and gave off about 44% of all flesh smell. The smell pointed only roughly at the carcass (0.54 in the
  middle, where 1 is straight). Taking the flesh smell away hardly changed what the limbs of hungry spores did (0.007, where a usual effort is 0.48), so brains barely use it.
- **Next:** open, no rule changed. Idea, untested: let the bite a spore already chooses also tear at a carcass, reaching about 3 cells and eating faster. 68% of those 1,367 had a quarter of a reserve within 3 cells,
  against 20% within 1.5.

### Light that no longer decides everything
- **Saw:** all ten worlds died when one spot of light went out ("A look back over ten worlds"). Freddie suggested making the spots much weaker.
- **Changed:** 20 spots of size 6 at half brightness instead of 10 of size 8 at full, plus a dim background, brightest in the shallows and none in the deeps. The total is about the
  same (mean light 0.10 both ways, worked out from 12 random landscapes). A spot no longer goes out at once: it fades over 10,000 steps while a new one brightens two of its sizes
  further on, the way it was drifting. Dark food gives half as much energy again and gets more of the waste, and carcasses rot half as fast.
- **Before and after** (`runs/lights/compare.py`, full size, evolved founders of world 10, 5,000 decisions, seeds 0 and 1). *Measured*, before the carcass bite and the changes to dark food and carcasses:

  | | Before | After |
  |---|---|---|
  | Light food grown by the strongest spot | 25%, 27% | 5%, 5% |
  | Light food eaten at the busiest spot | 36%, 47% | 21%, 15% |
  | Alive at the end | 120, 16 | 64, 24 |
  | Energy eaten in all | 321, 412 | 208, 175 |
  | Energy gained per 1,000 steps, faster and slower half | +0.066 and +0.015, +0.049 and -0.001 | +0.033 and +0.001, +0.020 and -0.011 |

- **Staying still does not pay:** slower spores gained about nothing. Switching off the limbs of every second spore cost them most of their gain in seed 0 (+0.001 against +0.029, 27 each); in seed 1 too few were left.
- **Hand-over:** in two worlds, 24 spores were near 5 spots that began to fade; 75% were alive 10,000 steps later, and 83% of those were still eating. Near steady spots it was 55% and 86%. Few had
  moved to the new spot (6%), so they lived on other food. A small sample (`runs/lights/handover.py`).
- **A harder world:** the same light spread thinner feeds fewer spores. From random spores (`quick.py`, 4 worlds, 1,500 decisions) 12 of 30 were left on average (30, 11, 6, 2), against 18 (36, 12, 23, 0) with the old light.
- **Didn't work:** dark food and carcasses still matter little: 2% to 3% and 1% to 2% of the energy eaten, with their settings raised.
- **Next:** watch the live world. If worlds die out early, raise `sun_light` or `daylight`.

### A family limit that remembers
- **Problem:** the limit of a quarter per family started afresh in each world, so one line got 97% of the births.
- **Changed:** a family is now a line of descent that keeps its number from world to world, saved with the founders and in `births.csv`. Half of the places the limit leaves empty go to the most different spores of
  other families, the rest to new random ones.
- **Checked:** in a test where one line holds 17 of the 20 living in each of four worlds in a row, it gets 5 of 20 places every time. Not yet seen over evolved worlds.
- **Next:** founders saved before this do not load, so the next live world starts from random spores.

### A bite that tears at the dead
- **Problem:** "Starving beside the dead": food was near, but the mouth was not on it or fed too slowly.
- **Changed:** a chosen bite also takes carcass from a wedge reaching 3 cells in front of the mouth. It costs what a bite costs, the gut still counts, and a collapsed spore cannot do it.
- **Checked:** one hungry spore with a carcass almost 3 cells ahead gets it by biting and next to nothing otherwise, and no matter is made or lost. In the quick test above, the dead still gave only 0.7% of the energy
  eaten; those were random spores, which have had no time to evolve it.
- **Next:** open. See whether scavengers appear in the live world.
- **Page:** the card says "Tearing at a carcass", and "Hurt by thick scent" instead of "Under attack" when nobody is attacking. Clicking a dead body selects it; before, only living spores could be clicked.

### Water that starts calm
- **Saw:** the water seemed to move far more than the spores. *Seen* by eye by Freddie, then *measured* on worlds 1 to 3 of run `20261222-190821-seed0` (12 saved moments, played on for 480 steps each on the CPU).
  Middle values, in cells per 100 steps:
  - Step 0: water 1.05 to 1.10, spores' net swimming 0.14 to 0.30. Step 8,000: 0.34 to 0.37 and 0.19 to 0.43. From step 40,000: 0.11 to 0.19 and 0.16 to 0.57.
  - In settled worlds with about 120 spores, strokes put 3 to 35 times more power into the water than the stirring. Spores wobble much faster than they travel.
- **Problem:** founders are swept about by water no later spore meets. And the page rescaled its colours as the water slowed and drew every flow line equally bold, so slow water looked fast.
- **Changed:** `start_flow` 0.2: a new world starts with the stirring pattern at a fifth of its speed. The page's colour scale is fixed at 0 to 2 cells per 100 steps, and no flow lines are drawn below 0.1.
  `current` stays 0.01.
- **Checked:** before the change, the same three starts were run for 4,000 steps both ways, with the rules from before the newest changes to touching. The slowed water stayed at 0.26 to 0.27, against 0.62 to 0.77.
  Starved: 0, 4 and 1 with the slow start, 6, 2 and 1 with the fast one. Over 800 steps, spores that could beat ate 4 to 7% less in slow water, and spores kept still 7 to 14% less.
- **Next:** open. Not seen over a whole world, nor with the newest physics.
- **Not adopted:** half as much stirring. Tried for 2,000 steps, it made no clear difference to the spores.

### Touching that can turn a body
- **Saw:** Freddie asked for physics as realistic as possible. *Read* in the code: every bump, shove and pull of glue acted on the middle of a spore, so nothing but water could turn one, and limbs went
  straight through rock.
- **Problem:** no wrestling, no knocking a long body round, no pushing off a wall. A spore holding rock with one tip was braked as a whole instead of swinging from it.
- **Changed:** pushes act where they touch, square to the edge of the trunk. Rock and built matter stop the middle and tip of every limb piece. Glue on rock holds the tip, not the body. Muscles pay for pushing
  on what they touch.
- **Checked:** random close pairs neither gain nor lose motion or spin, in small scenes a limb is stopped at rock and turns or levers the body away, and a held tip stays while the body swings.
  Moving a full world takes about 6% longer (T500, two timings each way). Quick test, four seeds of random spores: 8.5 alive at the end against 12.0, 3.5 killed against 2.2 and 43 births against 48. Seeds
  vary far more than that, so it only shows that nothing broke.
- **Along the way:** the test that swimming conserves momentum failed at its old limit. The leak was there before too (0.010 with the old rules, seed 1). It appeared only once spores had split, which fits the
  known approximation about growing children. The test now stops anyone from splitting, and passes at a limit five times tighter.
- **Next:** limbs still follow a set swing, so a weak muscle can push a body off rock. Real joints with muscles of limited strength come next.

### Joints and muscles with limited strength
- **Problem:** a limb swept a set angle whatever stood in its way, and folded on the way back because a rule said so. Freddie agreed to replace both, aiming for pond creatures of about a millimetre.
- **Changed:** each piece hangs on a springy joint, turned by a muscle of limited strength that pulls less the faster it shortens. All joints of a body are solved for together with the water and whatever
  they touch. Instead of the folding rule, a gene grows hairs along one edge of a piece, which open one way and lie flat the other. Negative effort now runs the rhythm backwards. The rule that slowed long limbs is gone.
- **Checked:** *measured* on single swimmers built by hand, in still water on the CPU, in cells per 100 steps, with joints a little freer (1.2 radians) than now (1.0). A rower with hairs does 3.1 at a quarter of full effort and 4.9 at full.
  The same rower without hairs does 0.9 at both. A rippling tail does 1.5 and 5.4. The old rules gave 3.5 for the rower and 5.6 for the tail, at a quarter.
  Moving a full world takes about 7% longer (T500).
- **Retuned:** with the first settings, 3.0 random spores were alive at the end of the quick test, against 8.5 before. Three changes brought it back: a random spore's hairs all open the same way,
  and holding a pull and doing work cost less (`hold_cost` 0.002, `work_cost` 0.01 to 0.007, `sprint_cost` 0.05 to 0.035). Now 7.0 of 30 are alive (20, 3, 4 and 1, so
  the seeds differ widely), with 45 births and 3.5 killed, against 8.5, 43 and 3.5 before. They swim more slowly, 0.0061 cells a step against 0.0090.
- **Tests:** some limits moved because the world changed. A soft oar rows at least twice as far as a hard one (it was three times), a long body turns at least 5% less (it was 10%), and a sprint leaves the median spore
  at least 20% tired (it was 30%). Extra muscle strength adds little speed in a strong rower, because its limbs already swing to the end of their joints, so the test now checks that weak muscles are slower.
- **Didn't work:** running a tail backwards barely moves it, 1.2 the other way at half effort.
- **Cost:** genes and saved worlds from before cannot be loaded any more. New worlds have to start from random spores.
- **Next:** the first world with this, from random spores (run `20261222-210759-seed0`, one seed), fell from 120 spores to 5 at step 38,600 and was back at 29 by step 48,000. The rest is open.

### Eyes that see the dead, and limbs that feel the water
- **Saw:** the first run with joints and muscles (`20261222-210759-seed0`, one seed, from random spores) was stopped at Freddie's word in world 8, at step 168,000 with 12 alive. *Measured:* worlds 1, 5, 6 and 7 died out
  (steps 88,000, 144,000, 72,000 and 152,000), and worlds 2, 3 and 4 ended with 120, 120 and 81 alive.
- **Problem:** eyes saw spores and rock but not carcasses, and a carcass smells the same as a collapsed spore or a wound ("Starving beside the dead"). And a limb could not feel whether its stroke was working.
- **Changed:** each eye also reports how close the nearest carcass in its view is, unless rock or built matter hides it. Food stays invisible. Each limb piece feels the force of the water on it, ahead and to the left,
  averaged over a decision: the same force that moves the body.
- **Along the way:** the plan was to look for carcasses straight ahead only, as for rock. A carcass is about two cells wide, so that would nearly always miss. Eyes now look in 11 directions across their view.
- **Checked:** in tests, an eye sees a carcass off to one side, none behind rock or out of range, and the widest, longest view misses none at 23 angles. The push on a limb follows the current and is zero in still water.
  In two small worlds of random spores, half of all pushes were under 0.0002 and the strongest 5% over 0.002, so `push_sense_scale` is 0.001. Quick test, four seeds of random spores, 1,500 decisions: 15.5 alive at the end
  against 13.5 before, 55 births against 56, 6.5 killed against 4.0, and 2.8% of energy from carcasses against 1.5%. The seeds vary more than that, so it only shows that nothing broke. It runs as fast as before.
- **Page:** blue arrows on the limbs of the selected spore, a reddish fan for an eye that sees a carcass, and both in words under Senses.
- **Cost:** brains take in more, so older saved spores do not load.
- **Next:** open. Run `20261222-225559-seed0` started from random spores with these senses. See whether spores come to use them.

### A breaststroke: spore 869 of world 3
![Spore 869 swimming, on the live page](images/2026-12-22-world3-spore869.png)

- **Saw:** Freddie spotted a spore doing "a genuine breaststroke" on the live page, at step 60,416 of world 3 (run `20261222-225559-seed0`). *Seen* by eye: matching front limbs, swimming forwards, 6,584 steps old.
- **What it is:** *measured* from the save at step 56,000, when it was 2,168 steps old and 36% grown. A trunk twice as long as wide and two mirrored pairs of limbs, three pieces each. The front pair is 43% muscle, all on one
  nerve, so both arms beat together. Each piece beats behind the one before it, and its hairs open almost fully. The back pair is 67% sponge, for feeding, on a second nerve. Its brain has 12 core neurons.
- **Evolved, not random:** generation 14, with 14 ancestors in this world back to founder 16. Its family (36) held 119 of the 120 places in that save, so its body plan may be common; that was not checked.
- **Kept:** genes, body, brain and ancestors are in `runs/notable/`, copied from the save by `keep.py` there without running anything on.
- **Not known:** how fast it swims, whether the stroke is learnt or inborn, and whether it uses the new limb sense.
- **Next:** open.

### Looking back on the evening run: the breaststroker left no young
![Six spores of world 3, each enlarged to fit](images/2026-12-22-evening-run-spores.png)

- **Looked at:** the saves of run `20261222-225559-seed0` (one run, seed 0), the first with carcass sight and limbs that feel the water. Read on the CPU, nothing run on. Scripts: `runs/finds/evening*.py`.
- **Saw:** Freddie watched spore 869 swim across open water to a carcass and eat it. *Seen* by eye on the live page, not checked in the saves.
- **Worlds:** *measured*. World 1 was down to one spore by step 23,400, which lasted until 33,600. World 2 died out at about 65,600. World 3 filled up by step 8,000 and had 111 alive at the last save, step 104,000.
- **869:** no births are recorded for it. It was awake at step 72,000, collapsed at 80,000 and gone by 88,000, at least 26,168 steps old. Of the 111 alive at the end, 26 descend from its grandparent 776, and 14 of those have the paired front paddles.
- **The stroke did not spread:** a mirrored front pair on one nerve, at least 30% muscle and with hairs at least half open, was on 40% of spores at step 8,000, 25% at 56,000 and 18% at 104,000. This describes bodies; the stroke itself was not measured.
  Over the same time limbs became spongier (23% to 37% feeding tissue) and less muscular (43% to 28%).
- **One family, two branches:** all 111 are family 36, from two founders of this world. Founder 16's 83 are small with long spongy limbs, and founder 4's 28 are bigger and more muscular.
- **Eating the dead:** 7.2% of energy in world 3, against 6.3%, 4.6% and 3.2% over the same steps in worlds 2 to 4 of the run before, and 2 to 3% in the run before that. It peaked at 9.9% in steps 24,000 to 48,000 and was 5.0% at the end.
  Worlds differ a lot, so this does not show that the new sight caused it.
- **New senses:** blanking carcass sight for a single decision changed steering by 0.03 to 0.07 (full steering is 1) in world 3, so brains react to it a little. Whether they turn towards the carcass was not settled.
- **Flesh eaters do not last:** 13 spores with a gut mostly for flesh were born after the start of world 3, from plant-eating parents or each other. Three had young. The two alive at the last save had both collapsed.
- **Brains:** nobody lost the core. It averaged 12 neurons at the end, against 8 at the start of world 3.
- **Next:** open.

## 23 December 2026

### Teaching one spore base skills
- **Saw:** Freddie asked for five experiments in which one spore practises a base skill over many rounds. In the open world a spore is only ever paid for energy.
- **Changed:** `practice.py`. Spore 869, alone in still water, keeps what it learns from round to round, and each drill has its own reward: swim fast, swim cheaply, turn to a target, find food, eat a carcass.
  The laws of the world are untouched. Setup, prices, results by round and limits: [practice.md](practice.md).
- **Checked:** *measured*, one run (seed 0), six pupils against six twins that never learn, 100 rounds. Swimming fast: three of six got 25% to 31% faster, one nearly stopped. Swimming cheaply: one of six went as far on 43% of the energy, the rest changed little or got worse.
- **Didn't work:** turning, finding food and eating a carcass all got worse with practice. Food patches reached fell from 0.38 to 0.03 a round. Steadier pay, a tenth of the learning speed, and one mind practising in 12 pools at once did not
  save the skill, so the first explanation, noisy pay, is not enough. The cause is not known; the tests were cut short.
- **Along the way:** the whole of each round can be replayed as a page, before and after practice (`watch_practice.py`).
- **Next:** Freddie chose to focus on swimming cheaply, with evolving bodies and many spores.

### Breeding cheap swimmers
![The best swimmer of each family at the end of a round](images/2026-12-23-efficient-swimmers.jpg)

- **Saw:** practice alone, with spore 869's body fixed, gave one clear success in six. Freddie asked to focus on swimming cheaply, with brains that practise, bodies that evolve, and many spores.
- **Changed:** `breeding.py`. 64 different spores share still water. Each generation they practise and are tested, and the best 16, at most 4 from one family, breed. Young are mutated copies born with what their parent learnt. The start is the best of 512
  random spores plus four of 869's kind. The laws of the world are untouched. Setup, figures and limits: [breeding.md](breeding.md).
- **Checked:** *measured*, one run (seed 0), 40 generations, then 12 fresh rounds. The best two families make good 387 and 392 cells per unit of energy, against 46 for 869, and go more than twice as far in a round. Both are small trunks with one pair of long, haired, jointed arms.
- **Along the way:** the two best families live at about 15% of full pace nearly all the time, which saves upkeep and costs nothing in a pool without food. Kept from slowing down they still manage 176 and 116.
- **Didn't work:** practice helped random spores (46 of 64 in generation 1) but made no difference in the middle from generation 2 on. The gains came from evolution.
- **Next:** the same for swimming fast, at Freddie's request.

### Breeding fast swimmers
![The fastest swimmer of each family, halfway through a round](images/2026-12-23-fast-swimmers.jpg)

- **Changed:** the same setup, scored and paid for distance only (`skill=fast`).
- **Checked:** *measured*, one run (seed 0), 40 generations, then 12 fresh rounds. The best makes good 10.4 cells per 100 steps, against 1.3 for 869, on 1.7 times the energy. The other three families left do 8.0 to 9.4.
- **What came of it:** where cheap swimmers shrank, these grew, and their limbs are mostly muscle. *Seen* in the replay: the fastest swims tail first, pushed by two arms at its head. Its brain has no core neurons left.
- **Didn't work:** practice helped in generation 1 (1.33 times in the middle) and then made no difference.
- **Not known:** whether that speed lasts once stamina runs out. In the replay it was at 50% halfway through a round.
- **Next:** the same two runs without practice.

### Breeding without practice does as well
- **Problem:** practice stopped helping after the first generation, but it could still have changed where evolution went.
- **Checked:** *measured*, both runs again with no practice (seed 0, one run each), then 12 fresh rounds. Best cheap swimmer 437 cells per unit of energy, against 392 with practice. Best fast one 10.6 cells per 100 steps, against 10.4.
  Each took about 13 minutes instead of about an hour.
- **Didn't work:** so practice, as spores learn now, added nothing here that evolution did not find by itself. Why is not known.
- **Next:** the other three skills, the same way.

### Turning, finding food and eating a carcass, bred
- **Saw:** practice had ruined these three skills, and Freddie asked for evolution instead.
- **Changed:** `targets.py`, and `breeding.py` can now breed for them, without practice. Every spore has water and targets of its own. What counts is what was reached or eaten, not getting closer. No law changed.
- **Didn't work at first:** the first run for turning scored 0.78 out of 1, but just as well (0.66 to 0.70) with the target hidden. The spores swam backwards, which leaves everything in front of them. The target now keeps pace with the spore, and turning was bred again.
- **Checked:** *measured*, one run each (seed 0, 40 generations), then 64 fresh rounds. The best turner scores 0.77 (869: 0.03), the best food finder reaches 3.4 patches a round (869: 0.33), the best carcass eater gets 1.22 energy a round (869: 0.17). With the target hidden
  they fall to 0.01, 0.25 and 0.002. 869 does about as well with food or carcass hidden: it bumps into them.
- **Next:** open. Bred for one skill in kind water, none has been tried in the open world. How much was body and how much brain is not known. Figures: [breeding.md](breeding.md).

### When to sprint and when to glide
![Family 3 of the first run speeds up when food appears](images/2026-12-23-sprint-or-glide.svg)

- **Saw:** in all earlier drills energy was topped up, so nothing repaid saving it. The aim from the start was spores that know when to swim hard.
- **Changed:** `pacing.py`, `breeding.py skill=pace`. Food comes now and then, near or far, and goes again. Energy really drains and only eating refills it. Pace is recorded but never scored. Breeding can now start from the parents of earlier runs (`bred=`). No law changed.
- **Didn't work at first:** in the first run (40 generations) food was gone too soon and near misses paid too well. The best got 0.6 of 5 meals, no more than the old food finder. But one family used 31% more energy when it smelt food, and 0% more with the smell hidden.
- **Checked:** *measured*, second run with food that stays longer and meals that count most (seed 0, 24 generations), then 32 fresh rounds. The best two reach 2.8 and 2.6 of 4 meals, against 1.8 for the old food finder and 0.4 for 869. With the smell hidden: 0.0 and 0.6.
- **What came of it:** family 12 swims tail first and beats 2.4 times as fast when heading for food as when heading away. Held at any one of four steady paces it gets 0.75 meals at most.
- **Didn't work:** it does not save energy while there is no food. The first run's wait-then-sprint was mostly lost as its descendants got better at reaching food.
- **Along the way:** a test caught "hidden" food giving off smell again as it drifted; fixed before any breeding run.
- **Next:** open. Longer gaps without food would make waiting cheaply matter more. Figures: [breeding.md](breeding.md).

### Body or brain?
- **Saw:** breeding worked and practice did not, so Freddie asked whether changes to bodies did the heavy lifting.
- **Changed:** `breeding.py` can let only bodies or only brains mutate (`evolve=`). It also saves the first generation. No law changed.
- **Checked:** *measured*, finding food, three kinds of run from the same start, two seeds (40 and 20 generations), then fresh rounds. Brains alone did as well as both in each seed (3.6 against 3.6 patches, 2.3 against 2.1). Bodies alone reached 1.3 in one seed and 2.1 in the other.
- **What came of it:** changing bodies was not needed for this skill, though it can sometimes do the job. Where both evolved, most brains and bodies only work together: the best food finder falls from 3.7 patches to 0.1 or 0.2 if either half goes back to its founder's.
- **Didn't work:** the first seed alone looked like "mostly brains", and was reported so for a few minutes. The second seed did not repeat the gap.
- **Next:** open. More seeds, or the same test for swimming fast, where bodies changed most. Figures: [breeding.md](breeding.md).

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
