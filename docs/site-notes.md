# Site notes: what to show on the pinnit project page

A running log of findings and figures for the project's page, newest first. The site's rule applies: every figure is a
real result with its source, or labelled as illustrative. Tags: **real** (from a run that exists), **illustrative**,
**planned**.

## Page ideas

- **Hero:** the live world, zoomed on one spore, fins beating, with food or swirl behind it. Real; from `live.py` or a
  replay page. The whole viewer is one HTML file with no libraries, so it can be adapted to the site. Status: planned.
- **"Pick a spore":** click one, see what it is doing and wants, live graphs of its energy, stamina and wounds, its
  body, senses and family, and its brain lit by the signals in it. Exists in the viewer, with a legend of every mark.
- **"Rewind the world":** any moment of a long run rebuilt exactly from a snapshot, water included.
- **What didn't work:** see the entries tagged so below.

## Log

### 2026-12-22: hunting works, but hunters do not last yet (real; hand-built spores, two seeds)

- An ordinary jaw needed 707 unbroken decisions to kill, now 36. In a staged hunt the prey is held, killed and eaten.
- What didn't work: hand-built hunters beside grazers in the full-size world. In seeds 1 and 2 they had nearly or completely died out by 1,800
  decisions, because grazers fill the world and hunters rarely meet prey. In a small crowded world they bred for three generations in one seed of two.
- Source: `runs/hunting` (`pair_kill.py`, `duel.py`, `designed.py`; run them on the GPU with `gpu.sh src <script> <seed> <decisions>`).

### 2026-12-21: quicker meals stop the constant eating (real; one seed)

- Freddie saw most spores eating all the time. In a new world from random spores (seed 1, decisions 3,000 to 4,000), the
  share of time spent on food was 58% with the old meals, 14% when each bite takes three times as much, and 6% with scarcer
  food, slower starving and carcasses worth twice as much. The world stayed full in all three.
- What didn't work: simply cutting food. Survivors still sat on patches and ate 67% of the time, while the rest starved.
- Source: `runs/habitats/trial.py`.

### 2026-12-21: a clustered brain, tried on toy jobs (real toy tests, not the world; nothing in `src` uses it)

- Small networks for eyes, noses, limbs, touch and body state feed core clusters, which drive action clusters. Every eye, nose
  and limb runs through a network shared by its kind and is told where it sits. Core neurons evolve their own memory speed.
- Evolved for 200 generations, seeds 0 to 4, on three jobs at once (1 is perfect for the first two). Averages, today's brain
  against the clustered one: judging what the eyes see 0.74 and 0.78, a faint smell 0.46 and 0.47, pacing 0.43 and 0.43. So on
  a fixed body it is about level.
- **After the body gains a new pair of eyes and of limbs**, with no more evolution: judging what the eyes see 0.21 and 0.54. Part of
  the reason is that today's brain is never told where its parts are.
- Fixing every core neuron at today's speed lowered the faint smell job from 0.48 to 0.36 (tested with spotlights on).
- What didn't work: spotlights that let the core pick out one eye (0.57 overall against 0.56 without, and slower), and a first
  version without direct paths from senses to actions, in which learning within a life was far weaker.
- Speed on the T500 for 1,000 brains with learning: 6.2 ms against 2.7 ms a decision, where a whole step of the 800-place world took
  23 ms. The card was partly busy.
- Source: `runs/brain-review` (`compare_brains.py`, where the final design is the "no spotlight" rows; `learn_brains.py`; `gpu_speed.py`),
  run against a copy of the package from 21:33.

### 2026-12-21: fairer rules, and most spores now die of old age (real; one seed)

- The rules that looked silly were fixed together (see `laws.md`): only deep wounds kill, the dead leave their energy in the
  carcass, bigger bodies store more, spikes and sprinting cost more, loads add drag, rock hides what is behind it, and
  learnt habits fade towards those a spore was born with.
- The default world, seed 0, 120,000 steps, against the same stretch of the live world's last round under the old rules:

  | | Old rules | New rules |
  |---|---|---|
  | Deaths counted as killed | 88% (3,496) | 41% (739) |
  | Deaths of old age | 11% (450) | 55% (989) |
  | Births | 4,377 | 2,188 |

- The old "killed" count was misleading. It took any starving spore with a scratch, so earlier notes of 90% or 95% killed
  are not evidence of brawling.
- **What didn't work:** eating the dead still gave only about 1% of the energy eaten, as before, so hunting does not pay yet.
  Variety was no better: about 5 effective body types late in both runs. Evolution was slower, 5.5 generations against 7.5,
  because spores live longer and the world is full at 800 in both.
- Harsher settings were tried in one region with 400 places, seed 1: a bigger reserve with stronger bites and stabs still
  filled the world and left fewer kinds of body. Adding still stronger stabs and poorer food took the world from 150 spores
  to about 40 in 48,000 steps. Neither was kept.
- Source: `runs/rules-review/after/` (`full.py`, `pair.py`, `trials/`) and `runs/history/20261221-214035-seed0/round-001`.

### 2026-12-21: softer light stops the crowding (real; one seed)

- Freddie saw spores bunch up and follow the light. The same evolved founders (from the armoured-brawler runs) were put in the
  same four-region world under the old and the new light for 3,000 decisions. Crowding, compared with an even spread, was 9.7
  under the old light and 1.6 under the new.
- The new light has weak daylight everywhere and spots twice as wide, and food grows more slowly in it.
- Source: `runs/compare/light_trial.py`, which was run with the source as it was that evening, seed 1.

### 2026-12-21: variety is lost within one world (real; the old rules)

- In the saved rounds that ran to or near their end, the last 200 births descended from one or two of the founders. In the first round of
  `20261221-174727-seed0` the effective number of different bodies fell from 7.8 to 3.0.
- Source: `python -m sporeling.diversity`. Whether regions slow this is not known yet: no comparison has been finished.

### 2026-12-21: patches along the rocks (real; what didn't work)

- Asked from the live page: should it not be a standard wake? At this speed (Reynolds number about 10) a rock has a smooth
  attached layer on each side and sheds nothing. The patches come from the swimmers' own pressure waves: without spores the
  largest density change is 0.06%, with them about 3%, and the patches fade within 4,000 steps once they are gone.
- The first guess, a fault in how the solver treats stepped walls, was wrong: a better wall scheme changed nothing.

### 2026-12-21: brains grow for the first time (real; one round, one lineage)

- First round of the richer world, from random spores (240,000 steps): hidden neurons 4.6 to 7.8 on average, connections 550
  to 984, trunk radius 1.04 to 1.42 cells, trunks from 1.38 to 1.71 times longer than wide, armour 0.14 to 0.87, spikes twice
  as long, 35 generations. Under the old rules neurons fell to 0.5.
- Learning rate fell about 25-fold, tiredness rose to 0.8, and 90% of deaths were killings.
- Source: `runs/history/20261221-171520-seed0/round-001/stats.csv`.

### 2026-12-21: twice as fast (real, measured on the T500)

- A full round of 30,000 decisions took 886 s beside a separate live world and 433 s once the live page became a window onto
  the run itself. Much of the rest came from making sums repeatable by adding whole numbers of a tiny unit, instead of XLA's
  own switch: a step took 14.3 ms with the switch, 8.1 ms with whole numbers and 7.9 ms with neither.
- What didn't work: guessing. Gathering the water contacts in one go and moving smells every second step looked like the big
  savings when each part was timed alone, but barely changed the time of a whole step.

### 2026-12-21: a richer world (real mechanics; what evolves is still running)

- Added at once: growth, long and round trunks with direction-dependent drag, muscle and tiredness, wounds that drain as they
  heal, grabbing, carrying and dropping food, rocks, wandering sunlit spots, a separate smell for carcasses, noses and eyes
  that evolve, and eyes that see what others are doing. The laws are in `docs/laws.md`.
- **Why:** in the first ten rounds hidden neurons fell to 0.5 on average. About half of all matter lay uneaten, and one way
  a brain could grow (a new neuron with strong random wiring) was nearly always harmful.
- **Scarcity** (seed 1, 10,000 decisions each, before the settings were adopted): matter 0.15 with growth 3e-3 died out;
  0.25 with 5e-3 died out at 0.05 energy per food; at 0.08 it held 134 to 184 spores with 11 to 16% of matter uneaten. The
  last is the default.
- **Resting spores were never targeted** (previous rules, rounds 1, 2, 4 and 6 replayed for 4,000 decisions at a time): a
  spore with a resting one at its mouth bit it about as often as an awake one (for example 0.90 against 0.87 in one stretch
  of round 2, and 0.83 against 0.87 in the next). They could not see that others were resting. Now they can, and
  `stats.csv` records `contacts_resting` and `bites_resting`.
- **Exact replay nearly broke** (what didn't work): with the new laws, the same step compiled inside two different loops
  rounded differently, and the flow turned that into a different history. The step is now compiled once and used
  everywhere; tests check exactness on the CPU and the GPU.
- **New look:** fine lines on dark water: energy as a bright filament along the spine, armour as nested shells, rocks with
  contour lines, and streaks carried by the real flow.

### 2026-12-21: hunters evolve (real; one lineage, so not yet a general result)

- Ten rounds of 240,000 steps, each founded by the 32 longest-lived of the round before. From the start of round 1 to the
  end of round 10 (averages over the population): jaw 1.06 to 2.90 (3.0 is the most allowed), trunk radius 1.05 to 1.36
  (1.4 is the most allowed), armour 0.16 to 0.72, appendage length 6.3 to 2.5, hidden neurons 4.1 to 0.5, learning rate
  1.5e-3 to 5.5e-5. Armour rose and fell on the way (0.12 at the end of round 7).
- Killing was the main cause of death: 50% of deaths in round 1, and 75 to 83% in every later round. The population at the
  end of a round fell from about 95 to about 61.
- Yet they lived mostly on plants: at the end of rounds 2 and 10, bites and carcasses gave roughly 15% and 6% of the
  energy eaten. So killing may pay by removing rivals more than as food. TODO: test by making carcasses worthless.
- **Brains shrank and learning was selected against.** Smaller brains cost less, and senses still connect straight to
  actions. TODO: find out whether the world is too simple to reward a brain, or learning is still too poor to pay.
- **Alliances: a hint at most.** At the end of 9 of the 10 rounds, attacks landed on look-alikes slightly less often than
  their share of neighbours (round 10: 25% against 28%), and equally in the other. The rounds share ancestors, so they are
  not independent. Giving energy became rarer.
- Source: `runs/history/20261221-144501-seed0`; `python -m sporeling.fast`.

### 2026-12-21: swimming that could not beat the current, and food nobody could finish (real; what didn't work)

- Spotted by watching, not by the statistics: food dots stayed put when a spore swam through them, and everything drifted.
- **Food:** a passing spore cleared only 23% of a line one cell wide, and about 80% of the world's matter sat as uneaten
  food while populations fell from about 290 to between 3 and 35 (two rounds, seeds 1 and 2). Now a spore grazes what is
  under its whole body and clears over 75% of its path at an ordinary speed (tested).
- **Swimming:** with fins of length 1, full effort gave 0.015 cells per step against a current of 0.02. Thinner water, a
  wider sweep, better folding and thrust in step with effort raised the first; the current was halved. At a slightly
  slower beat than now used, the same body reached 0.043 (single swimmer in still water).
- **Balance** (seed 1, 18,000 decisions each): energy per food of 0.035 held 32 to 71 spores after the start, 0.05 held 150
  to 180, and 0.07 about 300. The default is 0.05. Trunks now grow under selection (1.14 to 1.23 cells at 0.05), the
  opposite of the earlier worlds, because a wider body grazes a wider path.
- **Edges are harmless:** a test moves the whole world half a box over, and the same spores live the same lives.

### 2026-12-21: creatures, looks and sight (real)

- The viewer now draws each spore as a creature whose parts come from its genes: webbed fins, horns, jaws, armour plates,
  and glowing drops for stored energy. A dead one stays as a body that is eaten away where its carcass drifts. The brain
  chooses its colour and pattern. Everything is plain canvas in one file, so it suits the site. Drawing the whole world
  takes about 3 ms (once 195 ms: the fix was simple shapes for spores a few pixels wide, and painting the water only when
  it changes; the laptop was also busier at the first measurement).
- **Alliances question:** spores see their nearest neighbour's colour and pattern, and nothing rewards or explains them.
  `stats.csv` records `near_alike` (share of neighbours that look alike) and `attacks_alike` (share of attacks on
  look-alikes). Attacks well below neighbours, over several runs, would be evidence that look-alikes are spared.
- **First world with weapons** (seed 1, before resting spores lost their protection and before looks): everything was dead
  by step 136,000, with 164 births, 117 killed, 82 starved and 115 dead of old age. With no weapons, 6 worlds in a row
  ended full.
- Page idea: a gallery of the strangest bodies to evolve, drawn live by the same code.

### 2026-12-21: hunting, scavenging and weapons (real mechanics; what evolves is still running)

- The dead now leave carcasses, and a spore drained by others dies on the spot. A kill earns no bonus: the reward is the
  body left in front of the killer, which anyone else can take.
- Appendages evolve between paddles and spikes, and jaws and armour evolve too. All cost energy.
- Design trap worth showing: if eating the dead built new bodies, a population could live on its own dead with no light
  coming in. So carcass gives energy but never flesh.
- Survivors of the earlier runs do not fit the new bodies, so evolution starts again from random spores.
- Source: `python -m sporeling.watch` (seed 0) for the first clashes; the laws are in `docs/laws.md`.

### 2026-12-21: first evolution (real; one run, so not yet a result)

- 150 unrelated spores in a scarce world. The population overshot to about 290, starved, and fell to 34 near step 96,000.
  It then recovered to 400, the most the world had room for, by step 240,000.
- Between step 200 and step 240,000 the average trunk radius fell from 1.06 to 0.73 cells (0.70 is the smallest allowed),
  total fin length from 5.0 to 2.8 cells, and the randomness of actions from 0.33 to 0.18. Neurons barely changed (4.1 to
  4.4) while connections fell from 139 to 114. Food eaten per spore rose only from 0.44 to 0.54 per 1,000 steps, so what
  was selected looks like thrift rather than better foraging. TODO: test that by swapping bodies and brains.
- Biting and giving both became rarer after the start and have not taken off.
- Good figure: population and average trunk size against time, with the crash marked.
- Source: the first `runs/history/*/round-001/stats.csv` of 21 December; `python -m sporeling.fast` (seed 1 is round 1).

### 2026-12-21: food as a closed loop (real)

- Eaten food returns to the water as nutrients and regrows only in light. The total stays constant to rounding (tested).

### 2026-12-21: the first learning rule does not help yet (real; what didn't work)

- In the earlier world, before scarcity, death and evolution.
- 400 spores, 8,000 decisions each, averages over the last 2,000. Seeds in order 0, 1, 2:

  | Learning rate | Average energy | Awake | Food eaten per 1,000 steps |
  |---|---|---|---|
  | 0 | 71%, 71%, 71% | 95%, 96%, 95% | 2.99, 3.00, 3.01 |
  | 0.0003 | 71%, 69%, 72% | 96%, 96%, 96% | 3.00, 2.97, 2.99 |
  | 0.001 | 63%, 64%, 65% | 93%, 93%, 93% | 3.02, 3.01, 3.03 |
  | 0.003 | 47%, 48%, 51% | 84%, 85%, 85% | 3.05, 3.04, 3.05 |

- Slow learning makes no clear difference. Fast learning is worse in every seed: food eaten hardly changes while energy
  falls, so the learners spend more without finding much more.
- They spent it on their fins: average effort rose from 0.3 to 0.77 of the maximum within 6,000 decisions (seed 0), with
  44% of fin commands stuck at the limit. Two changes followed: effort now counts against a full spore too, and
  connections are pulled gently towards zero. In 2 seeds that brought fast learners level with not learning, not above.
- Learning rate is now inherited, so selection decides whether learning pays.
- Source: `runs/learning/outcomes.json`; `python -m sporeling.compare_learning`.

### 2026-12-21: how many spores fit (real, measured)

- NVIDIA T500 laptop GPU, 64 cells per spore, everything on (fins, contact, sensing, learning). Decisions per second for
  each spore: 256 spores 191, 1,024 spores 60, 4,096 spores 18, 16,384 spores 3.8. One decision is 8 solver steps.
- Before fins and contact, the same sizes ran at 485, 110, 28 and 6.7: real bodies cost about half the speed.
- Source: `runs/benchmark/gpu.json`; `python -m sporeling.benchmark`. The earlier figures were overwritten by the later
  run and are recorded only here.

### 2026-12-21: the world that blew itself up (what didn't work)

- With drag-driven fins, the flow was stable for one spore and exploded within a few hundred steps in a crowd. More
  viscosity made it worse, which is the clue.
- Drag was worked out from the flow before the lattice's streaming step and applied after it. Streaming flips the sign
  of the finest cell-to-cell ripples, so drag pushed those ripples the wrong way and fed them.
- Working the force out from the streamed flow fixed it. Worlds with 200 spores in a 48 x 32 box, and with half the
  viscosity and much stronger fins, then stayed stable for the 2,900 to 3,800 steps tried.
- Good figure: the maximum water speed against time, before and after. Status: planned (needs a rerun of the old scheme).

### 2026-12-21: too kind a world teaches nothing (what didn't work)

- In the first version every spore reached a full reserve and stayed there, so nothing they did changed their reward.
  Now eating depends on how much food is around, and about 95% stay awake with an average reserve near 70% (400 spores,
  seed 0, 48,000 steps, no learning).

### 2026-12-21: exact replay (real)

- A run keeps a snapshot every 1,000 decisions, and any moment is recomputed from the one before it. A test checks that
  the result matches the original in every bit. 24,000 steps of 400 spores took 12 MB.
- The flow is chaotic, so this holds only on the same kind of device with the same software and code.

### 2026-12-23: a spore that sprints when it is on course (real)

- Bred with energy that really runs out, the best spore beats its limbs 2.4 times as fast when it is heading for food as when it is heading away, and evenly when it cannot smell. Nobody scored its pace. One seed.
- Source: `runs/breeding/20261223-220656-pace-seed0-no-practice`; `runs/breeding/pace_course.py` and `compare_pace.py`. Good to show: the replay `watch/family-12.html` beside `watch/869.html`.
- Didn't work: the first drill (`20261223-213854-...`), and nobody bred so far saves energy well while waiting for food. Details: [breeding.md](breeding.md).
