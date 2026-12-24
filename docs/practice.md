# Practice: five experiments that each teach one base skill

Started 23 December 2026, on Freddie's idea of a specific goal for a spore in a small world, over many rounds, instead of survival.
Code: `src/sporeling/practice.py`. Run all five on the graphics card, or name the ones you want after the command:

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/practice.sh
```

Each run keeps `results.json` (settings, seed, prices, the score of every round, every test) and what each pupil learnt in `runs/practice/<time>/`.
`runs/` is not in git, so the figures worth keeping are copied below.

## What is the same in all five

- **The spore:** 869 of world 3, the breaststroke swimmer (`runs/notable/`), full-grown. Its body, brain wiring, learning speed (0.00197) and amount of
  random variation (0.216) are the ones it was born with. Only connection strengths change.
- **The world:** one spore in 64 x 64 cells of still, dark water. No rock, no food but the target. The laws of water, bodies and muscles are the usual ones.
- **A round:** 250 decisions, or 2,000 steps, about 45 strokes at full effort. It starts rested and facing a random way. Energy is topped up after every decision, so nothing starves, but stamina runs
  down as usual. Trained muscle is lost between rounds, so better scores come from the brain.
- **What carries over:** the connection strengths, whole. Fading back to instinct (`forget`) is off.
- **Switched off:** births, building, and smells the spore gives off itself.
- **Learning:** the spore's own rule, as in the open world. Only the reward is replaced. The open world still pays only for energy.
- **The comparison:** six pupils practise side by side in separate worlds. Each has a twin that starts every round the same way but never learns.
  Then both are tested in 10 new rounds with learning off, from the same starts.

## The five

| Drill | What is set out | What it is paid for, each decision | Score |
|---|---|---|---|
| **swim fast** | nothing | 5 per cell travelled | cells per 100 steps |
| **swim cheaply** | nothing | the same, less the energy spent, priced so that swimming as well as it did at birth earns 0 | cells per unit of energy |
| **turn to a target** | a carcass 6 cells off, at least 57 degrees to one side; a new one once it is within 17 degrees of straight ahead, or 12 cells away | 3 per radian turned towards it | targets faced per round |
| **find food** | a food patch 9 to 13 cells off, any direction; a new one once the mouth is within 2.5 cells | 3 per cell nearer, and 40 per unit of energy eaten | patches reached per round |
| **eat a carcass** | a carcass 6 to 9 cells off; a new one once half is eaten | the same | energy eaten per round |

- **Travel is measured over 8 decisions,** a little more than a stroke, so wobbling on the spot earns little. Any direction counts, tail first too.
- **The smell of a target is already spread out** when it appears, as if it had lain there a long time.
- **After the target jumps,** getting nearer to the new one counts from where it is, so a jump neither pays nor costs.
- **The usual survival reward does not count.** It is replaced. Only swimming cheaply takes off the energy spent.
- **Not realistic on purpose:** energy that refills, targets that jump, and being paid for getting nearer.

## Results: first full run (measured)

`runs/practice/20261223-153838`, seed 0, NVIDIA T500, JAX 0.12.2, code at commit `bd33c8c` plus uncommitted changes. 100 rounds of practice, six pupils and six twins, 10 test rounds each with learning off.
Seconds per drill: 369 to 472. The average score of each pupil:

| Drill | Never practised | Practised | Each pupil after practice (each twin scored close to the average) |
|---|---|---|---|
| swim fast | 1.39 | 1.31 | 0.07, 1.75, 1.16, 1.80, 1.82, 1.25 |
| swim cheaply | 48.9 | 56.3 | 109, 52.9, 48.2, 50.3, 29.3, 48.5 |
| turn to a target | 0.15 | 0 | 0 for all six |
| find food | 0.38 | 0.03 | 0, 0, 0, 0, 0, 0.2 |
| eat a carcass | 0.128 | 0.024 | 0.000, 0.058, 0.031, 0.016, 0.018, 0.020 |

Averages in steps of 20 rounds, exploring as they practise (every round is in `results.json`):

| Drill | Pupils | Twins |
|---|---|---|
| swim fast | 1.24 / 1.25 / 1.27 / 1.31 / 1.33 | 1.4 / 1.4 / 1.4 / 1.4 / 1.4 |
| swim cheaply | 44.3 / 46.9 / 37.2 / 52.1 / 55.4 | 49 / 49.2 / 48.9 / 48.9 / 48.8 |
| turn to a target | 0.1 / 0.025 / 0.00833 / 0.00833 / 0.00833 | 0.158 / 0.125 / 0.142 / 0.2 / 0.167 |
| find food | 0.0667 / 0.0917 / 0.0833 / 0.0667 / 0.0833 | 0.308 / 0.267 / 0.325 / 0.333 / 0.233 |
| eat a carcass | 0.0283 / 0.0188 / 0.0304 / 0.0266 / 0.0264 | 0.143 / 0.168 / 0.149 / 0.121 / 0.16 |

- **Swimming fast: practice can work, but it is a gamble.** Three of six got 25% to 31% faster than their twins, in all 10 tests. Two got slower and one nearly stopped swimming, by round 40.
  The faster ones also spent about half as much energy again (0.87 to 0.91 a round, against 0.57).
- **Swimming cheaply: one of six found something much better.** Pupil 1 went about as far as before (26.9 cells a round, against 28.2) on 43% of the energy (0.25 against 0.57). It first got much worse, for about 40 rounds.
  Two others gained 3% to 9% and beat their twins in 9 or 10 of 10 tests, one stayed level, one lost 2% and one lost 40%. What pupil 1 does differently was not looked at.
- **The three target drills: practice destroyed what the spore could do as born.** They still swam, mostly, but no longer towards the target.

**To watch:** `runs/practice/20261223-153838/watch/` has one round before and one after for the first four drills, best pupil, same start, and one before for the carcass.
`python -m sporeling.watch_practice "eat a carcass"` makes the missing one. Making a pair takes about two and a half minutes.

## Why did the target drills get worse? Tests, cut short (measured, small)

All on finding food, with the settings above unless said. Scripts in `runs/practice/tests-of-pay/`. The first idea was that pay is too noisy.

- **Pay is mostly wobble** (`why.py`, 12 rounds, spore as born). For finding food it averages 0.11 a decision and swings by 0.41 (standard deviation), because each stroke swings the head.
- **The brain expects the wrong pay.** As born it predicts about -1.3 in future pay, where 11 would be right for finding food, and 55 for swimming fast. So at first nearly everything it does looks like a pleasant surprise.
- **Fix tried: steadier pay** (`fix.py`, settings `EVEN` and `CENTRED`: progress averaged over a stroke, and pay less the usual pay). Three pupils at each learning speed, 40 rounds. Pay in rounds 31 to 40: 54 with no learning, 5 at 0.0002,
  7 at 0.0007, -7 at 0.002. **It did not help,** and even a tenth of the usual learning speed lost the skill within 10 rounds.
- **No single part of the brain is to blame** (`which.py`, 12 pupils, 5 rounds at 0.0007). As born 65 +- 6 pay a round, after learning -9 +- 8. Putting back all but one part: only the action clusters changed 13 +- 10, only the efforts of pieces 29 +- 13,
  only the limb senses 34 +- 10, all others 48 to 59.
- **One mind in 12 pools at once,** so that luck averages out before the brain changes (25 rounds, one mind per learning speed). Pay fell from 29 to -15 at 0.0002 and from 2 to -11 at 0.001, against 41 to 66 without learning.
  **It did not help either.** Its code was taken out again.

**So noise alone does not explain it:** averaging over 12 pools did not slow the loss. *Not known:* what does. It could be something in the learning rule itself, such as how it hands out credit, or the skill being so
finely balanced that almost any change breaks it. Nothing here separates those. The tests stopped when Freddie chose to focus on swimming cheaply.

## Limits

- One spore, one seed, one set of prices. The prices were never tuned.
- The two pay settings were tried only on finding food, not on swimming, and are off in the code, which now does what the full run did.
- Energy is topped up, so a skill learnt here may cost too much to pay off in the open world. Not tried.
- A trial of learning speeds for swimming fast (three pupils each, 20 rounds): in rounds 11 to 20, 1.39 without learning, 1.65 at 0.002, 1.44 at 0.008 and 1.40 at 0.03. That is why the inherited speed was used. Its scores were only printed.
