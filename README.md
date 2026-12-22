# sporeling

A simulated world governed by fluid dynamics. Tiny spores live in a 2D lattice-Boltzmann flow: they swim by beating fins
against the water, feel the flow, the smell of food and each other at their surface, and spend and gather energy. Each one
learns within its lifetime by RL. Those that gather enough energy have children, with mutated bodies and brains.

**Aim:** an open-ended ecosystem to watch: many distinct species and strategies living side by side, and a striking live page.
There is no single test to pass. Judge a rule change by whether it makes lasting variety more likely, such as several ways of
living and a balance of hunters and prey, rather than one strategy taking over.

- [docs/laws.md](docs/laws.md): the physics and rules of the world.
- [docs/handoff.md](docs/handoff.md): where things stand, traps, and what to do next.
- [docs/site-notes.md](docs/site-notes.md): findings and figures for the pinnit project page, including what went wrong.

## Questions

- Do schooling, drafting in the wakes of others, fighting, sharing, and flow-sensing strategies emerge?
- Does learning within a lifetime speed up evolution (the Baldwin effect)?
- What do spores find to do that nobody planned?

## Status

Stages 1 and 2 are running: a closed food loop, bodies with fins, contact, learning brains whose architecture is
inherited, birth, death, and rounds in which the longest-lived spores found the next world. Learning has not been shown to
help yet, and the first evolution run is a single run (see the site notes).

## Use

Settings are in a block at the top of each script, and every number in the world is in `src/sporeling/config.py`.

| Command | What it does |
|---|---|
| `python -m sporeling.live` | Evolve for ever with a window onto it at http://localhost:8766. It runs at the page's speed while you watch, and flat out otherwise. On the GPU: `scripts/live-gpu.sh` |
| `python -m sporeling.fast` | The same with no window and a set number of rounds. Saves snapshots, statistics, births and survivors to `runs/history/` |
| `python -m sporeling.replay` | Render the flagged moments of the last round, or any step of any round. Run it where the round was run (Windows or WSL) |
| `python -m sporeling.watch` | Run a new world for a short while and write a replay page |
| `python -m sporeling.diversity` | How many different bodies and family lines each round of a saved run kept |
| `python -m sporeling.benchmark` | Measure how many spores this machine can run |
| `python -m sporeling.compare_learning` | The same worlds with learning off and on, over several seeds |

**How replays work.** The world is deterministic, so a fast run keeps only occasional snapshots, and any moment is
recomputed exactly from the one before it, water included. The flow is chaotic, so this only holds with the same
settings, laws, JAX version and kind of device. A replay refuses to run if any of them differ. Runs
do not keep a copy of their code, so a run can no longer be replayed once the laws change.

## Plan

### Stage 1: a living world

- [x] Water, food, scent, stirring, energy, and resting when it runs out
- [x] Bodies with fins, moved by forces from the water
- [x] Contact: bumping, biting, giving
- [x] A different random brain in every spore, learning online from its own energy
- [x] Fast mode, exact replay, live view
- [ ] Show that learning beats not learning, over several seeds

### Stage 2: reproduction and evolution

- [x] Birth by splitting, starvation, old age, and extinction
- [x] Bodies evolve: trunk size, up to six appendages (each a paddle, a spike or between), jaws, armour, sensor places
- [x] Carcasses, scavenging and killing
- [x] Chosen colours and patterns, and sight of the nearest neighbour
- [ ] Test whether look-alikes spare each other, over several runs
- [x] Brains evolve their own architecture: neurons and connections are gained and lost
- [x] Learning rate and exploration evolve
- [x] Rounds founded by the longest-lived spores
- [x] Growth, streamlined bodies, muscle and tiredness, wounds, grabbing, carrying food, rocks, wandering sunlight
- [x] Senses that evolve: noses and eyes
- [ ] Loose objects that spores can push
- [ ] Evolve what each spore finds rewarding
- [ ] Learning + evolution against each alone, over several seeds (the Baldwin effect needs `inherit_learnt` at 0)
- [ ] Lineage tree from `births.csv`

### Stage 3: site page

- [ ] The world live in the browser, with trained brains exported to JavaScript and visitors able to add a current or food

## Prior work

- [Neural MMO](https://arxiv.org/abs/1903.00784) (2019) and [2.0](https://arxiv.org/abs/2311.03736) (2023): a large
  multi-agent survival world whose agents are trained by RL.
- [JaxLife](https://arxiv.org/abs/2409.00853) (2024): an artificial-life world whose agents evolve by natural selection
  only. The project brief records 128 agents on one A100, with rudimentary agriculture, tool use and communication.

These are reference points, not benchmarks to beat.

## Layout

```
src/sporeling/
  config.py     every tunable number
  diversity.py  how varied the spores of a saved run are
  lbm.py        water
  grid.py       moving values between points and the grid; carrying food and scent
  body.py       trunks and fins, and the forces on them
  contact.py    neighbours, bumping, biting, stabbing and giving
  display.py    looks
  senses.py     smell, sight, touch, pain and body
  brain.py      wiring, thinking and learning
  genes.py      what is inherited, and mutation
  life.py       birth, death, and the longest-lived
  world.py      all of it together, one decision at a time
  history.py    long runs, snapshots and exact replay
  recording.py  frames for the viewer; viewer.html draws them
  live.py  fast.py  replay.py  watch.py  benchmark.py  compare_learning.py   (run these)
docs/  tests/
```

## Setup (Windows, CPU)

```powershell
& "$env:USERPROFILE\.pyenv\pyenv-win\versions\3.12.4\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Setup (GPU, in WSL)

JAX has no CUDA build for native Windows. In Ubuntu 24.04 under WSL:

```bash
python3.12 -m venv ~/sporeling-gpu
~/sporeling-gpu/bin/pip install -e "/mnt/c/dev/sporeling[dev,gpu]"
cd /mnt/c/dev/sporeling && ~/sporeling-gpu/bin/python -m sporeling.fast
```

## Related code

- `../PINNit/pinnit-site/assets/cylinder-lbm.js`: the site's solver, which `lbm.py` started from.
- `../RLGustControl`: the group project whose wing senses gusts through surface pressure. The idea carries over; the code
  is not copied.
