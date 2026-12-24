# Future development

Things to build or fix later, none of them started. When one is done, delete it here and log it in [devlog.md](devlog.md). Started 22 December 2026.

## Asked for by Freddie

- **Limbs that feel wounds and their hold.** Each limb piece already feels the push of the water. It could also feel its own wounds and what its glue is holding.
  *Catch:* it changes the brain's inputs, so older saved spores stop loading.

- **A way back for brains without a core.** Let a family that lost its last core neuron now and then grow a small core again, wired in weakly so it does little harm at first.
  *Why:* today losing the core is a one-way door (`mutate_brain` in `genes.py`). In worlds 1 to 7 of run `20261222-170304-seed0` the average fell to 0 core neurons by a quarter to halfway
  through. In the run before (`20261222-165451-seed0`), 681 of the 684 spores born without a core came from one founder. Energy and lopsided mutation were not the cause; see "Brains without
  a core" in [devlog.md](devlog.md). *Catch:* it only reopens the door. If a core is no use in this world, it will be lost again.
- **A smell that tells the dead from the living.** *Why:* eyes now see carcasses, but a collapsed spore, a wound and a carcass still smell the same; see "Starving beside the dead" in
  [devlog.md](devlog.md). *Catch:* it changes the brain's inputs.

- **Specialised training, the rest.** Five drills exist ([practice.md](practice.md)). Still to do: find out why practice ruins turning, finding food and eating a carcass, and add drills with several spores, such as fighting.
  *Waits for:* the work on swimming cheaply.

## Proposed, not decided by Freddie

### The world

- **Spore 53's genes in a future world.** They are saved in `runs/notable/`. *Why:* it is the fastest swimmer measured so far, by far.
  *Catch:* it swam away from food and starved, and its genes only load while bodies and brains keep today's layout.
- **Building in one small, thick spot** instead of a thin smear. *Why:* built matter only blocks and hides things once it is thick. *Catch:* it changes a law, so it needs a test.

### The page and the records

- **Fainter thin patches of built matter.** *Why:* they look more solid than they are. *Catch:* a running world keeps its old page.
- **One line about each spore's life, and the git commit of each run.** *Why:* old worlds could be searched without replaying them. *Catch:* only covers worlds started afterwards.
  Fields are listed in [handoff.md](handoff.md).

## Older leftovers

- **Type errors.** `pyright` reports 97 on 22 December 2026. *Catch:* some may come from how JAX is typed rather than from mistakes.
- **Split `advance` in `world.py`,** about 140 lines. *Why:* hard to read and change. *Catch:* the results must stay the same bit for bit, or replays break.
- **Keep or remove jets.** They are built but switched off (`jets`). *Why:* unused code in many files. *Catch:* removing them changes the layout of bodies and brains, so saved spores stop loading.
- **A smaller set of tests.** *Why:* the full set is too slow to run beside a live world, so parts go unrun. *Catch:* decide first which checks must never be dropped.
- **Plug-in brains.** Put the brain behind one clear boundary, so another kind can be swapped in. *Why:* the arena needs it. *Catch:* brain details are used in several files; see "What to do now" in
  [arena-plan.md](arena-plan.md).
- **The arena:** matches between people's evolved spores, designed in [arena-plan.md](arena-plan.md). *Catch:* waits until the rules of the world settle.
- **The pinnit page,** planned in [site-plan.md](site-plan.md). *Catch:* its recordings go out of date when the rules or the page change.
