# Future development

Things to build or fix later, none of them started. When one is done, delete it here and log it in [devlog.md](devlog.md). Started 22 December 2026.

## Asked for by Freddie

- **Limbs that feel.** Each limb piece would feel the push of the water on it, and maybe its own wounds and what its glue is holding.
  *Why:* today a piece only knows where it is, its stroke, what it is made of and whether its tip touches something, so a spore cannot directly feel whether a stroke is working.
  *Catch:* it changes the brain's inputs. `TODO:` try adding the new inputs to existing brains with connections of strength 0, so today's spores still load and act as before.

- **A way back for brains without a core.** Let a family that lost its last core neuron now and then grow a small core again, wired in weakly so it does little harm at first.
  *Why:* today losing the core is a one-way door (`mutate_brain` in `genes.py`). In worlds 1 to 7 of run `20261222-170304-seed0` the average fell to 0 core neurons by a quarter to halfway
  through. In the run before (`20261222-165451-seed0`), 681 of the 684 spores born without a core came from one founder. Energy and lopsided mutation were not the cause; see "Brains without
  a core" in [devlog.md](devlog.md). *Catch:* it only reopens the door. If a core is no use in this world, it will be lost again.
- **Smelling or seeing carcasses better.** *Why:* eyes see spores but not carcasses, and a collapsed spore smells the same as a dead one, so the smell is a poor guide; see "Starving beside the
  dead" in [devlog.md](devlog.md). *Catch:* it changes the brain's inputs, as limbs that feel would, so do both at once.

- **Specialised training.** A few spores in a small world with one goal each, instead of survival: swim as fast as possible, be as agile as possible, fight, and so on. Each goal gets
  its own setup and its own reward. *Waits for:* Freddie being happy with the physics and laws of the world. Not designed yet.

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
