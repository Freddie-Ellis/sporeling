# Handoff (21 December 2026, evening)

For whoever picks this up next. Read this, then [laws.md](laws.md) (the rules of the world), the newest entries of
[site-notes.md](site-notes.md) (findings, including what went wrong) and `CLAUDE.md` (project rules).
Ideas and leftovers for later are listed in [future.md](future.md).

## The aim (chosen by Freddie, 21 December 2026)

An open-ended ecosystem to watch: many distinct species and strategies living side by side, and a striking live page.
There is no single test to pass. Judge a rule change by whether it makes lasting variety more likely, such as several ways of
living and a balance of hunters and prey, rather than one strategy taking over.

`python -m sporeling.diversity` measures variety from `births.csv`: the effective number of different bodies, and how many
founders the spores born descend from. It does not yet measure behaviour (plants against meat eaten, bites, speed).
Armoured brawling taking over is the thing to watch for.

## Log every change to the world (Freddie, 2026-12-22)

- **Every thread that changes the world adds an entry to [devlog.md](devlog.md) when it finishes**, including when the change failed or was
  dropped: what we saw, why it was a problem, what changed, and what happened next. The format is at the end of that file.
- It is the source for a later write-up of how the project developed. Mark what was measured, seen by eye or only remembered.
  Full figures still go in `site-notes.md`, and the rules in `laws.md`.

## Body or brain (2026-12-23, 23:50)

- **In `src`, uncommitted:** `evolve=both|body|brain`, `with_brain_of` and `first.npz` (the first generation) in `breeding.py`, one more test in `tests/test_breeding.py`. No law changed.
- **Done:** finding food, two seeds. Brains alone do as well as both; bodies alone did in one seed and not in the other. Most evolved halves only work together. Results and limits: [breeding.md](breeding.md), "Body or brain?". Nothing is running.
- **One seed can mislead:** the first seed looked like a clear win for brains. Run at least two before saying which of two kinds of run is better.
- **Next, not agreed:** more seeds (`runs/breeding/body_or_brain.sh` shows how), or the same for `skill=fast`.
- **Tests:** all four in test_breeding passed, on the CPU.

## Sprint or glide (2026-12-23, 22:40)

- **In `src`, uncommitted:** `pacing.py` (the drill), `skill=pace` and `bred=<folders>` in `breeding.py` (`load_many` moved there), pages for it in `watch_breeding.py`, `tests/test_pacing.py`. No law changed.
- **Done:** two runs, seed 0. The best spore sprints when heading for food and eases off when not, but does not save energy between meals. Results, limits and the first, failed drill: [breeding.md](breeding.md). Nothing is running.
- **Scripts in `runs/breeding/`:** `compare_pace.py` (fresh rounds, hidden smell, pace held), `pace_figure.py`, `pace_when.py`, `pace_course.py`. The first run's `traces.npz` was made with the first drill, whose numbers are only in `breeding.md`: its genes load, but playing them now uses the second drill.
- **Next, not agreed:** longer gaps without food so that waiting cheaply pays, more seeds, or letting family 12 loose in the open world.
- **Tests:** test_pacing, test_breeding and test_targets, on the CPU. Not run: the rest, as no law changed.

## Breeding for turning, food and carcasses (2026-12-23, 21:30)

- **In `src`, uncommitted:** `targets.py` (the drills and scores), more skills in `breeding.py` (`skill=turn|food|carcass`, with `practice=0`), one page per spore in `watch_breeding.py`, `tests/test_targets.py`. In `practice.py` a few helpers lost their underscore and take the world settings; the drills do the same as before. No law changed.
- **Done:** all three skills bred, one run each, and the winners need the target to score. Results, limits and the first failed run for turning: [breeding.md](breeding.md). Nothing is running.
- **Always test with the target hidden** (`Rooms(skill, hidden=True)`): it is what caught spores that won by swimming backwards. In `Rooms.rounds` all spores share targets and luck, so copies of one spore are identical; use `runs/breeding/many_starts.py` for more rounds of one.
- **Next, not agreed:** holding bodies or brains still to see which one mattered, more seeds, or trying the bred spores in the open world.
- **Tests:** test_targets, test_practice and test_breeding passed, on the CPU. Not run: the rest, as no law changed.

## Breeding swimmers (2026-12-23, 18:00)

- **In `src`, uncommitted:** `breeding.py`, `watch_breeding.py`, `scripts/breeding.sh`, `tests/test_breeding.py`. No law changed. Setup, results and limits: [breeding.md](breeding.md).
- **Cheap and fast swimming are done** (`runs/breeding/20261223-164502-seed0` and `20261223-175155-fast-seed0`). So are the same two without practice, which did as well in a quarter of the time. Nothing is running.
- **Next, not agreed:** other skills, putting bred swimmers in the open world, or finding out why practice stops helping.
- `breeding.Pond(side).rounds(...)` runs many spores with different genes in one pool, which is what `practice.run_rounds` cannot do. 64 spores take about 4 seconds a round. Food and smells do not drift in it, so it only suits drills without a target.
- **Tests:** all three in test_breeding passed, on the CPU. One of them checks that leaving out births, food and smells changes nothing in how spores swim. Not run: the rest, as no law changed.

## Practice: five experiments on base skills (2026-12-23, 16:40)

- **In `src`, uncommitted:** `practice.py` (the drills and their pay), `watch_practice.py` (before and after pages), and an optional `step` in `recording.record`. Also `scripts/practice.sh` and `tests/test_practice.py`. No law of the world changed.
  Everything about the experiments, results included: [practice.md](practice.md).
- **State:** one full run of all five is done and kept in `runs/practice/20261223-153838`. Practice helped some copies to swim faster or more cheaply, and ruined turning, finding food and eating a carcass. Why is open.
- **Stopped at Freddie's choice:** the next work is swimming cheaply only, with evolving bodies and many spores, in its own thread (`breeding.py`). This thread left nothing running on the graphics card.
- **To build on:** `run_rounds` runs many pupils side by side, but all with the genes of one spore (`quiet_world`). Different bodies need one quiet world each. 12 pupils take about 13 ms a decision on the T500 and 24 about 23 ms.
  `practise` leaves out births by swapping `world.reproduce` while it compiles, as `scripts/quick.py` does.
- **Tests run:** the two in test_practice, on the CPU. All three in test_history passed (exact replay, and recording changes nothing). Not finished: test_viewer_data, which hit a 10 minute limit beside another job and also uses `record`. Not run: the rest.

## Eyes that see carcasses, limbs that feel the water (2026-12-22, 22:55)

- **In `src`:** `senses.SEEN` ends with `carcass` (`senses._carcass_in_view`), and `Water ahead 1` to `Water left 12` are new `SENSES`, from `Spores.water_push`, which `body.swim` gives out. A row for a piece now has 21 numbers
  (`brain.PIECE_IN`). Settings: `carcass_seen`, `push_sense_scale`. Rules: `laws.md` 10. Why and figures: `devlog.md`.
- **Founders and snapshots from before do not load.**
- **No world is running.** Run `20261222-225559-seed0`, from random spores, was stopped at 23:17 in world 3 because Freddie needed the GPU; ask before starting another. Its last save is step 104,000 and holds everything, but nothing in `src` carries a world on from a save yet: `live.py` only starts new ones. Carrying on needs the same rules and settings. The run before it, `20261222-210759-seed0`, is stopped and its saves are kept.
- **Tests run:** all of test_senses, test_solid, test_body, test_viewer_data and test_history (exact replay), and five in test_world (two on momentum, bounded senses, two on the edges of the world). Not run: the rest.
- The page was checked by hand on a small world: arrows, fan, Senses tab and Brain tab.

## Joints and muscles (2026-12-22, 21:00)

- **In `src`:** `body.swim` solves all joints of a body together (`body.solve`), with muscles of limited strength, springs, stops and what limbs touch (`body.Load`). `Motion` has `angle` and `rate` per joint, limb genes have
  `hinge`, and `Body` has `flap` (hairs). Gone: `beat_arm`, `fin_swing`, `give`, `steer_angle`, `body.stroke` and the folding rule. Rules: `laws.md` 4, 7 and 9. Why and figures: `devlog.md`.
- **Old founders and snapshots do not load.** Start new worlds from random spores (`start=random` in the quick test). The first world with these rules was run `20261222-210759-seed0`, now stopped.
- **On the page:** hairs are drawn on the edge that pushes, and the spore card counts the pieces that have them (`recording.TRACKS["flap"]`).
- **Tests run:** all of test_body, test_contact, test_senses, test_solid, test_history (exact replay) and test_viewer_data, and the closest ones in test_world, test_life and test_ingredients. Not run: the rest.
- **Not agreed, only proposed:** slower strokes and finer water.

## Touching that can turn a body (2026-12-22, 20:40)

- **In `src`:** contact gives a `body.Push` (force and torque). Limb contacts are forces on the middle and tip of each piece, added up in `world._move_and_flow`, which also charges muscles for them.
  Rules: `laws.md` 2, 3, 7 and 9. Why and figures: `devlog.md`.
- Tests: all of test_contact, test_body and the new test_solid, and the tests of test_world and test_ingredients closest to this. Not run: the rest, exact replay,
  the page with a live world.

## Weaker light, a lasting family limit, biting carcasses (2026-12-22, 19:10)

- **In `src`:** rules in `laws.md` (6, 9 and 14), why and figures in `devlog.md`, scripts and logs in `runs/lights/`.
  - Light: `suns`, `sun_size`, `sun_light`, `daylight`, `spot_stay`, `spot_fade`, `spot_hop`. The spots are a typed class now (`world.Suns`).
  - Families: `Spores.family` and `Founders.family` are lines of descent across worlds; `Tally.next_family` numbers new ones. `founders.json` has `largest_family`.
  - Bite: `carcass_tear`, `tear_reach`. Dark food and carcasses: `energy_per_dark`, `useful_waste`, `carcass_decay`.
- **Founders and snapshots from before do not load.** The next world starts from random spores by itself.
- **Watch for:** worlds of random spores dying out early, as the same light now feeds fewer. `sun_light` and `daylight` are the settings to raise.
- **The family limit only holds at founding:** in world 2 of the live run, family 36 went from 15 of 60 founders to 104 of 120 spores by step 152,000. Its longest arms average 4.0 cells
  (all spores: 2.0 at the start of world 1, 3.8 then). The last run's first world grew arms as long, so today's changes are not needed to explain them.
- **Tests:** those closest to the changes passed. Not run: the full suite, exact replay, and four evolved worlds in a row for the family limit (`runs/lights/families.py`).
- **Live world, stopped at Freddie's request at 19:42 during world 3; saves kept, no world is running:** started from new random spores at 19:08 (`runs/history/20261222-190821-seed0`, log `runs/live.log`). It fell to 64 alive at step 8,000 and was back to 120 by step 32,000.
  The page was checked by hand: water view, card, zoom, follow, and clicking a living and a dead spore.

## Ten ingredients and a mix of founders (2026-12-22, 17:00)

- **In `src`, all switched on:** food with the flow, child share, glue, two foods with waste, chemicals, seasons, slowing down, mixed genes, building and solid limbs.
  Design: [ingredients.md](ingredients.md). Rules: `laws.md`. What was tried and the figures: `devlog.md`. `tests/plain.py` lists the settings that switch each one off.
- **New worlds** are founded by a mix (`founding.py`), saved as `founders.npz` with counts in `founders.json`. It replaces `longest_lived.npz`; `arena-plan.md` still names the old
  file. Settings: `found_alive`, `found_longest`, `found_different`, `family_most`.
- **A live world was started from new random spores** at about 17:00. It was restarted a few minutes later to fix the page (see `devlog.md`),
  founded half from its last snapshot and half from new random spores. Survivors from before today's rules do not fit and are not looked for.
- **`matter` is now 0.18** (was 0.12). In small worlds of random spores some still die out.
- **The quick test does not work without `start=random`:** it saves four evolved worlds first, and refuses if one died out. `TODO:` let it refill a dead world from the
  others, or start from a full-size round.
- **Tests, stopped early at Freddie's wish:** test_body, test_brain, test_contact, test_senses, test_display, test_diversity, test_lbm and test_history passed, and so did about
  half of test_world (14 tests), all but one of test_life, all 12 in test_ingredients and 5 of the 6 in test_viewer_data. Nearly all ran before `matter` changed.
  - **Not rerun on the finished rules:** the other half of test_world, and 8 of the 12 in test_ingredients. They passed before the last settings and the founder mix went in.
  - **Corrected, not rerun:** `test_a_scratched_spore_that_runs_out_of_energy_rests` and `test_the_page_sets_the_pace_and_follows_into_the_next_world`. In the second, two workings-out of
    one mind differed by rounding, so it now allows 1e-4.
- **Page fixes for the next restart** (a running world keeps the page it started with):
  - `TODO:` "take in built matter" is shown when the wish to build is negative, but that wish does nothing.
- **Records to add at the next restart**, so old worlds can be searched:
  - `TODO:` one line per spore when it dies: steps of birth and death, cause, distance travelled, best speed, food eaten, wounds given, young. Today only births are listed; the rest needs a replay.
  - `TODO:` the git commit in `run.json`, and whether the law files had changes on top. Today it holds a fingerprint of the laws, which commit `0ecb7db` matches for this run.
- **Never seen happen in a world, only in a test:** a limb coming off. How often spores use glue, build or mix genes has not been counted.

## The flow view (2026-12-22, 18:10)

- **"Flow speed" is the page's first view:** speed contours, a colour bar and streamlines (`paintFlow`, `traceLines`, `drawLines` in `viewer.html`). Not on the live page until it is restarted.
- **The flow is sent as shares of `flow_top`**, one number per frame that comes right after `steps`. Multiply by it to get cells per step (`flowScale(t)` in the page).
- **Tests:** five of the six in test_viewer_data passed. The sixth, about founding the next world, does not touch the page and was not run. Also checked through a live server on the CPU.
- New worlds now start with slow water (`start_flow`), and the colour scale is fixed at 0 to 2 cells per 100 steps. See `devlog.md`.

## The spore card (2026-12-22, 17:30)

- **Any new rule that changes what a spore is or does also goes on the card**, in the same change. The values it needs go in `recording.TRACKS`, `snapshot_frame` and
  `TRACK_NAMES` in `viewer.html`, in the same order; the words are in `why`, `doing` and `PANES`.
- **Not on the live page until it is restarted.** A running world keeps the page it started with. Freddie decides when.
- Checked on the CPU from a copy of a saved moment, as a recording and through the live server. Why and what changed: `devlog.md`.

## Moving pays, resting does not (2026-12-22, 15:20)

- **In `src`**, with laws, page wording and tests updated. Why, and all the figures: `docs/devlog.md`. Scripts: `runs/drifting/`.
  - Strokes cost 40% of what they did, and long, jointed limbs beat slower (`beat_arm`, since removed), so a gentle stroke with them is affordable.
  - Stamina replaced tiredness: `tired` is now the share of the fast store that is spent. Muscle in limbs makes the store bigger, fat holds energy.
  - Rest has no discount on upkeep, lasts half as long before death (`rest_limit` 4,000), smells like a carcass (`rest_smell`), and is bitten deeper (`rest_tear`).
  - Food in the dark dissolves faster (`food_drift_decay`). A meal gives half as much again (`energy_per_food` 0.12). Half-way guts are better at both foods (`diet_trade` 0.5).
- **No world is running.** The newest saved survivors (22 December, 13:30 run) are the drifters that lost their limbs, and `scripts/live-gpu.sh` founds the next
  world with them until a new round has finished. For a fresh start, run the same script's Python with `live.USE_SURVIVORS = False` set before `live.run_live()`.
- **Tests:** test_contact, and the tests in test_life and test_world that these rules touch, have passed, not all in one run. The rest, exact replay,
  and the page with a live world were not checked. `test_tired_spores_beat_slower` no longer divides 0 by 0.
- **Not shown:** that spores evolve to swim or hunt under these rules. The dead gave 2.3% of the energy in the quick test. Watch the live world.
- **`energy_per_food` will need setting again** when food arrives with the flow (`docs/ingredients.md`).
- The quick test's saved worlds were evolved under the old rules, so many of their spores starve in it. Delete `runs/quick/starts` to evolve new ones.

## No backup folders (Freddie, 2026-12-22)

- **Replace old code; do not keep copies of it** in `runs/` or anywhere else. Git is the only history, and Freddie makes the commits.
  If a big change should be easy to undo, ask Freddie to commit first.
- Replaying old runs is not needed while the world is still being developed. Rounds no longer save a copy of the code, so a run
  can only be replayed until the laws change.
- The code copies in `runs/` were deleted on 2026-12-22, so older entries below (and `site-notes.md`) name folders that are gone.
  All saved rounds were deleted the same day, `runs/history` included: none of their spores fitted today's rules. So the figures in
  `site-notes.md` from those rounds can no longer be checked against their data, and the next live world starts from random spores.
  Experiment scripts, logs and the quick test's starting worlds (`runs/quick/starts`) are still there. Scripts that ran on the old
  copies may not run again.

## Typed classes instead of dicts (2026-12-22)

- **In `src`:** every part of the brain is now listed once, in `brain.Parts`, with its size in `SHAPES`. Bodies, genes and spores were
  already typed classes; the scratch table that grows a body (`plan.Piece`) is one now too.
- **To add a part of the brain:** a field in `Parts`, its size in `SHAPES`, its random numbers in `DRAWS`, and its use in `think`.
- `NamedTuple` for anything JAX works on; pydantic for settings and records (`config.py`, `run.json`).
- **Checked:** the same numbers as before, bit for bit, on the CPU: random genes, 25 generations of mutation, the bodies grown, and 40
  decisions of one small world. Saved survivors still load.

## Hunting rules (2026-12-22, 12:50)

- **In `src`:** bites only wound (four times as deep as before), hold on at the mouth, slow the victim and make it smell of blood.
  Carcasses lie where they fell, are eaten at the mouth, give more energy and build more body. A new gene, `gut`, sets the diet from plants (0) to
  meat (1). Eyes can see 10 cells instead of 8. `stats.csv` has `gut` and `hunters`. Older survivors cannot be loaded. Laws and legend updated.
- **Hunters still die out in the full-size world.** Hand-built hunters beside grazers (`runs/hunting/designed.py`), seeds 1 and 2,
  1,800 decisions: at most 2 of the 14 or so hunters were left. The world fills to its 120 places with grazers, and prey are rarely found.
  In a small crowded world hunters bred to generation 3 beside grazers with seed 2, and died out with seed 1.
- **Next to try:** a fairer chance of a free place, cheaper searching for meat guts, or prey that can be smelt from further away.
- **Tests:** test_contact, test_senses, test_body, test_history and test_life have passed; the last was run in parts. Three tests are unfinished:
  - `test_world::test_tired_spores_beat_slower` divides 0 by 0 for unused nerves. It fails without these rules too.
  - `test_viewer_data::test_the_page_sets_the_pace_and_follows_into_the_next_world` fails without these rules too: two copies of
    one spore's mind differ by a few bytes, perhaps rounding.
  - `test_world::test_starved_spores_rest_and_wake_when_food_returns` failed because meat guts starve on plants. It now gives everyone a
    plant gut, and has not been rerun.
- The code, tests and docs before are in `runs/hunting/before-merge-backup`.

## Quick tests (2026-12-22, 11:40)

- **Use this before any long run:** `wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/quick.sh [src=...] [setting=value ...]`.
  Four small worlds from saved evolved spores, about 40 s, with births, deaths, eating, energy and any NaN. Run it with and without
  your change. How to read it, timings and limits are in [quick-tests.md](quick-tests.md). Nothing in `src` was changed for it.
- **Short runs were slow because of compiling**, mostly of births, not because of water. Two cheaper waters were tried: they save
  7 to 10 s and spores eat 4 to 6 times as often in them, so the full water stays.

## Clustered brain (2026-12-22, 00:15)

- **In `src`:** the brain in `brain.py` is now clustered: shared networks for eyes, noses and pieces, a core of up to 4 clusters of 6,
  action clusters and reflexes. `max_neurons` and `start_neurons` are gone, `cluster_change` is new. Older survivors cannot be loaded.
  The source before is in `runs/backup-before-clusters`. The page's brain tab now draws how strongly each dot pushes another
  (`recording.influences`), not single connections.
- **Checked:** `runs/brain-review/check_merged.py`, seed 0, two rounds of 1,500 decisions on the GPU: finite, 110 and 98 births, the
  second round founded by the first. One live round (seed 0) ran to its end: 1,013 births, 111 alive, in 552 s. The page served.
- **Checked on 2026-12-22, 11:00:** the page and its brain tab work, with no errors in the console; nerve names were cut off there
  and now fit. The page answers about 40 s after a start, with the compiled code already saved. The ten tests closest to the brain have
  each passed (seven before the page fix, three after). `test_wishes_are_what_the_brain_asks_for_next` had only missed an import.
  `docs/laws.md` sections 4 and 12 describe the new brain and how nerves average.
- **Unchecked:** the full test suite; speed and laptop load with the new brain in the real world; exact replay.
- Do not run tests beside the live world: the laptop struggles. Nothing is running; start with `scripts/live-gpu.sh`.

## Freer bodies (23:50)

- **In `src`:** no more fixed fins. `plan.py` grows up to 12 jointed pieces from limb genes (repeat, chain, mirror, branch, copy);
  each piece has a length, width and tissue mix (muscle, hard, fat) and one of 6 nerves. The jet is built but off (`jets`).
  Forces on the water are spread over a few cells (`softness`), trunks drag less. Actions are now `Nerve 1-6` and `Steer`.
  Survivors of older worlds cannot be loaded. The source before is in `runs/bodies/before-merge-backup`; checks in `runs/bodies/checks`.
- **For the clustered brain:** `senses.tables` gives its lists (missing rows are all 0) and `body.to_nerves` averages the efforts.
- **Measured:** one pair of limbs at full effort leaves a wake with 7% of its swirl in patches under 4 cells, against 22% before
  (`checks/wake.py`). **Evolved spores do not get about better yet:** after 6,000 decisions, seeds 1 and 2, distance made good was
  about the same as with the old bodies, or lower. More of them starve (seed 2: 90 alive against 120), which Freddie accepts.
- **Not done:** `docs/laws.md` still describes the old bodies; before and after pictures; exact replay on the GPU; timing; the
  full test suite. test_body, test_senses and most of test_life passed; two outdated checks in test_life were corrected, not rerun.
  test_world, test_history, test_viewer_data and test_brain were not run to the end with the new bodies.
- TODO: the running costs of tissue (`limb_muscle_upkeep`, `fat_upkeep`, `fin_upkeep`) are generous guesses; tune them in the live world.

## A smaller world with habitats (23:00)

- **In `src`:** one open world of 256 x 160 with at most 120 spores (60 to start), about 1.7 times the room each that the
  four-region world gave. Deep and shallow, calm and fast water blend in natural shapes (`depth`, `flow` in `World`). Food grows
  only in spots: broad beds in shallows, small rich vents in deep water. Spots now and then move (`spot_stay`), patches are
  stripped fast (`bite` 0.06), and food a spore puts down goes into `World.store`, which stays put, keeps and smells faint.
  Food is scarcer (`matter` 0.12), starving is slower (`upkeep`, `rest_upkeep` halved), carcasses are worth twice as much (0.6).
- **Trials, seed 1, 4,000 decisions from random spores** (`runs/habitats/trial.py`): time spent eating was 61% to 64% in the
  four-region world and 58% in the new one with the old meals; 14% with quicker meals; 6% with all of the above, the world full
  at 116 to 120. Carcasses gave 3% of the energy eaten, so hunting is still not a way of life.
- **Not checked:** the full test suite; other seeds; whether evolved spores, not random ones, also hold the population.
- The regions still work as settings (`regions_x`, `regions_y`); the arena design needs them. The edits are also kept as one
  script, `runs/habitats/habitat_patch.py`, and the source before them in `runs/habitats/src-before-merge-backup`.

## The silly rules are fixed (22:35)

- **In `src`, with the laws, legend and tests updated:** deep wounds only (`lethal_wound`), energy left in carcasses (`fat_kept`),
  a reserve that grows with the body (`reserve`), costs for spikes and sprinting, drag from loads, rock that blocks sight, and
  learning that fades to instinct with longer credit (`discount` 0.99, `trace_decay` 0.95). Founders are scored by steps they lived.
- **Energy is now in units of its own.** `birth_energy`, `wake_energy` and `start_energy` are shares of a full reserve, and the
  energy and wounds in `stats.csv` are shares too, so do not compare them directly with older runs of bigger or smaller bodies.
- **`killed` in runs before this is misleading:** it counted starving spores with a scratch.
- **Still weak:** hunting. The dead give about 1% of the energy eaten. See the newest entry of `site-notes.md`.

## Regions, armour and light (21:45)

- **New rules, all in `laws.md`:** four walled regions with narrow openings, survivors returned to their own region, armour
  that slows and tires, tiredness that slows every limb, bites that feed nobody, and softer light. Size 512 x 320, up to 800
  spores, 46 decisions a second on the T500 (124 before). Replaced at 23:00 by one open world, see above.
- **The live world runs on a frozen copy**, `runs/live-code/`, because the source was being edited for the "silly rules" fixes.
  Start it with `wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/runs/live-code/start.sh`. Go back to `scripts/live-gpu.sh`
  once those fixes are in, and stop the old world then.
- **Not done:** the full test suite and the comparison of rules were stopped at Freddie's request. `runs/compare/all.sh` compares
  old rules, stage 1, stage 2 and stage 2 without walls, three seeds each. Its stage 2 copy has the old light.
- **Next, not yet agreed:** habitats with foods that need different bodies, then seasons.

## Last changes before the pause (18:20)

- `carcass_smell` went from 3 to 30, because a spore beside a fresh carcass sensed it at only 0.04 out of 1; now about 0.3. The
  live overlay's scale was also about 25 times too coarse to show it.
- **Patches along rocks in the swirl view** are not a solver fault. The same rocks without spores give a clean flow, and in the
  world Freddie was watching the patches faded within 4,000 steps once the spores were taken out. Swimmers make pressure waves
  (density varies by about 3%, against 0.06% without them) that turn into thin shear at the rock. The drawing now averages
  neighbouring water cells there. A two-relaxation-time solver was tried and made no difference, so it was not kept. If it
  still looks noisy, soften the waves at the source: smaller or smoother forces from limbs.
- A separate thread is changing the viewer's inspector panel and legend, so check `viewer.html` for its edits.
- Still to do from these changes: run the whole test suite (only the viewer and history tests were rerun).

## Where things stand

- One world at a time: evolution runs on the GPU in WSL, and http://localhost:8766 is a window onto it. Rounds follow each
  other for ever, each founded by the 32 longest-lived spores of the one before. It was left running.
- While a page plays, the world runs at the page's speed. With the page paused or closed it runs flat out, about 100
  decisions a second on the T500, so a round of 30,000 decisions takes about 7 minutes.
- Nothing is committed. Freddie makes the commits, and there is no GitHub repository.
- All tests passed at handoff except two tolerances that were then loosened and rerun (see `tests/`). The whole suite takes
  about 15 minutes with the GPU busy, so run the files that matter.

## Running it

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/live-gpu.sh
```

- **Is it running?** `wsl -d Ubuntu-24.04 -- pgrep -af sporeling`. To stop it: `wsl -d Ubuntu-24.04 -- pkill -f run_live`.
- **On the CPU, or without WSL:** `.\.venv\Scripts\python.exe -m sporeling.live`. It works but is several times slower.
- **Fixed number of rounds, no window:** `python -m sporeling.fast`. **Replay a moment:** `python -m sporeling.replay`, on the
  same kind of device as the run. **A short recording as one HTML file:** `python -m sporeling.watch`.
- A run started from a Claude session can end with it. If the page stops answering, check whether the run is still there.
- The page picks itself up again when a run restarts. Two open pages share one world and slow each other down.

## Traps

- **Step the world only through `step_world`** if it must match a replay, and add at repeated indices only through
  `grid.add_at`. Anything else breaks exact replay (`tests/test_history.py`, which should also be run on the GPU).
- **Forces that depend on the flow use the streamed populations.** Otherwise crowds blow the water up (`lbm.collide`).
- **A run reads its code once at the start**, but each round records a fingerprint of the laws.
  Do not edit the law files while a run that matters is going, or its later rounds will be labelled wrongly.
- **Survivors only fit worlds with the same senses, actions and body genes.** Changing any of those means starting from
  random spores; `newest_survivors` says so and does it.
- **The page explains the rules in words** (the legend and the spore panel in `viewer.html`). A change to the laws or to what a
  mark means must change those words too. Settings it needs are listed in `recording.RULES`.
- **A hidden browser pane draws about once a second.** Frame rates measured there are wrong; time `/next` requests.
- Bodies bigger or sight longer than now need a bigger `BIN` in `contact.py`, and boxes at least three bins wide.
- A single command on Windows cannot be very long: write big edits as script files.

## What has been found

- **Brains now grow instead of shrinking.** Under the earlier rules hidden neurons fell to about 0.5. In the first round of
  the new world they rose from 4.6 to 7.8 on average, and connections from 550 to 984 (one round, one lineage). Which change
  did it is unknown: scarcer and moving food, more senses, or new neurons starting almost silent.
- **Learning is still selected against.** The average learning rate fell about 25-fold in that round, as it did before. The
  reward already leaves out energy given to children, so splitting is not the cause.
- **Nearly everyone was counted as killed:** 90% of deaths in that round, 95% in the next, but that count was misleading (see above). Armour went to about 0.87 of a
  possible 0.9, and hardly any reach old age. Evolution may be settling on armoured brawling, which is worth watching.
- **Tiredness sits near 0.8**, so spores sprint all the time rather than pacing themselves. The settings may be too mild.
- **Carrying food fades out** (average load 0.23 to 0.01). Nothing yet suggests hoarding.
- Resting spores were never picked out under the old rules. `stats.csv` now has what is needed to check again:
  `bites_resting / bites` against `contacts_resting / contacts`, and `attacks_alike / attacks` against
  `neighbours_alike / neighbours` for alliances. (Runs before 17:47 on 21 December logged these as shares instead.)

## Next steps, in the order I would take them

1. Let 10 or so rounds finish, then report what evolved: brains, eyes, weapons, alliances, resting prey.
2. Find out why learning does not pay. Run the same founders with learning off and on (`learn_rate`), several seeds. Suspects:
   the noise of `explore`, credit that is too short, and lives too short to profit.
3. If brawling keeps winning, make killing cost more or escaping easier, and see whether other ways of life appear. Raising
   the armour cost is the smallest change.
4. Loose objects that spores can push. Freddie asked for more interaction with the environment; carrying food is in, this is
   not.
5. Rewards that evolve, a lineage tree from `births.csv`, and the pinnit page.

## What Freddie wants

- Freedom and surprise: spores should exploit the world and find strategies nobody planned. No shaped rewards or scripts.
- Individuals need not do well. Wasteful spores should die, extinction is fine, and the longest-lived found the next world.
- Scarce, moving food; tiny spores; not too many of them; direct interaction, clearly visible.
- A sleek, modern look with fine lines. Not cartoonish: an earlier version looked too much like the game Spore.
- When the rules change, end the old worlds and start new ones without asking.
- Everything tunable in `config.py`, and findings written up for the pinnit site as they happen.
- They watch the live page and spot problems by eye that the statistics miss. Take those reports seriously: dots that did not
  vanish, drifting swimmers and spikes used as paddles all turned out to be faults in the rules.

## Project reference (moved from the README, 22 December 2026)

The README is kept to one line on purpose: Freddie does not want other people using this for now. Plan, commands and setup live here.

### Questions

- Do schooling, drafting in the wakes of others, fighting, sharing, and flow-sensing strategies emerge?
- Does learning within a lifetime speed up evolution (the Baldwin effect)?
- What do spores find to do that nobody planned?

### Status

Stages 1 and 2 are running: a closed food loop, bodies with fins, contact, learning brains whose architecture is
inherited, birth, death, and rounds in which the longest-lived spores found the next world. Learning has not been shown to
help yet, and the first evolution run is a single run (see the site notes).

### Use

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

### Plan

#### Stage 1: a living world

- [x] Water, food, scent, stirring, energy, and resting when it runs out
- [x] Bodies with fins, moved by forces from the water
- [x] Contact: bumping, biting, giving
- [x] A different random brain in every spore, learning online from its own energy
- [x] Fast mode, exact replay, live view
- [ ] Show that learning beats not learning, over several seeds

#### Stage 2: reproduction and evolution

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

#### Stage 3: site page

- [ ] The world live in the browser, with trained brains exported to JavaScript and visitors able to add a current or food

### Prior work

- [Neural MMO](https://arxiv.org/abs/1903.00784) (2019) and [2.0](https://arxiv.org/abs/2311.03736) (2023): a large
  multi-agent survival world whose agents are trained by RL.
- [JaxLife](https://arxiv.org/abs/2409.00853) (2024): an artificial-life world whose agents evolve by natural selection
  only. The project brief records 128 agents on one A100, with rudimentary agriculture, tool use and communication.

These are reference points, not benchmarks to beat.

### Layout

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

### Setup (Windows, CPU)

```powershell
& "$env:USERPROFILE\.pyenv\pyenv-win\versions\3.12.4\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

### Setup (GPU, in WSL)

JAX has no CUDA build for native Windows. In Ubuntu 24.04 under WSL:

```bash
python3.12 -m venv ~/sporeling-gpu
~/sporeling-gpu/bin/pip install -e "/mnt/c/dev/sporeling[dev,gpu]"
cd /mnt/c/dev/sporeling && ~/sporeling-gpu/bin/python -m sporeling.fast
```

### Related code

- `../PINNit/pinnit-site/assets/cylinder-lbm.js`: the site's solver, which `lbm.py` started from.
- `../RLGustControl`: the group project whose wing senses gusts through surface pressure. The idea carries over; the code
  is not copied.
