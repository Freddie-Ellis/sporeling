# Plan: Sporeling on the pinnit site

Second version, 21 December 2026, evening. A plan only: nothing here is built. The first version was built around a world
computed live in the visitor's browser. Freddie has since said that is not needed if it is too heavy, and has set the aim: an
open-ended ecosystem with many species, and a striking page.

## In short

- **Recorded worlds, drawn live.** The page downloads a recording of where every spore was, not a video. The existing
  viewer draws it, so visitors can still zoom, follow a spore, click it, rewind and change what is shown.
- **Nothing is simulated in the browser.** The world can be as large and its rules as rich as the GPU allows, and rule changes
  need no work on the page: a new run only needs exporting again.
- **It is small.** About 0.45 MB for 20 seconds on the page, estimated from a real recording.
- **"What if?" replaces the live tools.** The same moment is run on twice, once with food dropped or the water pushed, and the
  page shows both futures side by side.
- A live world stays possible as a later extra. The page does not depend on it.

## Ways to show the world

| Way | Looks | Visitor can | Cost to visitor | Copes with bigger worlds and new rules | Verdict |
|---|---|---|---|---|---|
| Video clip | Fixed zoom, compressed fine lines | Play | Light | Yes | Homepage card, sharing and fallback only |
| **Recording, drawn live** | Sharp at any zoom | Zoom, follow, inspect, rewind | About 0.45 MB per 20 s; drawing only | Yes: export again | **The page is built on this** |
| **Two recorded futures** | Same | Choose what happens and compare | Two recordings | Yes | **The interactive piece** |
| Live world in the browser | Same | Change anything | A processor core throughout; doubtful on phones | No: every rule change must be ported and tested again | Later, optional |

Why not live now: rough tests of plain JavaScript on the i7 laptop took 44 to 68 ms per decision for a 256 x 160 world with 100
spores, before counting contact, sight or births. Half the viewer's normal speed needs 41 ms. The world is about to get larger
and its rules are changing, and each makes this worse.

## Page content

Order follows the other project pages: `p-hero dark`, `specs`, then `p-sec` sections.

1. **Hero.** One recording filling the screen. It opens close on a single spore, fins beating, then pulls back until the whole
   world is in view. Then the visitor can take over: zoom, follow, click. It loops with a visible cut, labelled "recorded".
2. **The species.** One card for each kind that evolved, its creature drawn from its genes by the viewer's own code: what it eats,
   how it moves, where it lives, how many there were. *This is the centre of the page, and depends on several kinds evolving.*
   If they do not, the section shows what evolved and says so.
3. **Scenes.** Four to six short recordings of moments worth seeing, each with a sentence. The runs already log candidates
   (most biting, most gathered together, fewest alive); Freddie picks by eye.
4. **What if?** See below.
5. **Family tree.** Who descends from whom across worlds, coloured by inherited colour. Hovering draws the body.
6. **How it works.** Five or six laws, one small figure each: equal and opposite pushes, food from light, matter going round,
   senses, inheritance.
7. **What evolved.** Variety, population, body traits and causes of death over the rounds. Every caption gives run and seed.
8. **What didn't work.** Already in [site-notes.md](site-notes.md): the world that blew itself up, food nobody could finish, learning
   that does not pay, everyone becoming an armoured brawler.

The homepage gets a new row, P/05, with a clip like the other cards.

Wording to be careful with: the brains so far are **evolved more than trained**, since evolution has turned learning almost
off. Say what is true of the featured run when it exists.

### What if?

A snapshot holds the whole world, so the same moment can be run on more than once:

- as it happened
- with food dropped in one place, taken from the nutrients in the water so that matter still adds up
- with a push to the water
- perhaps with one hunter removed

**A trap:** the flow is chaotic, so *any* change, however small, leads to a different history. Two futures alone would prove
nothing. So each choice also gets a control with a meaningless nudge, and any claim about cause needs several repeats. The page
can say this outright; it is a good point in itself.

### Small extra: dye

Visitors could drop dye and see the recorded water carry it. It is cheap and honest, as long as the caption says that the dye
does not affect the spores.

## The recording format

`python -m sporeling.watch` already writes a page with everything in it, 21.8 MB for 240 frames (10 s at the viewer's normal
speed, 20 s at half speed). Most of that is detail nobody sees. I repacked that recording (256 x 160, 137 to 184 spores alive):

| Part | How | Size |
|---|---|---|
| Positions and headings | every 2nd frame, as changes from the frame before | 66 KB |
| Limb angles | the same | 109 KB |
| Energy, wounds, size, colour, bites and stabs | the same | 16 KB |
| Food and carcasses | every 8th frame | 40 KB |
| Swirl and flow | every 8th frame, half detail | 108 KB |
| **Total, compressed** | | **about 340 KB**, or 450 KB as text in a `.js` file |

Not checked yet: how it *looks* after repacking, which decides whether these savings stand. Bodies and brains of spores that can be
clicked come on top; brains are only needed for a few chosen spores. Size grows with the number of spores and, for the last two
rows, with the area.

Three savings if needed: rebuild limb angles from each limb's beat instead of storing them; leave them out in scenes shown from
afar; drop the flow where swirl is not shown.

**Budgets:** hero under 1.5 MB, which is roughly a minute at half speed; other scenes load only when scrolled to; drawing under 8 ms a
frame (about 3 ms measured in the viewer now); paused when off screen. For scale, the RL page already loads a 5.6 MB data file.

## Architecture

```
featured run: snapshots, births, statistics, its own copy of the code
   |  python -m sporeling.export_site        settings at the top: run, scenes, choices for "what if?"
   v
pinnit-site/assets/data/sporeling-*.js       one file per scene, plus species, tree, statistics
   |
   v
assets/sporeling-view.js                     the drawing, taken from viewer.html, without its panels
assets/sporeling-page.js                     scenes, species cards, tree, charts
projects/sporeling.html
```

- Data is in `.js` files, not JSON, so the site still works opened straight from disk, as its other pages do.
- The exporter recomputes scenes with `replay_world`, so any moment of a kept run can be recorded later at any detail. This needs
  **the run's own code, the same JAX version and the same kind of GPU**, so record its scenes before the laws change: runs no longer keep a copy of their code.
- One viewer, not two: the site's copy should be made from `viewer.html` by the exporter, so that they do not drift apart. The
  clicked-spore panel is being reworked (`runs/wip-spore-panel`); wait for that before taking a copy.
- Reduced motion: a still and a play button. No JavaScript: a still.

## What the runs should record

For the environment work, so that the featured run has what the page needs. None of it touches the laws.

1. **Deaths:** id, step, cause, children, food and carcass eaten in its life. `births.csv` has no deaths, so nobody's life can be
   told from it. This is the important one.
2. **Region** at birth and death, once there are regions.
3. **Trunk length, eyes and noses in `births.csv`**, which now leaves them out, so that species can be told apart by whole bodies.
4. **Which spores founded the next world.** It can be worked out today by matching radius and colour (it worked for all 32 in
   each of the three rounds I checked), but returning founders to their own regions may break that.

"Species" also needs a rule. `sporeling.diversity` measures *how many* kinds there are without deciding where one ends; the cards
need actual groups. TODO: cluster by body and diet together on the first run with lasting variety, and check that the groups
persist over time before calling them species.

## Phases

| Phase | Work | Done when | Needs |
|---|---|---|---|
| **1. One scene** | Exporter for a single scene, viewer cut down for the site | A scene under 1 MB looks as good as the viewer, in Chrome, Firefox, Safari and on a phone | Any run. Can start now |
| **2. Hero and layout** | Opening zoom, page skeleton, placeholder text marked TODO | Freddie likes how it looks | Phase 1 |
| **3. What if?** | Branch a snapshot, controls, side-by-side view | It shows a difference worth showing, or is dropped | Phase 1 |
| **4. Featured run** | Choose the run; species, tree, charts, scenes | Every number traces to the run | The new environment, with lasting variety |
| **5. Publish** | Homepage row and clip, final text; Freddie commits and publishes | | Phases 2 and 4 |

Phases 1 to 3 do not depend on how the environment turns out: their recordings are stand-ins, replaced by one command in phase 4.

## Risks

- **No lasting variety.** The species section is the page's centre and cannot be faked. Everything else still works without it.
- **A recording feels less alive than a live world.** Answered by the quality of the drawing, following and "what if?".
- **Lost replays.** A driver, JAX or laptop change could make old runs impossible to recompute. Export the chosen scenes at high
  detail as soon as a run is chosen.
- **The site is mostly uncommitted.** When I looked, its git history held one commit, with `projects/`, `assets/` and `tools/`
  untracked. Commit before adding to it.

## Decided, and still open

- Freddie's name on the page: yes. Code on GitHub: yes, eventually. Until then the page has no code link.
- Which run to feature: decided by looking, once the new environment gives lasting variety. No freeze of the laws is needed.
- "What if?": yes (Freddie, 21 December 2026). Try it in phase 3, and drop it if it is dull.
- Nothing is waiting on Freddie. Building starts when they say so.

## Possible later addition: arena matches

The [arena](arena-plan.md) is a separate plan for matches between evolved teams. Its recorded matches could go on this page later.
They would use the same recording format, plus each spore's team. The page does not depend on it.

## Later, if wanted: a live world

Findings from the first version, under the rules of 21 December before the environment work:

- Births must run too: a spore lived about 6,500 steps on average, 16 s at normal speed, so a world without births soon empties.
- A smaller world of 192 x 120 took 20 to 36 ms per decision in plain JavaScript, so it might run at half speed. Compiled code
  took the water and smells from 18 to 33 ms down to 8 to 9 ms (native Rust standing in for WebAssembly, which was not tested).
- `cylinder-lbm.js`, the site's old solver, is on no page now and could be the starting point.

These timings came from throwaway programs on a laptop that was 56 to 59% busy, in Node rather than a browser. They cover the
heaviest loops only. Use them for planning, not on the page.

## Where the sizes come from

`runs/watch/replay.html` of 21 December, 17:23, repacked with gzip by a scratch script that was not kept. One recording, made
under rules that are now changing.
