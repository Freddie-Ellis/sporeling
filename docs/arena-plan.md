# Plan: the arena

21 December 2026. A design only: nothing here is built, and building waits until the environment changes settle.

**Two parts will move.** Bodies are being changed from six fixed slots to any number of joined pieces, and a clustered built-in brain
has been tried on toy jobs. Neither is in the world yet. Sizes marked "agreed" come from the thread building the new bodies; the
example file shows the old bodies and brains.

**The idea (Freddie):** anyone can clone the repo, set up their own environment, evolve spores in it, and enter them against
other people's in a hunger games. The last lineage alive wins.

## In short

- **An entry is one text file** of up to 8 spores: their body genes and brain connections, by name. It holds no code. About
  200 KB for 8 of today's spores.
- **Or bring your own brain** of any design, as long as it takes the standard inputs and gives the standard outputs. It comes as
  a second file, still without code. See [Bring your own brain](#bring-your-own-brain).
- **People train however they like.** Only the genes are entered, so the settings used to evolve them do not matter.
- **A match is an ordinary world** with equal teams, no mutation, and light that shrinks until nothing grows.
- **Every team plays from every starting position** on each seed, so nobody wins by where they were dropped.
- **Rules are frozen for a season.** Entries carry over to the next season where names still match.
- **The world's laws need no changes for this**, though the code must let the brain be swapped. I ran two small trial matches on an old run's own code (see the end).
- **The current work should keep five things possible**, listed under [What to do now](#what-to-do-now).

## What an entrant does

1. Clone the repo and change `config.py`: scarcer food, more rocks, stronger bites, whatever they think makes good fighters.
2. Evolve with `python -m sporeling.fast`. A GPU helps; the CPU works but is several times slower.
3. Export a team. By default this takes the 8 longest-lived spores of the last round; they can pick others.
4. Practise locally against published entries, with the season's real arena settings.
5. Submit the file. Once the code is on GitHub, that can be a pull request that adds one file to `entries/`.

A handwritten or otherwise trained file is allowed too. Nobody could tell the difference, and the limits are the same.

**What gets entered is what a spore was born with, not what it learnt.** Saved survivors hold birth connections only. Spores
still learn during a match, using their own inherited learning rate. Someone who wants learning passed on can train with
`inherit_learnt` above 0.

## The entry file

### What is saved today, and why it is not enough

Each round writes `longest_lived.npz`: the genes of up to 32 spores. That is the right content in a fragile form. It is a list
of unnamed arrays, checked only by their number and shape. It does not say which laws, senses or settings it came from, so if two
senses swapped places, an old file would load without complaint and every brain would be wired wrongly.

### Format

Plain JSON, checked with Pydantic, which the project already uses.

```json
{
  "format": 1,
  "season": "2027-1",
  "team": "Reef Goblins",
  "author": "someone",
  "spores": [
    {
      "body": {"radius": 1.6, "length": 1.99, "armour": 0.88, "fin_size": [0.8, 0.8, 0.0, 1.2, 1.1, 0.0], "...": "..."},
      "neurons": ["n1", "n2", "n5"],
      "connections": {"Fin 1": {"Food smell 1": 0.42, "n2": -1.3}, "n1": {"Hunger": 0.9}},
      "learn_rate": 1.7e-5, "explore": 0.025, "hue": 0.34
    }
  ]
}
```

- **Connections go by name.** Brains of different architectures then need no special handling: list the neurons and connections
  that exist. `SENSES` and `ACTIONS` already give every input and output a unique name.
- **New bodies are entered as recipes.** The new genes (`Recipe`) describe how a body grows: up to 6 limb genes, each able to make
  several pieces. The file holds the recipe, by gene name, and the world grows the pieces from it.
- **Brains then refer to kinds, not numbered parts.** "Fin 1" is no longer a fixed thing, so a brain that treats all pieces alike names
  what it reads ("piece: sharpness"). Until such a brain is adopted, the built-in one is wired to "Nerve 1" to "Nerve 6" and "Beat 1"
  to "Beat 6". Those are new names, because the old "Fin" and "Limb" meant something else.
- **Nothing is lost.** Writing real survivors' connection strengths as text and reading them back gave exactly the same numbers.
- **Size:** 186 to 212 KB for 8 spores and about 0.7 to 0.8 MB for 32, from four saved rounds. A brain using every possible
  connection would take 8 spores to roughly 0.9 MB, so a 1 MB limit fits everyone.

### Room for new brain genes

The clustered brain would add two genes. **Freddie has not picked it yet.** If it is adopted:

- each core neuron gets a memory speed. The value that matches today's brain is "forgets at once"
- each neuron gets a number for how much it learns. The value that matches today's learner is 1, the spore's full rate
- its connections are listed under the part of the brain they belong to, such as "eye" or "core"

These defaults fill in a file that lacks the genes. They cannot turn a brain of the old design into a clustered one, because the
wiring itself differs. The new bodies are the same: spores saved with old bodies cannot be loaded. Neither does harm if the first season starts after both
are settled, as no entries exist yet.

### Checks on every submitted file

The file comes from a stranger, so it is read as data and refused if anything is off:

- under 1 MB, valid JSON, no unknown fields, 1 to 8 spores, every number finite
- every body gene within the limits in `body.py`. Without this, someone could enter a spore of radius 50
- whole-number genes that point at something (which limb a limb or nose grows on, which nerve drives it) must point at one that
  exists
- connections within ±4 (`WEIGHT_LIMIT`), learning rate and exploration within their limits, and no more than `max_neurons` neurons
- connections only between names that exist
- team and author names short and in plain characters, and escaped wherever a page shows them

## Bring your own brain

Freddie's idea, 21 December 2026: the brain's design is the entrant's to change too, whatever its shape, as long as inputs and outputs
match. The built-in brain stays the default, so nobody has to design one.

### What goes in and out

A brain is one function, called at every decision:

| | Name | Size | What it is |
|---|---|---|---|
| In | body senses | set per season | What the whole spore feels, such as hunger, wounds and smell levels, by name |
| In | pieces | 12 rows of 16 (agreed) | One row for each piece of the body, see below |
| In | eyes, noses | a row each | What it reads, which way it faces, and whether it exists |
| In | reward | 1 | Energy gained or lost since the last decision, as the built-in brain gets |
| In | noise | one per action | Fresh random numbers, for brains that like to vary their actions |
| In | passing memory | up to 10,000 with the next | What is on its mind. Whatever it wrote last time; zeros at birth **and after resting** |
| In | lasting memory | see above | What it has learnt. Whatever it wrote last time; zeros at birth only |
| Out | body actions | set per season | Such as mouth, grab, divide and the new steer, by name, cut to between -1 and 1 |
| Out | piece efforts | 12 (agreed) | How hard each piece beats, -1 to 1, in the same order as the rows coming in |
| Out | both memories | same as in | Handed back at the next decision |

- **Bodies vary, sizes do not.** There are always 12 rows for pieces. Rows without one read 0, and efforts for them are ignored. So
  one brain works on any body.
- **Shared nerves:** pieces driven by the same nerve have their efforts averaged by the body, so a brain cannot always move each one
  alone. The body has 6 nerves.
- **Why two memories:** a spore that rests wakes with a clear head but keeps what it learnt. The world cannot tell which numbers
  are which, so the brain sorts them itself. Either kind may be left out. A resting spore's brain is not run.
- **The noise comes from the world**, never from the brain, so that matches can be replayed exactly.
- **An output that is not a number counts as 0.** Otherwise one broken brain could spread through the water and ruin the match.
- **No other information.** A brain is not told its team, its place or the time.

**One row for a piece**, every number within -1 to 1 (agreed, not coded yet):

| Number | What it is |
|---|---|
| 1 | Whether it exists |
| 2, 3 | Direction from the trunk's middle to its tip, as cosine and sine. Straight ahead is 0, left is positive |
| 4 | Distance to its tip, as a share of the furthest a limb can reach (about 5.7 cells) |
| 5, 6 | The way it points, as cosine and sine |
| 7 | Joints between it and the trunk, divided by 4 |
| 8, 9 | Length (divided by 2.5) and width |
| 10, 11, 12 | Muscle, hard stuff, fat. With hollow (15) they add up to 1 |
| 13 | Sharpness |
| 14 | Where it is in its beat, as a sine |
| 15 | Hollow: the share that is a water jet. 0 in worlds with jets off |
| 16 | How full of water it is. 0 in worlds with jets off |

A piece always comes after the one it grows on, but the row does not say which that is.

### Learning during a match

Allowed, in any way the entrant likes, without a special feature. Reward goes in and memory is free to use, so a brain can keep
changing connection strengths in its memory and apply its own learning rule. The weights in the file itself never change. A
child gets the same file and blank memory, so what its parent learnt is not passed on, as in the world now.

The built-in learner would fit the same mould, with strengths as lasting memory, and credit and neurons as passing memory: about 8,500
numbers at most today, and 7,279 for the clustered brain. Learning from a stored replay of past moments would not fit: 1,000 moments
alone take about 100,000 numbers per spore.

### The file

**ONNX**, a common format for trained networks that PyTorch can export directly. It describes a fixed list of calculations, not a
program. A stranger's Python file or PyTorch `.pt` file is never opened, because those can run code.

An entry is then `team.json`, with bodies as before and each spore naming its brain file, plus up to 8 `.onnx` files. In one
team they share a design and differ only in weights. That keeps a match to at most four designs.

ONNX files are not safe by themselves, so they are read strictly:

- **Only listed operations:** arithmetic, matrix products, common activations, softmax, normalising, joining, slicing, reshaping,
  comparing and choosing. That covers plain, recurrent and attention networks. No loops, branches, random numbers or custom
  operations.
- **No links to other files.** ONNX lets a model keep its weights elsewhere, and the official library has had several
  security holes there ([2025](https://nvd.nist.gov/vuln/detail/CVE-2025-51480),
  [2026](https://nvd.nist.gov/vuln/detail/CVE-2026-34447)). Files are read as bytes, never following links.
- **Fixed sizes, finite weights, and the limits below**, all checked before anything runs.

Our own short translator then turns the listed operations into JAX. JAX's own export format was the alternative. It handles
anything written in JAX, but an exported function
[cannot be run for many spores at once with `vmap`](https://docs.jax.dev/en/latest/export/export.html), and checking a stranger's
file would be harder.

### Fair size

Two limits, because one stops cheating and the other makes the choice interesting:

1. **A hard cap**, so a match fits the GPU: 10,000 weights, 10,000 numbers of memory and 100,000 multiplications per decision. For
   scale, brains in the runs of 21 December averaged 780 to 940 connections with room for 4,218, and the clustered brain has room for 3,627.
2. **Bigger brains cost energy**, as they do in the world now. Charged like a connection today (`brain_cost`), 10,000 weights
   would nearly double the running cost of a typical large body: 2.0e-4 a step on top of 2.6e-4 for a trunk of radius 1.6. A big
   brain has to earn its keep.

The energy charge should count multiplications, not weights. Otherwise a brain could keep its weights in memory and think for free.

It also means that a network shared by all eyes costs more on a body with more eyes, which seems right.

TODO: set the charge so that the built-in brain pays what it pays now, and set the cap by timing four full-size brains on the T500.

### Running different brains in one world

Each design runs for its own team, and every spore gets its actions from its team's brain. Spores of one team run together as they do
now. In a test, a plain, a recurrent, an attention and a self-rewiring brain ran side by side for 400 places. On the CPU a decision
took 18 ms for four brains of 2,400 to 8,300 weights, against 5 ms for the built-in one. At 50,000 to 71,000 weights it took 262 ms,
which is why the cap is well below that. **This tested only the brains, not a match with them.**

### Training one

The clone needs a clear place to plug in a brain: how it starts, how it decides, and how a child's copy is changed. The simplest
change, nudging every weight a little, works for any design, so evolution runs on it at once. People can also train in their own
way and only use the world to test. Two or three example brains should come with the repo.

Brains written in JAX need a converter to ONNX, such as [jax2onnx](https://pypi.org/project/jax2onnx/). TODO: check that it works with
the project's JAX version (0.12.2); the newest pairing I found stated was 0.8.2.

### One table or two?

Built-in and custom brains start in one arena, with the leaderboard marking which is which. If custom ones always win, split them
into two leagues.

## When the world's rules change

**Within a season, nothing changes.** A season is a tagged version of the code, one arena settings file, a JAX version and the
machine that runs official matches. The laws' fingerprint is recorded but cannot define the season alone, because it also
changes when someone edits a comment.

**Between seasons, entries are converted by name:**

| Change | What happens to an old entry |
|---|---|
| New sense | Works; the brain has no connection to it |
| Sense or action removed | Its connections are dropped, and the converter says which |
| New action | Works, but the action is driven only by the spore's random variation, so it may do odd things |
| New body gene | Gets a neutral value, written down when the gene is added |
| Gene limits changed | Clipped to the new limits |
| A setting or law changed | Loads as it is, but may play worse |

Custom brains convert the same way, because `team.json` lists the senses and actions they expect: a removed sense reads 0, a new
one is not passed in, and a new action stays at 0.

A converted entry is a veteran: welcome, with no promise that it is any good. Results never carry over between seasons.

**One rule makes this work: a name never changes its meaning.** If "Food smell 1" starts to measure something else, it needs a
new name.

## The match

| Rule | Proposal | Why |
|---|---|---|
| Teams | 4, with 32 spores each | Enough for a free-for-all; 128 is close to the 150 a world starts with now |
| Filling a team | An entry's spores repeated until there are 32 | A one-spore entry is as numerous as an eight-spore one |
| Start | Equal energy **and equal body matter**, scattered at random | See the first trap below |
| Mutation | Off | What you enter is what fights, and children are true copies |
| Strangers drifting in | Off (`min_spores` 0) | Only entrants |
| Learning | On: at each spore's own rate, or however a custom brain does it | It is part of what was entered |
| Food | Light shrinks in stages, then goes out | Forces an ending, like the closing circle in a battle game |
| Winner | Last team with a living spore, dormant ones included | The idea as Freddie put it |
| Places | By the order in which teams die out; teams that die in the same decision share a place | Second is worth more than fourth |
| Time limit | 30,000 decisions; survivors then ranked by number alive | A backstop. With no light, energy runs out by itself |

**Seeds and rotation.** Each seed is played 4 times with the teams moved round one position, so each team gets each set of starting
places and ages once. Seeds are drawn after entries close, so nobody can train for them. The 4 matches of one seed are not
independent, so results are averaged per seed first, and the seeds are what counts as evidence.

**Time.** The 256 x 160 world ran at about 100 decisions a second on the T500, so a match that runs to the limit takes 5 minutes there,
and 4 teams over 5 seeds (20 matches) at most about 1 hour 40 minutes. The new 800-place world took 23 ms a decision with the card
partly busy, which would make that nearly 4 hours, so the arena should use a smaller one. Entries beyond 4 play in drawn groups, which makes a season an overnight job.

### Traps

- **Big bodies start with more.** A founder starts at half its *own* full body, so armoured teams get more matter for free: in the
  trial, 18.1 against 13.9 for the same number of spores. The arena must set body matter itself after creating the world, and take
  the difference from the nutrients so that the total stays right.
- **Room is limited.** The world holds `n_spores` at most. A team that breeds fast could fill every place and block the others'
  births. Leave plenty of room and log whether a match ever fills up.
- **Hiding may win.** "Last alive" can reward sitting still. That is a fair strategy, but dull to watch if everyone does it. If so,
  shrink the light faster before inventing rules against it.
- **Colour is not a team badge.** Colours are inherited and brains can change them, so a team could imitate another. That should
  stay legal, because it is a good trick. The viewer needs its own marking for teams.
- **Results are exact only on the same kind of machine.** The flow is chaotic, so another GPU gives a different match from the same
  seed. Official results come from one machine, and practice results will differ. Many seeds are what make a ranking mean anything.

## Knowing who belongs to which team

The world does not need to know. Every spore has an id and its parent's id, and founders are numbered in order, so a watcher
outside the world can look after each decision and give each newborn its parent's team. In the trials this identified every one
of the 335 children. `births.csv` is not enough for this, because it leaves out spores that die before the next statistics.

## Leaderboard and the pinnit page

- Every match keeps its seed, entries, places and number alive over time, plus snapshots, so any moment can be replayed.
- The leaderboard shows average place, share of matches won and the number of seeds behind them. A chess-style rating can wait
  until there are enough entries to need one.
- The best matches go on the page as recordings, in the format the [site plan](site-plan.md) already describes, with one extra
  number per spore for its team.

## What to do now

None of this needs arena code. It keeps the door open while the environment changes.

1. **Never give an existing name a new meaning.** Senses, actions and body genes can be added, removed or reordered freely, but a
   changed one gets a new name. Pieces of a body need no names, but their kinds and readings do.
2. **Keep light adjustable through numbers in `config.py`** that do not change the shape of anything in the world, as `sun_size`
   and `food_growth` are now. The arena shrinks food by continuing the same world with different settings.
3. **Keep world size and regions as settings**, including the option of a small world with no regions. Matches need to be quick and
   the start even. If founders go to set regions, let the caller choose who goes where.
4. **Keep `id`, `parent`, `mutation` 0 giving exact copies, and `create` accepting founders.** The arena is built on these.

5. **Keep the brain behind one clear boundary:** senses, where the body's pieces are, reward, noise and the two memories in; actions and memories out. Nothing else in the world
   should reach inside a brain, apart from a figure for what it costs. Today `world.advance` calls `decide` in one place, which is
   close, but brain internals are also used directly in `world.py` (clearing on rest, energy cost), `life.py` (birth,
   `inherit_learnt`), `history.py` (statistics, births, checking founders), `recording.py`, `live.py` and `viewer.html`.

The log of deaths that the site plan asks for would also give the arena its kill counts.

## Building it, later

| Step | Work | Done when |
|---|---|---|
| 1. Entry file | Export, checks, import | A survivor goes out and comes back identical, and bad files are refused |
| 2. Match | `python -m sporeling.arena`: teams, rotation, shrinking light, results | Two copies of one entry win equally often over many seeds, which shows the match is fair |
| 3. Own brains | Pluggable brain, ONNX checks and translator, example brains | The built-in brain gives the same actions through the plug, and a PyTorch network plays a match |
| 4. Watching | Team marking and a count of the living per team in the viewer | You can follow a match by eye |
| 5. Season | Arena settings, tag, `entries/`, leaderboard | Someone else enters a team from a fresh clone |

Steps 1 and 2 can start once the environment's senses, actions and body genes settle. Step 3 also waits for the brain and learning
review, and needs the `onnx` package, a new dependency to agree with Freddie. Step 5 needs the code on GitHub.

## Decided by Freddie, 21 December 2026

- **No mutation during a match.** What you enter is what fights.
- **Four teams in a match.**
- **Any brain design is welcome**, as long as it takes the standard inputs and gives the standard outputs.

## Still open

TODO: how fast the light should shrink. Settle it by trying a few schedules on the finished environment: teams should drop out
one by one, not all in the last stage.

## Where the numbers come from

- **Entry sizes:** `longest_lived.npz` of `20261221-182315-seed0` round 4 and `20261221-174727-seed0` rounds 1 to 3, written as JSON.
- **Trial matches (real; a check that it runs, not a result):** one seed, played twice with the two teams' positions swapped. World
  of 128 x 96 with 2 suns, 20 spores a side, on the CPU, using the code saved with `20261221-182315-seed0` round 4. The teams were 4
  survivors of that round against 4 of `20261221-171520-seed0` round 1, which had evolved under slightly older laws.
  - Founders were exact copies, the light was shrunk without touching the code, and total matter stayed at 3,072.
  - The first team won both, after 2,705 and 2,554 decisions, in the second light stage. It also started with more matter,
    because equal matter was not applied yet.
- **Brain timings:** one run on the laptop's CPU, random weights, the same saved code as the trial matches. Not measured on the GPU.
- The scripts were throwaway and are not kept.
