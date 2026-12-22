# CLAUDE.md

## Project
A 2D lattice-Boltzmann world in JAX whose spores learn by RL within a lifetime and evolve across generations, later
shown live on the pinnit site. `docs/handoff.md` holds the plan and status, `docs/laws.md` the laws of the world.

## What the user wants from the world
- As much freedom for the spores to explore and find their own strategies as possible: no reward shaping, no scripted
  behaviour. The only reward is a spore's own energy.
- Spores stay tiny. Brains evolve their own architecture.
- Every environment number is tunable (`config.py`). Food is scarce. Individual spores need not do well: wasteful ones
  should die, and if everything dies the longest-lived found the next world.
- Easy to follow by eye. A fast mode without rendering, and a mode to watch.
- When the rules change, stop old live worlds and evolution runs and start new ones. Keep their saved results.
- Document as you go for the pinnit site.

## Code structure
- Python 3.12, venv in `.venv` (Windows, CPU), package in `src/sporeling/`. GPU runs use `~/sporeling-gpu` in WSL.
- Everything in `world.advance` must stay deterministic: replays recompute the past (`history.py`).
- Forces that depend on the flow are worked out from the streamed populations (`lbm.collide`); see its docstring.
- A change to the laws changes `docs/laws.md` and has a test.

## Libraries
- JAX for the world and the agents, NumPy, Pydantic for configs. Polars (never Pandas) if tables are needed.
- Ask before adding new dependencies.

## Rules
- All Python code must be fully type hinted.
- No argparse in runnable scripts. Put a labelled settings block of constants near the top, do the work in a typed
  `run_*()` function, and call it from `if __name__ == "__main__":`.
- Mark every uncertain value or pending decision with `TODO:` and what would settle it.
- Never fill in data we don't have. Every reported number comes from a run that exists, with its seed; one seed is
  reported as one seed.
- Check physics changes against an exact or published result in `tests/`.
- Don't copy code from `../RLGustControl` (group project).
- Don't commit or push; the user does that.

## Site notes
- When a run, figure or finding would suit the pinnit page, add a dated entry to `docs/site-notes.md` with its source, the
  command that regenerates it, and whether it is real or illustrative. Record what didn't work there too.
