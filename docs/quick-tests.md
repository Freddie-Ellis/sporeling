# Quick tests (22 December 2026)

One command that says in about 40 seconds whether a change to the rules breaks something or shifts how spores live:

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/quick.sh
```

Add `setting=value` for any field of `WorldConfig`, and `src=runs/some-copy/src` to test another copy of the rules. Its own
settings are `decisions` (1500), `seeds` (4), `start` and `water`. Stop the live world first.

It runs four worlds of 160 x 128 with up to 60 spores and 10 sunlit spots, half as many as the real world, side by side and prints births, deaths by cause, time awake and eating,
speed, where energy comes from, and any number that is not finite. Each result is kept in `runs/quick/results`.

- **Always run it twice, with and without the change.** The seeds differ a lot (11 to 24 births), so compare seed by seed.
- **It cannot show evolution or variety**: 1,500 decisions is a fifth of an average life.
- **Starts:** worlds evolved for 4,000 decisions are kept in `runs/quick/starts`. If a change alters what a world or a spore
  stores, new ones are made, once (161 s here, compiling included). After a change that keeps the sizes but matters for
  evolution, delete that folder. Settings that only act when a world is made, such as `matter`, get new worlds founded by the
  saved spores; compare those with a run with `start=founders`.
- **Runs cannot be replayed**, as the arithmetic is ordered differently. Over 400 decisions from the saved worlds, single decisions
  matched `rules.advance` to 3e-8 and all 13 births agreed (`runs/quick/same.py`).

## Where the time went (T500, JAX 0.12.2)

- **Compiling, not water.** With the new bodies and brain, a small test spent about 20 s compiling the making of a world and
  50 to 65 s compiling a decision before its first step.
- **Births were nearly all of it:** 40 s, against 7 s for the rest of a decision. The quick test compiles births apart, at the
  same time as the rest, and keeps both on disk (`~/.cache/sporeling-quick`). A changed `food_growth` or a changed line in
  `world.py` then cost 7 s of compiling. A change to births, genes or body growth still costs about 45 s.
- A run of 41 s is 7 s starting, 6 s tracing, 1 s loading compiled code and 28 s running (about 19 ms a decision for 4 worlds).
- Tried without gain: another random number generator (`rbg`), and less XLA optimisation.
- Shares of a decision before the clustered brain (256 x 160, one noisy pass): water 27%, swimming 25%, contact 17%, food and
  smells 10%, births 9%, brains 6%, senses 5%, light 4%. Not repeated since. Recording was never timed.

## Cheaper water

Same four saved worlds, 1,500 decisions, one run each:

| Water | Running | Time spent eating (each seed) | Births | What it loses |
|---|---|---|---|---|
| full | 28 s | 1.9% (1.2, 2.5, 1.7, 2.0) | 16.0 | |
| `simple`: pushes linger and spread | 21 s | 11.2% (5.5, 15.8, 9.0, 14.5) | 14.5 | pressure, and water carrying its own swirls along |
| `drift`: only the slow current | 18 s | 7.4% (3.5, 9.0, 6.7, 10.4) | 15.2 | all wakes and pressure |

**Keep the full water, in tests too.** The cheaper ones save 7 to 10 s of about 40, and every seed ate several times as often.
Why is not known; a guess is that wakes scatter food. They are only of use where the water cannot matter. Fewer water steps
or a coarser grid were not tried, since water is too small a share for them to help much.
