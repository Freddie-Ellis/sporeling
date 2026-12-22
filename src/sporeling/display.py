"""How spores look.

A spore is born with the colour in its genes. Its brain can shift that colour and choose a pattern, at a price, and
others can see both. Looks have no effect of their own.
"""

import jax
import jax.numpy as jnp

from sporeling.config import WorldConfig

PATTERNS: tuple[str, ...] = ("Plain", "Spots", "Stripes", "Bands")
ALIKE: float = 0.1  # colours closer than this, as a share of the colour circle, count as alike in the statistics


def change_look(look: jax.Array, wish: jax.Array, awake: jax.Array, config: WorldConfig) -> jax.Array:
    """Move each look, (colour shift, pattern) in [-1, 1], a little towards what its brain wants, if it insists."""
    gap = wish - look
    insisting = jnp.sign(gap) * jnp.maximum(jnp.abs(gap) - config.look_firmness, 0)
    return look + config.look_change * insisting * awake[:, None]


def shown_hue(hue: jax.Array, look: jax.Array) -> jax.Array:
    """The colour others see, 0 to 1 round the colour circle. A brain can reach any colour from any birth colour."""
    return (hue + 0.5 * look[:, 0]) % 1.0


def shown_pattern(look: jax.Array) -> jax.Array:
    """Which of `PATTERNS` a spore wears."""
    count = len(PATTERNS)
    return jnp.clip(((look[:, 1] + 1) / 2 * count).astype(jnp.int32), 0, count - 1)


def hue_gap(a: jax.Array, b: jax.Array) -> jax.Array:
    """Distance between colours round the circle, 0 to 0.5."""
    return jnp.abs((a - b + 0.5) % 1.0 - 0.5)
