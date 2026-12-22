"""Looks: changing them, and what they cost."""

import jax.numpy as jnp
import numpy as np

from sporeling.config import WorldConfig
from sporeling.display import change_look, hue_gap, shown_hue, shown_pattern

CONFIG = WorldConfig()


def test_looks_change_slowly_and_only_when_an_awake_brain_insists() -> None:
    awake = jnp.array([True, False])
    look = change_look(jnp.zeros((2, 2)), jnp.ones((2, 2)), awake, CONFIG)
    np.testing.assert_allclose(look, [[CONFIG.look_change * (1 - CONFIG.look_firmness)] * 2, [0, 0]], rtol=1e-6)
    np.testing.assert_allclose(change_look(jnp.zeros((2, 2)), jnp.full((2, 2), 0.3), awake, CONFIG), 0)


def test_shown_colours_and_patterns() -> None:
    np.testing.assert_allclose(shown_hue(jnp.array([0.9]), jnp.array([[0.4, 0.0]])), [0.1], atol=1e-6)
    assert shown_pattern(jnp.array([[0, -1.0], [0, -0.1], [0, 0.3], [0, 1.0]])).tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(hue_gap(jnp.array(0.95), jnp.array(0.05)), 0.1, atol=1e-6)
