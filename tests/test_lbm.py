"""The flow solver against exact results."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

from sporeling.lbm import FlowConfig, equilibrium, moments, run


def taylor_green(n: int, speed: float) -> tuple[jax.Array, jax.Array]:
    """Velocity of a periodic array of vortices, an exact decaying Navier-Stokes solution."""
    k = 2 * np.pi / n
    y, x = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing="ij")
    return speed * jnp.sin(k * x) * jnp.cos(k * y), -speed * jnp.cos(k * x) * jnp.sin(k * y)


def test_moments_invert_equilibrium() -> None:
    ux, uy = taylor_green(16, 0.05)
    rho = jnp.full((16, 16), 1.1)
    for got, want in zip(moments(equilibrium(rho, ux, uy)), (rho, ux, uy), strict=True):
        np.testing.assert_allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("viscosity", [0.02, 0.1])
def test_taylor_green_decays_at_the_set_viscosity(viscosity: float) -> None:
    n, n_steps = 64, 500
    config = FlowConfig(nx=n, ny=n, viscosity=viscosity)
    ux, uy = taylor_green(n, 0.03)
    f = run(equilibrium(jnp.ones((n, n)), ux, uy), jnp.zeros((n, n), dtype=bool), config.omega, n_steps)
    decay = float(jnp.linalg.norm(moments(f)[1]) / jnp.linalg.norm(ux))
    measured = -np.log(decay) / (2 * (2 * np.pi / n) ** 2 * n_steps)
    assert measured == pytest.approx(viscosity, rel=0.02)


def test_body_conserves_mass_and_slows_the_flow() -> None:
    nx, ny = 80, 40
    config = FlowConfig(nx=nx, ny=ny, viscosity=0.05)
    y, x = jnp.meshgrid(jnp.arange(ny), jnp.arange(nx), indexing="ij")
    solid = (x - 20) ** 2 + (y - 20) ** 2 <= 6**2
    ux = jnp.where(solid, 0.0, 0.05)
    start = equilibrium(jnp.ones((ny, nx)), ux, jnp.zeros((ny, nx)))
    end = run(start, solid, config.omega, 1000)

    fluid = ~solid
    mass_start, mass_end = (float(f.sum(axis=0)[fluid].sum()) for f in (start, end))
    assert mass_end == pytest.approx(mass_start, rel=1e-4)
    mean_ux = float(moments(end)[1][fluid].mean())
    assert 0.0 < mean_ux < 0.05  # drag on the body takes momentum out of the periodic box


def test_viscosity_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        FlowConfig(nx=8, ny=8, viscosity=0.0)
