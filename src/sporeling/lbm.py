"""D2Q9 BGK lattice-Boltzmann flow in a doubly periodic box, with optional solid cells and body forces.

Ported from the pinnit site's `assets/cylinder-lbm.js` (same velocity ordering and half-way bounce-back), so a world
trained here can later run on the site's solver. The site version has an inlet and outlet; this one is periodic.

Everything is in lattice units: cell size, time step and reference density are 1. Distributions have shape
(9, ny, nx); solid masks have shape (ny, nx) and are True inside a body.
"""

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

EX: tuple[int, ...] = (0, 1, 0, -1, 0, 1, -1, -1, 1)
EY: tuple[int, ...] = (0, 0, 1, 0, -1, 1, 1, -1, -1)
OPPOSITE: np.ndarray = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
WEIGHTS: np.ndarray = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=np.float32)


class FlowConfig(BaseModel):
    """Grid size and viscosity."""

    model_config = ConfigDict(frozen=True)

    nx: int = Field(gt=2)
    ny: int = Field(gt=2)
    viscosity: float = Field(gt=0)

    @property
    def omega(self) -> float:
        """BGK relaxation rate; the viscosity is (1 / omega - 0.5) / 3."""
        return 1.0 / (3.0 * self.viscosity + 0.5)


def equilibrium(rho: jax.Array, ux: jax.Array, uy: jax.Array) -> jax.Array:
    """Second-order Maxwell equilibrium for density and velocity fields of shape (ny, nx)."""
    ex = jnp.asarray(EX, dtype=ux.dtype)[:, None, None]
    ey = jnp.asarray(EY, dtype=ux.dtype)[:, None, None]
    eu = ex * ux + ey * uy
    usq = ux * ux + uy * uy
    return WEIGHTS[:, None, None] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq)


def moments(f: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Density and velocity (rho, ux, uy) of the distributions."""
    rho = f.sum(axis=0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
    uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
    return rho, ux, uy


def stream(f: jax.Array, solid: jax.Array | None) -> jax.Array:
    """Move each population one cell along its velocity; those arriving from a solid cell are bounced back."""
    arrived: list[jax.Array] = []
    for k in range(9):
        shift = (EY[k], EX[k])
        moved = jnp.roll(f[k], shift, axis=(0, 1))
        if solid is not None:
            moved = jnp.where(jnp.roll(solid, shift, axis=(0, 1)), f[OPPOSITE[k]], moved)
        arrived.append(moved)
    return jnp.stack(arrived)


def collide(streamed: jax.Array, omega: float, force: jax.Array | None = None) -> jax.Array:
    """Relax towards equilibrium, adding a force per cell of shape (2, ny, nx) with Guo's scheme.

    A force that depends on the flow must be worked out from `moments(streamed)`. Using the flow from before streaming
    makes drag push cell-to-cell oscillations the wrong way, and they grow until the flow blows up.
    """
    rho, ux, uy = moments(streamed)
    if force is None:
        return streamed + omega * (equilibrium(rho, ux, uy) - streamed)
    fx, fy = force
    ux, uy = ux + 0.5 * fx / rho, uy + 0.5 * fy / rho
    ex = jnp.asarray(EX, dtype=streamed.dtype)[:, None, None]
    ey = jnp.asarray(EY, dtype=streamed.dtype)[:, None, None]
    eu, ef, uf = ex * ux + ey * uy, ex * fx + ey * fy, ux * fx + uy * fy
    source = (1 - 0.5 * omega) * WEIGHTS[:, None, None] * (3 * (ef - uf) + 9 * eu * ef)
    return streamed + omega * (equilibrium(rho, ux, uy) - streamed) + source


def step(f: jax.Array, solid: jax.Array | None, omega: float, force: jax.Array | None = None) -> jax.Array:
    """One stream-and-collide step. Solid cells are left unchanged."""
    collided = collide(stream(f, solid), omega, force)
    return collided if solid is None else jnp.where(solid, f, collided)


@jax.jit
def run(f: jax.Array, solid: jax.Array, omega: float, n_steps: int) -> jax.Array:
    """Advance the flow by `n_steps` steps."""
    return jax.lax.fori_loop(0, n_steps, lambda _, g: step(g, solid, omega), f)
