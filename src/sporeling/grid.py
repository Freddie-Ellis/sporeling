"""Moving values between points and the periodic grid.

Points are (..., 2) arrays of (x, y) in cells, with cell centres at whole numbers. Fields have shape (ny, nx).
"""

import jax
import jax.numpy as jnp


FINEST: float = 2.0**-22  # smallest amount `add_at` can tell apart; one place can hold up to 512


def add_at(shape: tuple[int, ...], index: jax.Array | tuple[jax.Array, ...], amounts: jax.Array) -> jax.Array:
    """Zeros of this shape with each amount added at its index, which may repeat.

    A GPU adds to the same place in no fixed order, and rounded sums depend on the order, which would make every run of the
    same world different. So amounts are added as whole numbers of a tiny unit, where order cannot matter.
    """
    units = jnp.round(amounts / FINEST).astype(jnp.int32)
    return jnp.zeros(shape, dtype=jnp.int32).at[index].add(units).astype(jnp.float32) * FINEST


def _corners(points: jax.Array, ny: int, nx: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Rows, columns and bilinear weights of the four cells around each point, on a new last axis."""
    low = jnp.floor(points)
    fx, fy = jnp.moveaxis(points - low, -1, 0)
    x, y = jnp.moveaxis(low.astype(jnp.int32), -1, 0)
    rows = jnp.stack([y, y, y + 1, y + 1], axis=-1) % ny
    cols = jnp.stack([x, x + 1, x, x + 1], axis=-1) % nx
    weights = jnp.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], axis=-1)
    return rows, cols, weights


def sample(field: jax.Array, points: jax.Array) -> jax.Array:
    """Bilinear value of a field at each point. A field of shape (ny, nx, k) gives k values for each."""
    rows, cols, weights = _corners(points, *field.shape[:2])
    if field.ndim == 3:
        weights = weights[..., None]
        return (field[rows, cols] * weights).sum(axis=-2)
    return (field[rows, cols] * weights).sum(axis=-1)


def deposit(amounts: jax.Array, points: jax.Array, ny: int, nx: int) -> jax.Array:
    """Spread an amount from each point onto the grid with the same weights `sample` uses; the total is kept.

    Amounts with one more axis than the points give a field of shape (ny, nx, k).
    """
    rows, cols, weights = _corners(points, ny, nx)
    if amounts.ndim == points.ndim:
        spread = amounts[..., None, :] * weights[..., None]
        return add_at((ny, nx, amounts.shape[-1]), (rows, cols), spread)
    return add_at((ny, nx), (rows, cols), amounts[..., None] * weights)


def carry(field: jax.Array, ux: jax.Array, uy: jax.Array, spread: float, solid: jax.Array | None = None) -> jax.Array:
    """Move a dissolved substance with the water for one step and let it diffuse.

    First-order upwind fluxes between cells: whatever leaves one cell enters its neighbour, so the total is kept, and
    amounts stay non-negative while |ux| + |uy| + 4 * spread is below 1. The scheme adds some diffusion of its own.
    Nothing enters a solid cell; what was left inside one seeps out.
    """
    change = jnp.zeros_like(field)
    for velocity, axis in ((ux, 1), (uy, 0)):
        after = jnp.roll(field, -1, axis)
        face = 0.5 * (velocity + jnp.roll(velocity, -1, axis))
        flux = jnp.maximum(face, 0) * field + jnp.minimum(face, 0) * after - spread * (after - field)
        if solid is not None:
            solid_after = jnp.roll(solid, -1, axis)
            seep = spread * (field * (solid & ~solid_after) - after * (solid_after & ~solid))
            flux = jnp.where(solid | solid_after, seep, flux)
        change += jnp.roll(flux, 1, axis) - flux
    return field + change


def soften(field: jax.Array, passes: int) -> jax.Array:
    """Average each cell with its neighbours, weights 1-2-1 each way, this many times. The total is kept.

    Used both on the flow a body feels and on the force it gives back, so that a limb smaller than a cell pushes on a patch of
    water instead of single cells. The same average both ways keeps drag from ever adding energy.
    """
    for _ in range(passes):
        for axis in (0, 1):
            field = 0.5 * field + 0.25 * (jnp.roll(field, 1, axis) + jnp.roll(field, -1, axis))
    return field
