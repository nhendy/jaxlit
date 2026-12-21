"""2D geometry primitives, shape-checked with eincheck, numpy/jax agnostic.

Every function here is general: it takes plain arrays, knows nothing about
`Scenario` or any dataset, and accepts arbitrary leading (batch) dimensions.
Specs name only the shape of one example; `commmon.batched` implies the rest and
fixes how batch dims broadcast: each equal or 1, all present or all absent. That
is deliberate -- preprocessing code should compose
these rather than re-deriving rotation matrices and arc-length interpolation at
each call site, where the conventions inevitably drift apart.

**These run under `jax.jit`.** The numpy module is resolved per call with
`etils.enp.lazy.get_xnp`, so the same function serves a Grain worker holding
numpy arrays and a jitted training step holding tracers. Two rules follow, and
both are easy to break by accident:

* never call `np.asarray` on an input -- it would concretize a tracer;
* never branch on a *value* -- only on shapes, which are static under trace.

eincheck itself traces fine: its checks are on shapes, which jax knows
statically, so `@batched.check` survives `jit` unchanged.

`chunk_polyline` is the single exception and says so in its own docstring: how
many chunks a polyline yields depends on its arc length, which is a *value*, so
it cannot trace. It runs at ingest, never in a training step.

Conventions, fixed once here so callers cannot disagree:

* Points are `(x, y)` in the trailing axis.
* Angles are radians, counter-clockwise positive.
* A rotation matrix is applied as `points @ R.T`, so the same `R` works for a
  single point and for any stack of them.
* Headings are kept wrapped to (-pi, pi]; unwrapped angles accumulate error
  across composed transforms and break any loss that differences them.
"""

import math
from typing import Any, cast

import eincheck
import jax
import jaxtyping as jt
import numpy as np
from numpy import typing as npt

from commmon import batched
from commmon.array_module import xnp_for
from commmon.batched import NumpyMode

_EPS = 1e-12


@batched.check(" -> 2 2")
def rotation_matrix(angle: jt.ArrayLike) -> jt.ArrayLike:
    """Counter-clockwise rotation matrices, for use as `points @ R.T`.

    `angle` is an array, not a python float: that is what lets eincheck check it,
    lets the module dispatch on it, and makes a *batch* of angles -- one per
    agent, say -- as ordinary as a single one. A 0-d angle yields `(2, 2)`;
    shape `(a,)` yields `(a, 2, 2)`.

    Args:
      angle: `(*n)` angles in radians.

    Returns:
      `(*n, 2, 2)` rotation matrices.
    """
    xnp = xnp_for(angle)
    cos, sin = xnp.cos(angle), xnp.sin(angle)
    return xnp.stack(
        [xnp.stack([cos, -sin], axis=-1), xnp.stack([sin, cos], axis=-1)], axis=-2
    )


@batched.check(" -> ")
def wrap_angle(angle: jt.ArrayLike) -> jt.ArrayLike:
    """Wrap radians to (-pi, pi].

    Composed rotations otherwise drift outside the range, and any downstream
    angular difference silently picks the long way round.

    Args:
      angle: `(*n)` angles in radians.

    Returns:
      `(*n)` angles in (-pi, pi].
    """
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@batched.check("2,  -> 2")
def rotate(points: jt.ArrayLike, angle: jt.ArrayLike) -> jt.ArrayLike:
    """Rotate points about the origin.

    One angle per point, broadcast: `(a, t, 2)` points take a 0-d angle to rotate
    everything alike, or `(a, 1)` to give each agent its own. A bare `(a,)` is
    rejected rather than lined up with `t`.

    Implemented component-wise rather than as `points @ rotation_matrix(angle).T`
    precisely so that broadcasting works: a batched matrix would need the point
    and angle axes aligned by hand.

    Args:
      points: `(*n, 2)` points.
      angle: `(*n)` angles in radians; dims may be 1, or all absent.

    Returns:
      `(*n, 2)` rotated points.
    """
    xnp = xnp_for(points, angle)
    cos, sin = xnp.cos(angle), xnp.sin(angle)
    x, y = points[..., 0], points[..., 1]
    return xnp.stack([x * cos - y * sin, x * sin + y * cos], axis=-1)


@batched.check("2, 2,  -> 2")
def transform_se2(
    points: jt.ArrayLike, translation: jt.ArrayLike, angle: jt.ArrayLike
) -> jt.ArrayLike:
    """Translate by `-translation`, then rotate by `angle`.

    The rigid-body change of frame used to put a scenario in some agent's
    reference frame. Translate-then-rotate, not the reverse: the result is the
    old frame expressed in the new one.

    Args:
      points: `(*n, 2)` points in the old frame.
      translation: `(*n, 2)` origin of the new frame, in the old frame; batch
        dims may be 1, or all absent.
      angle: `(*n)` rotation into the new frame; likewise.

    Returns:
      `(*n, 2)` points in the new frame.
    """
    return rotate(points - translation, angle)


@batched.check("2,  -> 2")
def rotate_direction(vectors: jt.ArrayLike, angle: jt.ArrayLike) -> jt.ArrayLike:
    """Rotate direction vectors (velocities, normals).

    Identical to `rotate` but named for the call site: directions must never be
    translated, and mixing the two up is a bug that produces plausible-looking
    output.

    Args:
      vectors: `(*n, 2)` direction vectors.
      angle: `(*n)` angles in radians; dims may be 1, or all absent.

    Returns:
      `(*n, 2)` rotated vectors.
    """
    return rotate(vectors, angle)


_BOX_CORNER_SIGNS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
"""Half-extent multipliers, counter-clockwise from the rear-right corner.

The order is part of the contract: consecutive corners share an edge, so the
sequence closes into a polygon, and `[1]`/`[2]` are the two *front* corners --
the edge whose midpoint is the nose.
"""


@batched.check("2, , 2 -> 4 2")
def box_corners(
    center: jt.ArrayLike, heading: jt.ArrayLike, extent: jt.ArrayLike
) -> jt.ArrayLike:
    """Corners of an oriented box, counter-clockwise from the rear-right.

    `extent` is `(length, width)` -- length *along* the heading, width across
    it. Swapping that pair gives a box that looks right at 0 and 90 degrees and
    wrong everywhere else, so the order is fixed here rather than at each call
    site.

    Batch dims broadcast, which is what lets one per-agent extent serve a whole
    trajectory: `(a, t, 2)` centres take `(a, t)` headings and an `(a, 1, 2)`
    extent, or a bare `(2,)` extent shared by every box.

    Args:
      center: `(*n, 2)` box centres.
      heading: `(*n)` headings in radians.
      extent: `(*n, 2)` `(length, width)`.

    Returns:
      `(*n, 4, 2)` corners, counter-clockwise from the rear-right.
    """
    xnp = xnp_for(center, heading, extent)
    batch = np.broadcast_shapes(center.shape[:-1], heading.shape, extent.shape[:-1])
    corners = xnp.broadcast_to(
        xnp.asarray(_BOX_CORNER_SIGNS) * (xnp.expand_dims(extent, -2) / 2.0),
        (*batch, 4, 2),
    )
    angle = xnp.broadcast_to(xnp.expand_dims(heading, -1), (*batch, 1))
    return rotate(corners, angle) + xnp.expand_dims(center, -2)


@batched.check("n_points 2 -> n_points")
def arc_length(points: jt.ArrayLike) -> jt.ArrayLike:
    """Cumulative distance along a polyline, starting at 0.

    Args:
      points: `(*batch, n_points, 2)` polyline vertices.

    Returns:
      `(*batch, n_points)` distance from the first vertex to each vertex along the line.
    """
    xnp = xnp_for(points)
    segment = xnp.linalg.norm(xnp.diff(points, axis=-2), axis=-1)
    start = xnp.zeros((*points.shape[:-2], 1), dtype=segment.dtype)
    return xnp.concatenate([start, xnp.cumsum(segment, axis=-1)], axis=-1)


@batched.lift("n_points 2, ... -> n_resampled 2", numpy=NumpyMode.LOOP)
def resample_polyline(points: jt.ArrayLike, num_points: int) -> jt.ArrayLike:
    """Resample a polyline to exactly `num_points`, uniform in arc length.

    Raw map polylines vary wildly in vertex count while a fixed-shape schema
    wants one number. Uniform arc-length spacing preserves the geometry and
    leaves every output point meaningful, so there is no ragged padding inside a
    polyline.

    Degenerate polylines are real -- maps contain single-vertex and
    repeated-vertex entries. The zero-length case is handled by clamping the
    total rather than branching on it, because a value branch would not trace;
    interpolating against a clamped total returns the first vertex repeated,
    which is the same answer.

    Written for one polyline (`interp` takes only one) and lifted over a batch:
    `vmap` for jax, a python loop for numpy.

    Args:
      points: `(*batch, n_points, 2)` polyline vertices, `n_points >= 1`.
      num_points: output vertex count, the same for every polyline.

    Returns:
      `(*batch, num_points, 2)` vertices, first and last at the input's ends.

    Raises:
      ValueError: if `num_points < 1`.
    """
    if num_points < 1:
        raise ValueError(f"num_points must be >= 1, got {num_points}")

    xnp = xnp_for(points)
    if points.shape[0] == 1:  # a shape, so this branch is static under jit
        return xnp.repeat(points, num_points, axis=0)

    distance = arc_length(points)
    total = xnp.maximum(distance[-1], _EPS)
    wanted = xnp.linspace(0.0, total, num_points)
    return xnp.stack(
        [xnp.interp(wanted, distance, points[:, axis]) for axis in range(2)], axis=-1
    )


@eincheck.check_func("n_points 2, , -> n_chunks n_resampled 2")
def chunk_polyline(
    points: jt.ArrayLike, num_points: int, max_spacing: float
) -> jt.ArrayLike:
    """Split a polyline into fixed-length chunks, each at most `max_spacing` apart.

    `resample_polyline` spends a fixed budget of points on a polyline of *any*
    length, so one number has to serve a 20 m lane centerline and a 500 m
    drivable-area ring. At `num_points=20` the first gets metre resolution and
    the second gets 25 m -- chords that cut clean across the road. Chunking
    spends the budget per *unit of arc length* instead: the polyline is cut into
    as many `num_points`-long pieces as it takes to keep consecutive points
    within `max_spacing`.

    Consecutive chunks share an endpoint, so the pieces reassemble into the
    original line with no seam. Cutting them disjoint instead would leave a
    `max_spacing` gap at every join, which both looks wrong and tells a model
    the road ends there.

    `max_spacing=inf` yields exactly one chunk, which is `resample_polyline`
    with an extra leading axis -- the behaviour a dataset keeps when its
    polyline budget binds harder than its resolution.

    **Ingest only, unlike everything else here: this does not trace.** The chunk
    count comes from the arc length, a value rather than a shape, so the output
    shape is not static and `jax.jit` cannot stage it. For the same reason it
    takes one polyline, not a batch: each would yield its own number of chunks.

    Args:
      points: `(n_points, 2)` polyline vertices.
      num_points: vertices per chunk, at least 2.
      max_spacing: largest allowed gap between consecutive vertices, > 0.

    Returns:
      `(n_chunks, num_points, 2)` chunks, `n_chunks >= 1`, consecutive chunks
      sharing an endpoint.

    Raises:
      ValueError: if `num_points < 2` or `max_spacing <= 0`.
    """
    if num_points < 2:
        raise ValueError(f"num_points must be >= 2 to chunk, got {num_points}")
    if max_spacing <= 0.0:
        raise ValueError(f"max_spacing must be > 0, got {max_spacing}")

    xnp = xnp_for(points)
    # One chunk of `num_points` spans `num_points - 1` gaps, hence the arc
    # length one chunk can cover without exceeding `max_spacing`.
    span = max_spacing * (num_points - 1)
    total = float(np.asarray(arc_length(points))[-1])
    num_chunks = max(1, math.ceil(total / span))

    # Resample once to the full density, then window it. Going chunk by chunk
    # would re-derive the arc length per piece and let rounding drift the
    # shared endpoints apart.
    stride = num_points - 1
    dense = resample_polyline(points, num_chunks * stride + 1)
    return xnp.stack(
        [dense[i * stride : i * stride + num_points] for i in range(num_chunks)]
    )


def union_outline(rings: "list[np.ndarray]", decimals: int = 3) -> "list[np.ndarray]":
    """The outline of a union of polygons that tile without overlap, as polylines.

    Map formats often split one surface into adjacent polygons -- AV2 tiles its
    drivable area -- and every seam between two tiles is a side of both. Drawn
    or fed to a model as-is, each seam is a line straight across the road that
    nothing physical corresponds to. On the outline of the *union* those seams
    cancel: a side shared by two polygons is interior and is dropped, and what
    is left is chained into maximal paths.

    Vertices are matched after rounding to `decimals` places, since tiles share
    vertices exactly in the source but not always bit-for-bit after a float
    round-trip. Only sides shared vertex-to-vertex cancel; a seam that meets
    its neighbour mid-side (a T-junction) survives, so this is exact for
    tilings that share vertices and conservative otherwise.

    `rings` are `(k, 2)` vertex arrays, open or closed (last == first). Each
    returned polyline is `(m, 2)`, and closed outlines come back closed.
    **Ingest only**, like `chunk_polyline`: data-dependent shapes do not trace.

    Args:
      rings: polygons, each a `(k, 2)` vertex array, open or closed.
      decimals: vertices equal after rounding to this many places match.

    Returns:
      The outline as `(m, 2)` float64 polylines: open chains first, then
      closed loops (which repeat their first vertex at the end).
    """
    coords: dict[tuple[float, float], np.ndarray] = {}
    count: dict[frozenset[tuple[float, float]], int] = {}

    def key(point: np.ndarray) -> tuple[float, float]:
        """The rounded key of a vertex, remembering its first unrounded coordinates.

        Args:
          point: `(2,)` vertex.

        Returns:
          `(x, y)` rounded to `decimals` places.
        """
        k = (round(float(point[0]), decimals), round(float(point[1]), decimals))
        coords.setdefault(k, np.asarray(point, dtype=np.float64))
        return k

    for ring in rings:
        ring = np.asarray(ring)
        if len(ring) < 2:
            continue
        keys = [key(v) for v in ring]
        if keys[0] != keys[-1]:
            keys.append(keys[0])
        for a, b in zip(keys, keys[1:]):
            if a != b:
                edge = frozenset((a, b))
                count[edge] = count.get(edge, 0) + 1

    neighbours: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for edge, n in count.items():
        if n == 1:
            a, b = tuple(edge)
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

    unused = {frozenset((a, b)) for a, nbrs in neighbours.items() for b in nbrs}

    def walk(start: tuple[float, float]) -> list[tuple[float, float]]:
        """Follow unused boundary edges from `start` until none is left, using them up.

        Args:
          start: the vertex key to start from.

        Returns:
          The vertex keys along the path, `start` first.
        """
        path = [start]
        while True:
            nxt = next(
                (b for b in neighbours[path[-1]] if frozenset((path[-1], b)) in unused),
                None,
            )
            if nxt is None:
                return path
            unused.discard(frozenset((path[-1], nxt)))
            path.append(nxt)

    paths: list[list[tuple[float, float]]] = []
    # Open chains first, from their ends (any vertex of odd degree), so each is
    # one path rather than two halves meeting in the middle...
    for v in sorted(neighbours):
        if len(neighbours[v]) % 2 == 1:
            while any(frozenset((v, b)) in unused for b in neighbours[v]):
                paths.append(walk(v))
    # ...then whatever is left is closed loops.
    for v in sorted(neighbours):
        while any(frozenset((v, b)) in unused for b in neighbours[v]):
            paths.append(walk(v))
    return [np.stack([coords[k] for k in path]) for path in paths if len(path) > 1]


@batched.check("2, 2 -> ")
def distance_to[ArrayT: jax.Array | npt.NDArray[Any]](
    points: ArrayT, reference: ArrayT
) -> ArrayT:
    """Euclidean distance between points. Its gradient is NaN where they coincide.

    Args:
      points: `(*n, 2)` points.
      reference: `(2,)` one point for all of them, or `(*n, 2)` with size-1 dims
        to share: `(q, 1, 2)` points and `(1, m, 2)` references give all pairs.

    Returns:
      `(*n)` distances.
    """
    xnp = xnp_for(points, reference)
    return cast(ArrayT, xnp.linalg.norm(points - reference, axis=-1))


@batched.check("2 -> ")
def heading_of(vectors: jt.ArrayLike) -> jt.ArrayLike:
    """Heading implied by a direction vector, wrapped to (-pi, pi].

    Args:
      vectors: `(*n, 2)` direction vectors.

    Returns:
      `(*n)` headings in radians, counter-clockwise from +x.
    """
    xnp = xnp_for(vectors)
    return wrap_angle(xnp.arctan2(vectors[..., 1], vectors[..., 0]))


@batched.check(" -> 2")
def unit_vector[ArrayT: jax.Array | npt.NDArray[Any]](heading: ArrayT) -> ArrayT:
    """The direction a heading points in: `(cos, sin)`. Undoes `heading_of`.

    Args:
      heading: `(*n)` radians, any branch.

    Returns:
      `(*n, 2)` unit vectors.
    """
    xnp = xnp_for(heading)
    return cast(ArrayT, xnp.stack([xnp.cos(heading), xnp.sin(heading)], axis=-1))


@batched.check("2, , 2,  -> 5")
def relative_pose[ArrayT: jax.Array | npt.NDArray[Any]](
    position: ArrayT,
    heading: ArrayT,
    other: ArrayT,
    other_heading: ArrayT,
    *,
    min_distance: float = 1e-4,
) -> ArrayT:
    """One pose as seen from another. Moving or rotating both changes nothing.

    Batch dims broadcast, so `(q, 1)` observers and `(1, m)` others give all pairs.

    Args:
      position: `(*n, 2)` where the observer is.
      heading: `(*n)` which way it faces, radians.
      other: `(*n, 2)` where the other is.
      other_heading: `(*n)` which way the other faces.
      min_distance: closer than this counts as the same point, with distance and
        bearing 0: the bearing would be rounding noise.

    Returns:
      `(*n, 5)`: distance, cos and sin of the bearing, cos and sin of the
      relative heading. Gradients are finite everywhere.
    """
    xnp = xnp_for(position, heading, other, other_heading)
    offset = cast(ArrayT, rotate(other - position, -heading))
    squared = (offset**2).sum(axis=-1)
    apart = squared > min_distance**2
    # sqrt has no gradient at 0, so keep 0 out of it even where it is discarded.
    distance = xnp.sqrt(xnp.where(apart, squared, 1.0))[..., None]
    apart = apart[..., None]
    ahead = xnp.asarray([1.0, 0.0], dtype=offset.dtype)
    seen = xnp.concatenate(
        [
            xnp.where(apart, distance, 0.0),
            xnp.where(apart, offset / distance, ahead),
            unit_vector(other_heading - heading),
        ],
        axis=-1,
    )
    return cast(ArrayT, seen)
