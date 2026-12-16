"""Pupil and limbus localisation in conventional photographs of the eye.

The photograph is read in three steps, all on a reduced working copy, so that radii, blurs
and thresholds mean the same at any camera resolution:

1. Reflections of the light source are found (thin bright lines such as an LED ring, and
   small saturated spots) and are never read afterwards.
2. Pupil candidates are dark compact discs whose surround is brighter, in the red channel, in
   nearly every direction. Red is used because a pupil seen through the haze of a reflection
   is not black, but it is still less red than the iris around it.
3. For each candidate the pupil edge is refined along rays, and a limbus of the expected size
   is searched around it on the two lateral arcs (the lids cover the top and the bottom). The
   candidate with the best joint evidence is kept, and the two boundaries are then traced
   angle by angle where their edge can be read.

``locate_iris`` only measures. The acceptance rules live in
``iris_dm2.preprocessing.validate_segmentation`` and in ``iris_dm2.quality``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from iris_dm2.data import DatasetValidationError

MIN_SEGMENTATION_QUALITY = 0.30
# Expected iris radius, as a fraction of the longest side of the photograph. The default
# covers any framing; a camera with a fixed working distance allows a narrower range.
DEFAULT_IRIS_RADIUS_RANGE = (0.10, 0.48)

WORKING_MAX_SIDE = 640
COARSE_MAX_SIDE = 240
CONTOUR_POINTS = 720

# Reflections: bright lines thinner than this fraction of the longest side, and saturated
# blobs smaller than HIGHLIGHT_MAX_EXTENT; both are grown by REFLECTION_MARGIN (their glow).
THIN_REFLECTION_WIDTH = 0.035
THIN_REFLECTION_CONTRAST = 45
HIGHLIGHT_LEVEL = 200
HIGHLIGHT_MAX_EXTENT = 0.08
REFLECTION_MARGIN = 0.008

# Pupil candidates: disc and surrounding ring, in units of the candidate radius.
PUPIL_RADIUS_RANGE = (0.03, 0.20)
PUPIL_IRIS_RATIO = (0.18, 0.77)
PUPIL_SECTORS = 8
PUPIL_DISC = 0.90
PUPIL_SURROUND = (1.10, 1.45)
PUPIL_CANDIDATE_FRACTION = 0.30
PUPIL_CANDIDATE_FLOOR = 3.0
PUPIL_MAX_CANDIDATES = 8
PUPIL_REGION_WEIGHT = 0.5
# Pupil edge along rays; the top quarter is not read (upper lid and lashes).
PUPIL_ARC = (np.deg2rad(-45.0), np.deg2rad(225.0))
PUPIL_QUANTILE = 0.30

# Limbus: lateral arcs only; bands inside and outside the radius, in units of the radius.
LIMBUS_HALF_ARC = np.deg2rad(40.0)
LIMBUS_CONTOUR_HALF_ARC = np.deg2rad(50.0)
LIMBUS_INNER_BAND = 0.15
LIMBUS_OUTER_BAND = 0.12
ONE_SIDED_LIMBUS = 0.5
PUPIL_CENTER_REACH = 0.15
# Limbus step at which a pupil candidate stops being discounted for lacking an iris around it.
LIMBUS_EVIDENCE_STEP = 12.0

MIN_VALID_RAYS = 0.60
MIN_VALID_BAND = 0.50
# Edge contrast, in grey levels of the working copy, at which quality reaches the minimum.
# Chosen on the visual check of the 210 photographs of studies/iridografias.
MIN_LIMBUS_STEP = 6.0
MIN_PUPIL_STEP = 10.0
# An iris pixel this bright in every channel has lost its texture to glare.
WASHED_OUT_LEVEL = 200


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class SegmentationResult:
    pupil: Circle
    iris: Circle
    pupil_contour: np.ndarray
    iris_contour: np.ndarray
    quality: float
    diagnostics: dict[str, float] = field(default_factory=dict)


def _odd(value: float) -> int:
    return max(3, int(round(value)) | 1)


def _resize_to_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = max(height, width) / max_side
    if scale <= 1.0:
        return image, 1.0
    size = (max(1, int(round(width / scale))), max(1, int(round(height / scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def reflection_mask(work_rgb: np.ndarray) -> np.ndarray:
    """Reflections of the light source on the working copy.

    A ring light leaves a thin bright circle about the size of the pupil; a white top-hat
    finds it wherever it is. Small saturated blobs are the lamps themselves.
    """
    brightness = work_rgb.min(axis=2)
    longest = max(brightness.shape)
    width = _odd(THIN_REFLECTION_WIDTH * longest)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    thin = cv2.morphologyEx(brightness, cv2.MORPH_TOPHAT, kernel) >= THIN_REFLECTION_CONTRAST
    saturated = (brightness >= HIGHLIGHT_LEVEL).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(saturated, connectivity=8)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    small = extent <= HIGHLIGHT_MAX_EXTENT * longest
    small[0] = False
    margin = _odd(2 * REFLECTION_MARGIN * longest + 1)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
    return cv2.dilate((thin | small[labels]).astype(np.uint8), grow).astype(bool)


def _feature_stack(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Smoothed red channel (pupil) and minimum over the channels (limbus).

    In the minimum over the channels the sclera is the only bright tissue, whatever the
    colour of the iris.
    """
    values = rgb.astype(np.float32)
    return cv2.GaussianBlur(np.dstack([values[:, :, 0], values.min(axis=2)]), (0, 0), sigma)


def _clear_of(mask: np.ndarray, distance: int) -> np.ndarray:
    """Pixels farther than ``distance`` from the mask: a step read there crosses no reflection."""
    size = 2 * distance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return ~cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _disc_kernels(radius: float) -> tuple[np.ndarray, list[np.ndarray]]:
    reach = int(np.ceil(PUPIL_SURROUND[1] * radius)) + 1
    grid_y, grid_x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    distance = np.hypot(grid_x, grid_y)
    angle = np.mod(np.arctan2(grid_y, grid_x), 2 * np.pi)
    disc = (distance <= PUPIL_DISC * radius).astype(np.float32)
    ring = (distance >= PUPIL_SURROUND[0] * radius) & (distance <= PUPIL_SURROUND[1] * radius)
    sector = np.minimum((angle / (2 * np.pi / PUPIL_SECTORS)).astype(int), PUPIL_SECTORS - 1)
    return disc, [(ring & (sector == index)).astype(np.float32) for index in range(PUPIL_SECTORS)]


def _masked_mean(
    weighted: np.ndarray, weights: np.ndarray, kernel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the readable pixels under the kernel, and the fraction of it that is readable."""
    total = cv2.filter2D(weighted, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    count = cv2.filter2D(weights, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    return total / np.maximum(count, 1e-3), count / float(kernel.sum())


def _pupil_candidates(
    red: np.ndarray, usable: np.ndarray, radius_range: tuple[float, float]
) -> list[tuple[float, Circle]]:
    """Dark compact discs with a brighter surround in nearly every direction, best first.

    The score of a disc is its second weakest direction, and a direction that cannot be read
    counts as failing: at most one of the eight may be hidden or darker than the disc. This
    is what separates the pupil from the disc inside a ring reflection and from shadows.
    """
    weights = usable.astype(np.float32)
    weighted = red * weights
    grid_y, grid_x = np.mgrid[: red.shape[0], : red.shape[1]]
    found: list[tuple[float, Circle]] = []
    radius = max(4.0, radius_range[0])
    while radius <= radius_range[1]:
        disc, sectors = _disc_kernels(radius)
        inside, inside_seen = _masked_mean(weighted, weights, disc)
        contrasts = []
        for kernel in sectors:
            outside, seen = _masked_mean(weighted, weights, kernel)
            contrasts.append(np.where(seen >= 0.5, outside - inside, -np.inf))
        score = np.sort(np.stack(contrasts), axis=0)[1]
        score[inside_seen < 0.5] = -np.inf
        for _ in range(2):
            row, column = np.unravel_index(int(np.argmax(score)), score.shape)
            if not np.isfinite(score[row, column]):
                break
            found.append(
                (float(score[row, column]), Circle(float(column), float(row), float(radius)))
            )
            score[np.hypot(grid_x - column, grid_y - row) <= radius] = -np.inf
        radius += 1.0 if radius < 24 else 2.0
    found.sort(key=lambda item: -item[0])
    if not found or found[0][0] <= 0:
        raise DatasetValidationError("pupil search found no dark disc with a brighter surround")
    floor = max(PUPIL_CANDIDATE_FRACTION * found[0][0], PUPIL_CANDIDATE_FLOOR)
    kept: list[tuple[float, Circle]] = []
    for score, circle in found:
        if score < floor or len(kept) >= PUPIL_MAX_CANDIDATES:
            break
        repeated = any(
            np.hypot(circle.x - other.x, circle.y - other.y) < 0.3 * other.radius
            and abs(circle.radius - other.radius) < 0.15 * other.radius
            for _, other in kept
        )
        if not repeated:
            kept.append((score, circle))
    return kept


def _sample_rays(
    image: np.ndarray,
    usable: np.ndarray,
    centers_x: np.ndarray,
    center_y: float,
    radii: np.ndarray,
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values along rays as (centres, angles, radii), samples that may be read, samples inside."""
    height, width = image.shape[:2]
    x = np.rint(
        centers_x[:, None, None] + np.cos(angles)[None, :, None] * radii[None, None, :]
    ).astype(np.intp)
    y = np.rint(center_y + np.sin(angles)[None, :, None] * radii[None, None, :]).astype(np.intp)
    y = np.broadcast_to(y, x.shape)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    column = np.clip(x, 0, width - 1)
    row = np.clip(y, 0, height - 1)
    return image[row, column], inside & usable[row, column], inside


def _band_contrast(
    values: np.ndarray,
    readable: np.ndarray,
    radii: np.ndarray,
    inner_band: float,
    outer_band: float,
) -> np.ndarray:
    """Mean over [r, r(1 + outer)] minus mean over [r(1 - inner), r] along each ray.

    NaN where less than half of either band can be read. A contrast between two bands ignores
    thin structures (fibres, the glow of a reflection) that a pixel-wide step would follow.
    """
    weights = readable.astype(np.float32)
    zero = np.zeros(values.shape[:-1] + (1,), dtype=np.float32)
    total = np.concatenate([zero, np.cumsum(values * weights, axis=-1)], axis=-1)
    count = np.concatenate([zero, np.cumsum(weights, axis=-1)], axis=-1)
    here = np.arange(radii.size)
    start = np.searchsorted(radii, radii * (1.0 - inner_band), side="left")
    stop = np.searchsorted(radii, radii * (1.0 + outer_band), side="right")
    inner_count = count[..., here] - count[..., start]
    outer_count = count[..., stop] - count[..., here]
    inner = (total[..., here] - total[..., start]) / np.maximum(inner_count, 1.0)
    outer = (total[..., stop] - total[..., here]) / np.maximum(outer_count, 1.0)
    enough = (
        (here - start >= 1)
        & (stop - here >= 1)
        & (stop < radii.size)
        & (inner_count >= MIN_VALID_BAND * (here - start))
        & (outer_count >= MIN_VALID_BAND * (stop - here))
    )
    return np.where(enough, outer - inner, np.nan)


def _fine_steps(
    values: np.ndarray, readable: np.ndarray, inside: np.ndarray, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """Intensity gained across each radius (axis -1), and where that step may be trusted."""
    step = values[..., 2 * lag :] - values[..., : -2 * lag]
    return step, readable[..., lag:-lag] & inside[..., 2 * lag :]


def _quantile_over_rays(score: np.ndarray, valid: np.ndarray, quantile: float) -> np.ndarray:
    """Low quantile of the readable rays (axis 1); -inf when too few rays can be read."""
    count = valid.sum(axis=1)
    ordered = np.sort(np.where(valid, score, np.inf), axis=1)
    index = np.clip((quantile * count).astype(np.intp), 0, score.shape[1] - 1)
    value = np.take_along_axis(ordered, index[:, None, :], axis=1)[:, 0, :]
    value[count < MIN_VALID_RAYS * score.shape[1]] = -np.inf
    return value


def _mean_over_rays(score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    count = valid.sum(axis=1)
    mean = np.where(valid, score, 0.0).sum(axis=1) / np.maximum(count, 1)
    mean[count < MIN_VALID_RAYS * score.shape[1]] = np.nan
    return mean


def _limbus_score(right: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Both lateral arcs when both can be read; a single arc counts for half.

    With a ring light one side of the eye is often in glare or in shadow, so the limbus may
    show on one side only.
    """
    both = np.where(np.isnan(right) | np.isnan(left), -np.inf, np.fmin(right, left))
    single = ONE_SIDED_LIMBUS * np.fmax(right, left)
    return np.maximum(both, np.where(np.isnan(single), -np.inf, single))


def _lateral_angles(per_side: int) -> np.ndarray:
    right = np.linspace(-LIMBUS_HALF_ARC, LIMBUS_HALF_ARC, per_side)
    return np.concatenate([right, right + np.pi])


def _refine_pupil(
    red: np.ndarray, usable: np.ndarray, start: Circle, reach: float
) -> tuple[float, Circle]:
    """Sharpest edge all around the candidate: the step that 70% of the rays reach."""
    lag = 6  # in samples of 0.5 px
    angles = np.linspace(PUPIL_ARC[0], PUPIL_ARC[1], 72, endpoint=False)
    radii = np.arange(max(3.0, 0.80 * start.radius) - 3.0, 1.20 * start.radius + 3.5, 0.5)
    inner = radii[lag:-lag]
    centers_x = np.arange(start.x - reach, start.x + reach + 0.5, 1.0)
    best: tuple[float, Circle | None] = (-np.inf, None)
    for center_y in np.arange(start.y - reach, start.y + reach + 0.5, 1.0):
        values, readable, inside = _sample_rays(red, usable, centers_x, center_y, radii, angles)
        step, valid = _fine_steps(values, readable, inside, lag)
        profile = _quantile_over_rays(step, valid, PUPIL_QUANTILE)
        column, row = divmod(int(np.argmax(profile)), profile.shape[1])
        if profile[column, row] > best[0]:
            best = (
                float(profile[column, row]),
                Circle(float(centers_x[column]), float(center_y), float(inner[row])),
            )
    if best[1] is None or not np.isfinite(best[0]):
        raise DatasetValidationError("pupil edge cannot be read on enough directions")
    return best[0], best[1]


def _coarse_limbus(
    low_channel: np.ndarray,
    usable: np.ndarray,
    pupil: Circle,
    radius_range: tuple[float, float],
) -> tuple[float, Circle]:
    """Limbus around a pupil: a peak of lateral band contrast inside the expected radii."""
    longest = max(low_channel.shape)
    per_side = 11
    angles = _lateral_angles(per_side)
    low = max(radius_range[0] * longest, pupil.radius / PUPIL_IRIS_RATIO[1])
    high = min(radius_range[1] * longest, pupil.radius / PUPIL_IRIS_RATIO[0])
    if high <= low:
        raise DatasetValidationError("pupil size is not compatible with the expected iris radius")
    radii = np.arange(
        max(2.0, (1.0 - LIMBUS_INNER_BAND) ** 2 * low - 2),
        (1.0 + LIMBUS_OUTER_BAND) * high + 3,
        1.0,
    )
    wanted = (radii >= low) & (radii <= high)
    reach = PUPIL_CENTER_REACH * high
    centers_x = np.arange(pupil.x - reach, pupil.x + reach + 0.5, 1.0)
    best: tuple[float, Circle | None] = (-np.inf, None)
    for center_y in np.arange(pupil.y - reach, pupil.y + reach + 0.5, 1.0):
        values, readable, _ = _sample_rays(low_channel, usable, centers_x, center_y, radii, angles)
        contrast = _band_contrast(values, readable, radii, LIMBUS_INNER_BAND, LIMBUS_OUTER_BAND)
        valid = np.isfinite(contrast)
        score = _limbus_score(
            _mean_over_rays(contrast[:, :per_side], valid[:, :per_side]),
            _mean_over_rays(contrast[:, per_side:], valid[:, per_side:]),
        )
        # A boundary is a peak along the radius. A contrast still growing at the end of the
        # allowed range belongs to something else (glow of the ring, gradient of a glare).
        peak = np.zeros(score.shape, dtype=bool)
        peak[:, 1:-1] = (score[:, 1:-1] >= score[:, :-2]) & (score[:, 1:-1] >= score[:, 2:])
        score[~peak] = -np.inf
        score[:, ~wanted] = -np.inf
        offset = np.hypot(centers_x - pupil.x, center_y - pupil.y)
        score[offset[:, None] > PUPIL_CENTER_REACH * radii[None, :]] = -np.inf
        column, row = divmod(int(np.argmax(score)), score.shape[1])
        if score[column, row] > best[0]:
            best = (
                float(score[column, row]),
                Circle(float(centers_x[column]), float(center_y), float(radii[row])),
            )
    if best[1] is None or not np.isfinite(best[0]):
        raise DatasetValidationError("no lateral iris boundary of the expected size")
    return best[0], best[1]


def _refine_limbus(
    low_channel: np.ndarray, usable: np.ndarray, start: Circle, reach: float
) -> tuple[float, Circle, tuple[float, float]]:
    lag = 4
    per_side = 33
    angles = _lateral_angles(per_side)
    radii = np.arange(0.90 * start.radius - lag, 1.10 * start.radius + lag + 0.5, 1.0)
    inner = radii[lag:-lag]
    centers_x = np.arange(start.x - reach, start.x + reach + 0.5, 1.0)
    best: tuple[float, Circle | None, tuple[float, float]] = (-np.inf, None, (0.0, 0.0))
    for center_y in np.arange(start.y - reach, start.y + reach + 0.5, 1.0):
        values, readable, inside = _sample_rays(
            low_channel, usable, centers_x, center_y, radii, angles
        )
        step, valid = _fine_steps(values, readable, inside, lag)
        right = _mean_over_rays(step[:, :per_side], valid[:, :per_side])
        left = _mean_over_rays(step[:, per_side:], valid[:, per_side:])
        score = _limbus_score(right, left)
        column, row = divmod(int(np.argmax(score)), score.shape[1])
        if score[column, row] > best[0]:
            best = (
                float(score[column, row]),
                Circle(float(centers_x[column]), float(center_y), float(inner[row])),
                (float(np.nan_to_num(right[column, row])), float(np.nan_to_num(left[column, row]))),
            )
    if best[1] is None or not np.isfinite(best[0]):
        raise DatasetValidationError("iris boundary cannot be read on either lateral arc")
    return best[0], best[1], best[2]


def _trace_boundary(
    channel: np.ndarray,
    usable: np.ndarray,
    circle: Circle,
    window: float,
    lag: int,
    minimum_step: float,
    half_arc: float | None,
) -> tuple[np.ndarray, float]:
    """Radius of the boundary at each of CONTOUR_POINTS angles, and the fraction that was read.

    At each angle the boundary is the strongest outward step within ``window`` of the circle.
    Where no such step can be read (lid, reflection, glare) the circle itself is used, so the
    deviations from the circle describe the visible part of the boundary only.
    """
    angles = np.linspace(0, 2 * np.pi, CONTOUR_POINTS, endpoint=False)
    radii = np.arange(
        max(lag + 1.0, (1.0 - window) * circle.radius) - lag,
        (1.0 + window) * circle.radius + lag + 0.5,
        1.0,
    )
    values, readable, inside = _sample_rays(
        channel, usable, np.asarray([circle.x]), circle.y, radii, angles
    )
    step, valid = _fine_steps(values[0], readable[0], inside[0], lag)
    step = np.where(valid, step, -np.inf)
    read = step.max(axis=1) >= minimum_step
    considered = np.ones(angles.size, dtype=bool)
    if half_arc is not None:
        considered = np.abs(np.arctan(np.tan(angles))) <= half_arc
    read &= considered
    profile = np.where(read, radii[lag:-lag][step.argmax(axis=1)], circle.radius)
    profile = median_filter(profile, size=9, mode="wrap")
    profile = gaussian_filter1d(profile, sigma=3.0, mode="wrap")
    return profile.astype(np.float32), float(read.sum() / considered.sum())


def _contour(circle: Circle, profile: np.ndarray, scale: float) -> np.ndarray:
    """Contour in pixels of the photograph from a radius profile on the working copy."""
    angles = np.linspace(0, 2 * np.pi, profile.size, endpoint=False)
    x = (circle.x + profile * np.cos(angles) + 0.5) * scale - 0.5
    y = (circle.y + profile * np.sin(angles) + 0.5) * scale - 0.5
    return np.column_stack([x, y]).astype(np.float32).reshape(-1, 1, 2)


def _to_source_pixels(circle: Circle, scale: float) -> Circle:
    return Circle(
        (circle.x + 0.5) * scale - 0.5, (circle.y + 0.5) * scale - 0.5, circle.radius * scale
    )


def _annulus_diagnostics(
    work_rgb: np.ndarray, reflections: np.ndarray, pupil: Circle, iris: Circle
) -> dict[str, float]:
    """What the iris ring looks like: how much of it is in the frame, in glare or reflected."""
    height, width = work_rgb.shape[:2]
    reach = int(np.ceil(iris.radius)) + 1
    grid_y, grid_x = np.mgrid[
        int(round(iris.y)) - reach : int(round(iris.y)) + reach + 1,
        int(round(iris.x)) - reach : int(round(iris.x)) + reach + 1,
    ]
    disc = np.hypot(grid_x - iris.x, grid_y - iris.y) <= iris.radius
    ring = disc & (np.hypot(grid_x - pupil.x, grid_y - pupil.y) > pupil.radius)
    in_image = (grid_x >= 0) & (grid_x < width) & (grid_y >= 0) & (grid_y < height)
    visible = ring & in_image
    rows, columns = grid_y[visible], grid_x[visible]
    brightness = work_rgb.min(axis=2)[rows, columns]
    reflected = reflections[rows, columns]
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)[rows, columns]
    sharp = laplacian[~reflected]
    count = max(int(visible.sum()), 1)
    return {
        "iris_in_frame": float((disc & in_image).sum() / max(int(disc.sum()), 1)),
        "iris_center_offset": float(
            np.hypot(iris.x - (width - 1) / 2, iris.y - (height - 1) / 2) / iris.radius
        ),
        "iris_radius_fraction": float(iris.radius / max(height, width)),
        "reflection_fraction": float(reflected.sum() / count),
        "washed_out_fraction": float((brightness >= WASHED_OUT_LEVEL).sum() / count),
        "sharpness": float(sharp.var()) if sharp.size else 0.0,
    }


def locate_iris(
    image_rgb: np.ndarray,
    iris_radius_range: tuple[float, float] = DEFAULT_IRIS_RADIUS_RANGE,
) -> SegmentationResult:
    """Measure the pupil and the limbus without applying any acceptance rule.

    ``iris_radius_range`` is the expected iris radius as a fraction of the longest side of
    the photograph. ``diagnostics`` reports the evidence behind the measurement.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise DatasetValidationError("raw image must be an RGB uint8 array")
    low, high = iris_radius_range
    if not 0 < low < high <= 0.5:
        raise DatasetValidationError("iris radius range must satisfy 0 < low < high <= 0.5")

    work, scale = _resize_to_max_side(image_rgb, WORKING_MAX_SIDE)
    reflections = reflection_mask(work)
    clean = (
        cv2.inpaint(work, reflections.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        if reflections.any()
        else work
    )
    coarse_rgb, coarse_scale = _resize_to_max_side(clean, COARSE_MAX_SIDE)
    coarse_usable = (
        cv2.resize(
            reflections.astype(np.float32),
            (coarse_rgb.shape[1], coarse_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        < 0.4
    )
    coarse = _feature_stack(coarse_rgb, 1.0)
    longest = max(coarse.shape[:2])
    candidates = _pupil_candidates(
        coarse[:, :, 0],
        coarse_usable,
        (
            max(PUPIL_RADIUS_RANGE[0], PUPIL_IRIS_RATIO[0] * low) * longest,
            min(PUPIL_RADIUS_RANGE[1], PUPIL_IRIS_RATIO[1] * high) * longest,
        ),
    )

    fine = _feature_stack(clean, 1.5)
    smooth = _feature_stack(clean, 2.0)
    pupil_usable = _clear_of(reflections, 3)
    limbus_usable = _clear_of(reflections, 4)
    best = None
    for region_contrast, candidate in candidates:
        start = Circle(
            candidate.x * coarse_scale, candidate.y * coarse_scale, candidate.radius * coarse_scale
        )
        try:
            pupil_step, pupil = _refine_pupil(
                fine[:, :, 0], pupil_usable, start, reach=2.5 * coarse_scale
            )
            anchor = Circle(
                pupil.x / coarse_scale, pupil.y / coarse_scale, pupil.radius / coarse_scale
            )
            band_contrast, coarse_iris = _coarse_limbus(
                coarse[:, :, 1], coarse_usable, anchor, iris_radius_range
            )
            start = Circle(
                coarse_iris.x * coarse_scale,
                coarse_iris.y * coarse_scale,
                coarse_iris.radius * coarse_scale,
            )
            limbus_step, iris, sides = _refine_limbus(
                smooth[:, :, 1], limbus_usable, start, reach=2.0 * coarse_scale
            )
        except DatasetValidationError:
            continue
        # Pupil evidence (sharp edge plus region contrast), discounted when no limbus of the
        # expected size surrounds the candidate.
        evidence = (pupil_step + PUPIL_REGION_WEIGHT * region_contrast) * min(
            1.0, max(limbus_step, 0.0) / LIMBUS_EVIDENCE_STEP
        )
        if best is None or evidence > best[0]:
            best = (evidence, pupil, iris, pupil_step, limbus_step, region_contrast,
                    band_contrast, sides)
    if best is None:
        raise DatasetValidationError("no pupil candidate has an iris boundary around it")
    _, pupil, iris, pupil_step, limbus_step, region_contrast, band_contrast, sides = best

    pupil_profile, pupil_coverage = _trace_boundary(
        fine[:, :, 0], pupil_usable, pupil, 0.12, 3, max(0.5 * pupil_step, 3.0), None
    )
    iris_profile, limbus_coverage = _trace_boundary(
        smooth[:, :, 1], limbus_usable, iris, 0.10, 4, max(0.5 * limbus_step, 2.0),
        LIMBUS_CONTOUR_HALF_ARC,
    )
    quality = MIN_SEGMENTATION_QUALITY * min(
        limbus_step / MIN_LIMBUS_STEP, pupil_step / MIN_PUPIL_STEP
    )
    diagnostics = {
        "pupil_step": float(pupil_step),
        "limbus_step": float(limbus_step),
        "limbus_right_step": sides[0],
        "limbus_left_step": sides[1],
        "limbus_sides": float(sum(side >= MIN_LIMBUS_STEP for side in sides)),
        "pupil_region_contrast": float(region_contrast),
        "limbus_band_contrast": float(band_contrast),
        "pupil_edge_coverage": pupil_coverage,
        "limbus_edge_coverage": limbus_coverage,
        "pupil_candidates": float(len(candidates)),
        **_annulus_diagnostics(work, reflections, pupil, iris),
    }
    return SegmentationResult(
        pupil=_to_source_pixels(pupil, scale),
        iris=_to_source_pixels(iris, scale),
        pupil_contour=_contour(pupil, pupil_profile, scale),
        iris_contour=_contour(iris, iris_profile, scale),
        quality=float(np.clip(quality, 0.0, 1.0)),
        diagnostics=diagnostics,
    )
