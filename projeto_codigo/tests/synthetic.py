"""Synthetic photographs shared by the tests."""

from __future__ import annotations

import cv2
import numpy as np

CENTER = (320, 240)
IRIS_RADIUS = 200
PUPIL_RADIUS = 70


def ring_light_photo(
    pupil_color: tuple[int, int, int] = (10, 10, 10),
    iris_color: tuple[int, int, int] = (120, 80, 50),
    sclera_left: tuple[int, int, int] = (225, 225, 225),
    sclera_right: tuple[int, int, int] = (225, 225, 225),
    ring: bool = True,
    glare_from_x: int | None = None,
    center: tuple[int, int] = CENTER,
) -> np.ndarray:
    """Close-up of an eye as a ring-light camera takes it: 640x480, iris radius 200."""
    height, width = 480, 640
    y, x = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, : center[0]] = sclera_left
    image[:, center[0] :] = sclera_right
    distance = np.hypot(x - center[0], y - center[1])
    image[distance <= IRIS_RADIUS] = iris_color
    image[distance <= PUPIL_RADIUS] = pupil_color
    if glare_from_x is not None:
        image[(distance <= IRIS_RADIUS) & (x >= glare_from_x)] = (255, 255, 255)
    if ring:
        # Reflection of the ring light: a thin circle about the size of the pupil, crossing
        # its edge, and the bright spot of the lamp in the middle.
        ring_distance = np.hypot(x - (center[0] + 60), y - (center[1] + 20))
        image[np.abs(ring_distance - 95) <= 2.5] = (250, 250, 250)
        image[ring_distance <= 9] = (255, 255, 255)
    return cv2.GaussianBlur(image, (0, 0), 1.2)
