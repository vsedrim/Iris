from __future__ import annotations

import numpy as np
import pytest
from synthetic import CENTER, IRIS_RADIUS, PUPIL_RADIUS, ring_light_photo

from iris_dm2.data import DatasetValidationError
from iris_dm2.preprocessing import segment_iris
from iris_dm2.segmentation import locate_iris, reflection_mask


def assert_circles(segmentation, center: tuple[int, int] = CENTER) -> None:
    assert np.hypot(segmentation.pupil.x - center[0], segmentation.pupil.y - center[1]) < 6
    assert abs(segmentation.pupil.radius - PUPIL_RADIUS) < 6
    assert np.hypot(segmentation.iris.x - center[0], segmentation.iris.y - center[1]) < 12
    assert abs(segmentation.iris.radius - IRIS_RADIUS) < 12


def test_ring_light_reflection_is_masked_and_not_taken_for_a_boundary() -> None:
    image = ring_light_photo()

    mask = reflection_mask(image)
    segmentation = segment_iris(image)

    assert mask[CENTER[1] + 20, CENTER[0] + 60 + 95]  # on the ring
    assert mask[CENTER[1] + 20, CENTER[0] + 60]  # on the lamp
    assert not mask[CENTER[1], CENTER[0] - 150]  # iris tissue is left alone
    assert_circles(segmentation)
    assert 0.0 < segmentation.diagnostics["reflection_fraction"] < 0.25


def test_hazy_pupil_is_found_although_it_is_not_darker_than_the_iris() -> None:
    # A pupil behind the haze of a reflection is bluish and about as bright as a brown iris;
    # it is still less red.
    image = ring_light_photo(pupil_color=(55, 110, 120), iris_color=(150, 90, 60), ring=False)

    segmentation = segment_iris(image)

    assert_circles(segmentation)


def test_limbus_in_shadow_on_one_side_is_located_from_the_other_side() -> None:
    image = ring_light_photo(sclera_left=(45, 45, 45))

    segmentation = segment_iris(image)

    assert_circles(segmentation)
    assert segmentation.diagnostics["limbus_sides"] == 1
    assert segmentation.diagnostics["limbus_left_step"] < segmentation.diagnostics[
        "limbus_right_step"
    ]


def test_expected_iris_radius_limits_what_can_be_an_iris() -> None:
    image = ring_light_photo()

    with pytest.raises(DatasetValidationError):
        segment_iris(image, iris_radius_range=(0.40, 0.48))
    with pytest.raises(DatasetValidationError, match="iris radius range"):
        locate_iris(image, iris_radius_range=(0.30, 0.20))


def test_glare_and_framing_are_reported_in_the_diagnostics() -> None:
    clean = locate_iris(ring_light_photo()).diagnostics
    glare = locate_iris(ring_light_photo(glare_from_x=CENTER[0] + 80)).diagnostics
    cut = locate_iris(ring_light_photo(center=(320, 150))).diagnostics

    assert clean["washed_out_fraction"] < 0.02
    assert glare["washed_out_fraction"] > 0.20
    assert clean["iris_in_frame"] > 0.99
    assert 0.90 < cut["iris_in_frame"] < 0.95
    # The reflection of the ring crosses the pupil edge and hides about a fifth of it.
    assert 0.7 < clean["pupil_edge_coverage"] < 0.9
    assert clean["limbus_edge_coverage"] > 0.8
