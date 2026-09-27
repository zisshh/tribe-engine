import numpy as np
import pytest

from tribe_engine.regions import (
    GROUP_MEANINGS,
    N_VERTICES,
    REGION_GROUPS,
    build_vertex_groups,
    load_vertex_groups,
)


def test_maps_left_then_right_hemisphere_vertices_to_groups():
    # Arrange
    labels = ["Unknown", "G_cuneus", "G_temp_sup-G_T_transv"]
    map_left = np.array([0, 1, 2, 1])
    map_right = np.array([2, 2, 0, 1])
    groups = {"visual": ("G_cuneus",), "auditory": ("G_temp_sup-G_T_transv",)}

    # Act
    result = build_vertex_groups(labels, map_left, map_right, groups)

    # Assert
    np.testing.assert_array_equal(result["visual"], [1, 3, 7])
    np.testing.assert_array_equal(result["auditory"], [2, 4, 5])


def test_rejects_hemispheres_of_different_sizes():
    with pytest.raises(ValueError, match="same number of vertices"):
        build_vertex_groups(["Unknown"], np.zeros(3), np.zeros(4), {})


def test_rejects_group_label_missing_from_atlas():
    with pytest.raises(ValueError, match="not in atlas"):
        build_vertex_groups(["Unknown"], np.zeros(2), np.zeros(2), {"x": ("Nope",)})


def test_every_group_has_a_plain_english_meaning():
    assert set(REGION_GROUPS) == set(GROUP_MEANINGS)


def test_groups_do_not_share_labels():
    all_labels = [label for labels in REGION_GROUPS.values() for label in labels]
    assert len(all_labels) == len(set(all_labels))


@pytest.mark.atlas
def test_real_destrieux_atlas_covers_all_groups_on_fsaverage5():
    # Act
    groups = load_vertex_groups()

    # Assert
    assert set(groups) == set(REGION_GROUPS)
    for indices in groups.values():
        assert len(indices) > 0
        assert indices.max() < N_VERTICES
