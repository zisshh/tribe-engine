"""Map TRIBE v2's fsaverage5 vertices onto coarse, named brain-area groups.

TRIBE v2 predicts one value per cortical vertex (left hemisphere first, then
right). Groups are built from the Destrieux anatomical atlas, which nilearn
ships on the same fsaverage5 mesh. Meanings describe what each area is known
to process, never what a viewer feels.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np

N_VERTICES_PER_HEMI = 10242
N_VERTICES = 2 * N_VERTICES_PER_HEMI

REGION_GROUPS: dict[str, tuple[str, ...]] = {
    "visual": (
        "G_cuneus",
        "G_occipital_middle",
        "G_occipital_sup",
        "G_and_S_occipital_inf",
        "Pole_occipital",
        "S_calcarine",
        "S_oc_middle_and_Lunatus",
        "S_oc_sup_and_transversal",
        "S_occipital_ant",
        "G_oc-temp_med-Lingual",
        "S_oc-temp_med_and_Lingual",
        "S_parieto_occipital",
    ),
    "faces_objects": (
        "G_oc-temp_lat-fusifor",
        "S_oc-temp_lat",
        "G_temporal_inf",
        "S_temporal_inf",
    ),
    "auditory": (
        "G_temp_sup-G_T_transv",
        "S_temporal_transverse",
        "G_temp_sup-Plan_tempo",
        "Lat_Fis-post",
    ),
    "language": (
        "G_temp_sup-Lateral",
        "S_temporal_sup",
        "G_temporal_middle",
        "G_temp_sup-Plan_polar",
        "G_front_inf-Opercular",
        "G_front_inf-Triangul",
        "G_pariet_inf-Supramar",
    ),
    "narrative_social": (
        "G_pariet_inf-Angular",
        "G_precuneus",
        "G_cingul-Post-dorsal",
        "G_cingul-Post-ventral",
        "S_subparietal",
        "Pole_temporal",
        "G_and_S_transv_frontopol",
    ),
    "attention": (
        "G_parietal_sup",
        "S_intrapariet_and_P_trans",
        "G_front_middle",
        "S_front_middle",
        "S_front_sup",
        "S_front_inf",
        "S_precentral-sup-part",
    ),
    "salience": (
        "G_Ins_lg_and_S_cent_ins",
        "G_insular_short",
        "S_circular_insula_ant",
        "S_circular_insula_inf",
        "S_circular_insula_sup",
        "G_and_S_cingul-Mid-Ant",
    ),
    "valuation": (
        "G_orbital",
        "G_rectus",
        "S_orbital_med-olfact",
        "S_orbital-H_Shaped",
        "S_orbital_lateral",
        "G_subcallosal",
        "G_and_S_cingul-Ant",
        "S_suborbital",
        "G_front_inf-Orbital",
    ),
    "motor_body": (
        "G_precentral",
        "G_postcentral",
        "S_central",
        "G_and_S_paracentral",
        "S_postcentral",
        "S_precentral-inf-part",
        "G_and_S_subcentral",
    ),
}

GROUP_MEANINGS: dict[str, str] = {
    "visual": "early visual processing of images, motion, cuts and contrast",
    "faces_objects": "recognising faces, bodies, objects and on-screen text",
    "auditory": "processing sound such as voice, music and sound effects",
    "language": "understanding spoken or written words and sentences",
    "narrative_social": (
        "following a story, other people's intentions and self-relevant ideas"
    ),
    "attention": "goal-directed visual attention and holding details in mind",
    "salience": "noticing salient, surprising or conflicting events",
    "valuation": (
        "value-related appraisal (fMRI here is noisy, treat as low confidence)"
    ),
    "motor_body": "representing actions, body movement and touch",
}


def build_vertex_groups(
    labels: Sequence[str],
    map_left: np.ndarray,
    map_right: np.ndarray,
    groups: Mapping[str, Sequence[str]] = REGION_GROUPS,
) -> dict[str, np.ndarray]:
    """Return read-only vertex indices (into the 20,484 array) for each group."""
    if len(map_left) != len(map_right):
        raise ValueError("Both hemispheres must have the same number of vertices")
    names = [_decode(label) for label in labels]
    label_ids = {name: index for index, name in enumerate(names)}
    missing = sorted(
        {label for members in groups.values() for label in members} - set(label_ids)
    )
    if missing:
        raise ValueError(f"Labels not in atlas: {missing}")

    full_map = np.concatenate([np.asarray(map_left), np.asarray(map_right)])
    result = {}
    for group, members in groups.items():
        indices = np.flatnonzero(np.isin(full_map, [label_ids[m] for m in members]))
        indices.setflags(write=False)
        result[group] = indices
    return result


@lru_cache(maxsize=1)
def load_vertex_groups() -> dict[str, np.ndarray]:
    """Load the Destrieux atlas (downloaded once by nilearn) and build groups."""
    from nilearn import datasets

    atlas = datasets.fetch_atlas_surf_destrieux(verbose=0)
    for hemi in (atlas.map_left, atlas.map_right):
        if len(hemi) != N_VERTICES_PER_HEMI:
            raise ValueError(
                f"Destrieux atlas is not on fsaverage5 ({len(hemi)} vertices)"
            )
    return build_vertex_groups(atlas.labels, atlas.map_left, atlas.map_right)


def _decode(label: str | bytes) -> str:
    return label.decode() if isinstance(label, bytes) else str(label)
