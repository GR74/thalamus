"""Tests for atlas overlay utilities in viz/atlas_overlay.py."""

import numpy as np
import pandas as pd

from src.viz.atlas_overlay import (
    THALAMIC_NUCLEI_MNI,
    compute_contact_nucleus_distances,
    verify_nucleus_assignment,
)


def _make_contacts_df(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a contacts DataFrame with standard columns."""
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# compute_contact_nucleus_distances tests
# ---------------------------------------------------------------------------

def test_compute_distances():
    """Contacts at known coordinates should have correct Euclidean distances."""
    # Place a contact exactly at the ANT centroid
    ant_center = THALAMIC_NUCLEI_MNI["ANT"]["center"]
    md_center = THALAMIC_NUCLEI_MNI["MD"]["center"]

    contacts = _make_contacts_df([
        {
            "contact": "T1",
            "x": ant_center[0],
            "y": ant_center[1],
            "z": ant_center[2],
            "thalamic_nucleus": "ANT",
        },
        {
            "contact": "T2",
            "x": md_center[0],
            "y": md_center[1],
            "z": md_center[2],
            "thalamic_nucleus": "MD",
        },
    ])

    dist_df = compute_contact_nucleus_distances(contacts)

    assert len(dist_df) == 2

    # T1 is at ANT centroid: distance to ANT should be 0.0
    t1_row = dist_df[dist_df["contact"] == "T1"].iloc[0]
    assert abs(t1_row["distance_to_ANT"]) < 1e-6, (
        f"Expected distance_to_ANT = 0 for contact at ANT centroid, "
        f"got {t1_row['distance_to_ANT']}"
    )
    assert t1_row["closest_nucleus"] == "ANT"

    # T2 is at MD centroid: distance to MD should be 0.0
    t2_row = dist_df[dist_df["contact"] == "T2"].iloc[0]
    assert abs(t2_row["distance_to_MD"]) < 1e-6
    assert t2_row["closest_nucleus"] == "MD"

    # Distance from ANT centroid to MD centroid (manual check)
    expected_ant_to_md = float(np.linalg.norm(
        np.array(ant_center, dtype=float) - np.array(md_center, dtype=float)
    ))
    assert abs(t1_row["distance_to_MD"] - expected_ant_to_md) < 1e-6


# ---------------------------------------------------------------------------
# verify_nucleus_assignment tests
# ---------------------------------------------------------------------------

def test_verify_assignment_match():
    """Contact near ANT labeled as ANT should match."""
    ant_center = THALAMIC_NUCLEI_MNI["ANT"]["center"]

    contacts = _make_contacts_df([
        {
            "contact": "T1",
            "x": ant_center[0] + 0.5,  # slightly offset, still closest to ANT
            "y": ant_center[1] + 0.5,
            "z": ant_center[2],
            "thalamic_nucleus": "ANT",
        },
    ])

    verify_df = verify_nucleus_assignment(contacts)

    assert len(verify_df) == 1
    row = verify_df.iloc[0]
    assert row["labeled_nucleus"] == "ANT"
    assert row["closest_nucleus"] == "ANT"
    assert row["match"] == True  # noqa: E712


def test_verify_assignment_mismatch():
    """Contact near PuM labeled as ANT should flag a mismatch."""
    pum_center = THALAMIC_NUCLEI_MNI["PuM"]["center"]

    contacts = _make_contacts_df([
        {
            "contact": "T1",
            "x": pum_center[0],
            "y": pum_center[1],
            "z": pum_center[2],
            "thalamic_nucleus": "ANT",  # labeled as ANT but sits at PuM
        },
    ])

    verify_df = verify_nucleus_assignment(contacts)

    assert len(verify_df) == 1
    row = verify_df.iloc[0]
    assert row["labeled_nucleus"] == "ANT"
    assert row["closest_nucleus"] == "PuM"
    assert row["match"] == False  # noqa: E712


# ---------------------------------------------------------------------------
# Edge case: empty contacts
# ---------------------------------------------------------------------------

def test_empty_contacts():
    """Empty DataFrame should return empty results."""
    contacts = _make_contacts_df([])

    dist_df = compute_contact_nucleus_distances(contacts)
    assert len(dist_df) == 0

    verify_df = verify_nucleus_assignment(contacts)
    assert len(verify_df) == 0
    assert "match" in verify_df.columns
