"""Tests for synthetic SEEG data generation."""

import numpy as np

from src.simulation.synthetic import (
    CORTICAL_SHAFTS,
    THALAMIC_SHAFTS,
    SyntheticPatientSpec,
    generate_synthetic_patient,
)


def test_synthetic_channel_count(synthetic_result):
    n_cortical = sum(s["n"] for s in CORTICAL_SHAFTS.values())
    n_thalamic = sum(s["n"] for s in THALAMIC_SHAFTS.values())
    assert len(synthetic_result.raw.ch_names) == n_cortical + n_thalamic


def test_synthetic_duration(synthetic_result):
    assert synthetic_result.raw.times[-1] >= 119.0  # 120s duration


def test_synthetic_sfreq(synthetic_result):
    assert synthetic_result.raw.info["sfreq"] == 1000.0


def test_synthetic_seizures(synthetic_result):
    assert len(synthetic_result.seizures) == 1
    sz = synthetic_result.seizures.iloc[0]
    assert sz["onset_time"] > 0
    assert sz["end_time"] > sz["onset_time"]


def test_synthetic_contacts(synthetic_result):
    contacts = synthetic_result.contacts
    assert len(contacts) == len(synthetic_result.raw.ch_names)
    assert "tissue_type" in contacts.columns
    assert "thalamic_nucleus" in contacts.columns
    thal = contacts[contacts["tissue_type"] == "thalamus"]
    assert len(thal) == 12  # 4 nuclei x 3 contacts


def test_synthetic_ground_truth(synthetic_result):
    gt = synthetic_result.ground_truth
    assert len(gt.seizure_onsets) == 1
    assert len(gt.soz_channels) > 0
    assert "ANT" in gt.thalamic_delays


def test_synthetic_metadata_tables(synthetic_result):
    assert len(synthetic_result.subjects) == 1
    assert len(synthetic_result.labels) > 0
    assert len(synthetic_result.outcome) == 1


def test_synthetic_signal_not_zero(synthetic_result):
    data = synthetic_result.raw.get_data()
    assert np.std(data) > 0


def test_synthetic_reproducibility():
    spec = SyntheticPatientSpec(patient_id="repro", n_seizures=1, recording_duration=60.0)
    r1 = generate_synthetic_patient(spec, rng_seed=42)
    r2 = generate_synthetic_patient(spec, rng_seed=42)
    np.testing.assert_array_equal(r1.raw.get_data(), r2.raw.get_data())


def test_synthetic_different_seeds():
    spec = SyntheticPatientSpec(patient_id="diff", n_seizures=1, recording_duration=60.0)
    r1 = generate_synthetic_patient(spec, rng_seed=1)
    r2 = generate_synthetic_patient(spec, rng_seed=2)
    assert not np.array_equal(r1.raw.get_data(), r2.raw.get_data())
