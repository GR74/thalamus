"""Tests for artifact detection in preprocessing/artifacts.py."""

import numpy as np
import mne

from src.preprocessing.artifacts import (
    ArtifactConfig,
    ArtifactResult,
    detect_artifacts,
)


def _make_raw(data: np.ndarray, sfreq: float, ch_names: list[str]) -> mne.io.RawArray:
    """Helper to create an MNE RawArray from numpy data."""
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


# ---------------------------------------------------------------------------
# detect_artifacts — clean signal
# ---------------------------------------------------------------------------

def test_detect_artifacts_clean_signal():
    """Low-amplitude signal should produce no (or very few) artifacts."""
    sfreq = 1000.0
    duration = 10.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1", "Ch2", "Ch3"]
    rng = np.random.default_rng(42)

    # Signal well within amplitude threshold (default 1000 uV = 1e-3 V)
    # Use tiny amplitudes (10 uV peak)
    data = rng.normal(0, 10e-6, size=(3, n_samples))

    raw = _make_raw(data, sfreq, ch_names)

    art_cfg = ArtifactConfig(
        amplitude_threshold_uv=1000.0,
        gradient_threshold_uv=200.0,
        window_sec=1.0,
        overlap=0.5,
    )

    result = detect_artifacts(raw, config=art_cfg)

    assert isinstance(result, ArtifactResult)
    assert result.n_artifacts == 0, (
        f"Expected 0 artifacts for clean signal, got {result.n_artifacts}"
    )
    assert result.artifact_ratio == 0.0


# ---------------------------------------------------------------------------
# detect_artifacts — signal with spike
# ---------------------------------------------------------------------------

def test_detect_artifacts_with_spike():
    """Inject a large amplitude spike and verify it is detected."""
    sfreq = 1000.0
    duration = 10.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1", "Ch2"]
    rng = np.random.default_rng(42)

    # Low-amplitude background
    data = rng.normal(0, 10e-6, size=(2, n_samples))

    # Inject a massive spike in Ch1 at t=5.0s (2000 uV = 2e-3 V)
    spike_center = int(5.0 * sfreq)
    spike_width = int(0.05 * sfreq)  # 50 ms spike
    spike_start = spike_center - spike_width // 2
    spike_end = spike_center + spike_width // 2
    data[0, spike_start:spike_end] = 2000e-6  # 2000 uV >> 1000 uV threshold

    raw = _make_raw(data, sfreq, ch_names)

    art_cfg = ArtifactConfig(
        amplitude_threshold_uv=1000.0,
        gradient_threshold_uv=200.0,
        window_sec=1.0,
        overlap=0.5,
    )

    result = detect_artifacts(raw, config=art_cfg)

    assert isinstance(result, ArtifactResult)
    assert result.n_artifacts > 0, (
        "Expected at least 1 artifact segment for the spike"
    )


# ---------------------------------------------------------------------------
# artifact_ratio
# ---------------------------------------------------------------------------

def test_artifact_ratio():
    """Verify artifact_ratio is the proportion of data marked as artifact."""
    sfreq = 1000.0
    duration = 10.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1"]
    rng = np.random.default_rng(42)

    # Background noise
    data = rng.normal(0, 10e-6, size=(1, n_samples))

    # Make the first 5 seconds all artifact (huge amplitude)
    half = int(5.0 * sfreq)
    data[0, :half] = 5000e-6  # 5000 uV >> threshold

    raw = _make_raw(data, sfreq, ch_names)

    art_cfg = ArtifactConfig(
        amplitude_threshold_uv=1000.0,
        gradient_threshold_uv=200.0,
        window_sec=1.0,
        overlap=0.0,  # no overlap for easier reasoning
    )

    result = detect_artifacts(raw, config=art_cfg)

    assert isinstance(result, ArtifactResult)
    # Ratio should be roughly 0.5 (first 5 of 10 seconds)
    assert 0.3 <= result.artifact_ratio <= 0.7, (
        f"Expected artifact_ratio near 0.5, got {result.artifact_ratio}"
    )


# ---------------------------------------------------------------------------
# clean_segments
# ---------------------------------------------------------------------------

def test_clean_segments():
    """Verify clean segments do not overlap with detected artifact intervals."""
    sfreq = 1000.0
    duration = 10.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1"]
    rng = np.random.default_rng(42)

    # Background noise
    data = rng.normal(0, 10e-6, size=(1, n_samples))

    # Inject spikes at t=2s and t=7s
    for spike_t in [2.0, 7.0]:
        center = int(spike_t * sfreq)
        width = int(0.1 * sfreq)
        data[0, center - width // 2 : center + width // 2] = 3000e-6

    raw = _make_raw(data, sfreq, ch_names)

    art_cfg = ArtifactConfig(
        amplitude_threshold_uv=1000.0,
        gradient_threshold_uv=200.0,
        window_sec=1.0,
        overlap=0.5,
        min_clean_duration_sec=0.5,
    )

    result = detect_artifacts(raw, config=art_cfg)

    # Build set of artifact times from annotations for overlap check
    artifact_intervals = []
    for ann in result.artifact_annotations:
        start = ann["onset"]
        end = start + ann["duration"]
        artifact_intervals.append((start, end))

    # Check that no clean segment overlaps with any artifact interval
    for clean_start, clean_end in result.clean_segments:
        assert clean_start < clean_end, "Clean segment must have positive duration"
        for art_start, art_end in artifact_intervals:
            # No overlap condition: clean ends before artifact starts, or
            # clean starts after artifact ends
            overlaps = not (clean_end <= art_start or clean_start >= art_end)
            assert not overlaps, (
                f"Clean segment [{clean_start:.2f}, {clean_end:.2f}] overlaps "
                f"with artifact [{art_start:.2f}, {art_end:.2f}]"
            )
