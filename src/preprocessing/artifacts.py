"""Artifact rejection for real SEEG data.

Detects and marks artifact segments using amplitude and gradient thresholds,
optionally applies ICA-based artifact removal. Returns annotated raw data
with clean segments identified for downstream analysis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import mne
import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis

from src.config import ArtifactConfig, PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class ArtifactResult:
    """Result of artifact detection and rejection.

    Attributes
    ----------
    clean_raw : mne.io.Raw
        Data with artifacts annotated (and optionally ICA-cleaned).
    artifact_annotations : mne.Annotations
        Detected artifact segments as MNE Annotations.
    n_artifacts : int
        Number of artifact segments detected.
    artifact_ratio : float
        Proportion of total recording duration marked as artifact (0.0-1.0).
    clean_segments : list[tuple[float, float]]
        (start, end) times in seconds of clean segments.
    ica_components_removed : list[int] | None
        Indices of ICA components removed, or None if ICA was not used.
    report : dict
        Summary statistics of the artifact detection.
    """

    clean_raw: mne.io.Raw
    artifact_annotations: mne.Annotations
    n_artifacts: int
    artifact_ratio: float
    clean_segments: list[tuple[float, float]]
    ica_components_removed: list[int] | None
    report: dict


def _merge_intervals(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent time intervals.

    Parameters
    ----------
    intervals : list[tuple[float, float]]
        List of (start, end) time pairs.

    Returns
    -------
    list[tuple[float, float]]
        Merged intervals sorted by start time.
    """
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _detect_amplitude_artifacts(
    data: np.ndarray,
    sfreq: float,
    threshold_v: float,
    window_sec: float,
    overlap: float,
) -> list[tuple[float, float]]:
    """Find windows where any channel exceeds amplitude threshold.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_samples), in volts.
    sfreq : float
        Sampling frequency in Hz.
    threshold_v : float
        Amplitude threshold in volts.
    window_sec : float
        Window size in seconds.
    overlap : float
        Overlap fraction (0.0-1.0).

    Returns
    -------
    list[tuple[float, float]]
        (start, end) times of artifact windows in seconds.
    """
    n_samples = data.shape[1]
    win_samples = int(window_sec * sfreq)
    step_samples = max(1, int(win_samples * (1 - overlap)))
    artifacts = []

    for start_samp in range(0, n_samples - win_samples + 1, step_samples):
        end_samp = start_samp + win_samples
        window_data = data[:, start_samp:end_samp]
        max_amplitude = np.max(np.abs(window_data))
        if max_amplitude > threshold_v:
            t_start = start_samp / sfreq
            t_end = end_samp / sfreq
            artifacts.append((t_start, t_end))

    return artifacts


def _detect_gradient_artifacts(
    data: np.ndarray,
    sfreq: float,
    threshold_v: float,
    window_sec: float,
    overlap: float,
) -> list[tuple[float, float]]:
    """Find windows where sample-to-sample gradient exceeds threshold.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_samples), in volts.
    sfreq : float
        Sampling frequency in Hz.
    threshold_v : float
        Gradient threshold in volts (max sample-to-sample difference).
    window_sec : float
        Window size in seconds.
    overlap : float
        Overlap fraction (0.0-1.0).

    Returns
    -------
    list[tuple[float, float]]
        (start, end) times of artifact windows in seconds.
    """
    # Compute sample-to-sample differences
    gradients = np.abs(np.diff(data, axis=1))
    n_samples = gradients.shape[1]
    win_samples = int(window_sec * sfreq)
    step_samples = max(1, int(win_samples * (1 - overlap)))
    artifacts = []

    for start_samp in range(0, n_samples - win_samples + 1, step_samples):
        end_samp = start_samp + win_samples
        window_grad = gradients[:, start_samp:end_samp]
        max_gradient = np.max(window_grad)
        if max_gradient > threshold_v:
            t_start = start_samp / sfreq
            t_end = (end_samp + 1) / sfreq  # +1 because diff reduces length by 1
            artifacts.append((t_start, t_end))

    return artifacts


def _find_clean_segments(
    bad_intervals: list[tuple[float, float]],
    total_duration: float,
    min_clean_duration: float,
) -> list[tuple[float, float]]:
    """Identify clean segments between artifact intervals.

    Parameters
    ----------
    bad_intervals : list[tuple[float, float]]
        Merged artifact intervals (start, end) in seconds.
    total_duration : float
        Total recording duration in seconds.
    min_clean_duration : float
        Minimum duration for a clean segment to be kept, in seconds.

    Returns
    -------
    list[tuple[float, float]]
        (start, end) times of clean segments meeting the minimum duration.
    """
    clean = []
    prev_end = 0.0

    for bad_start, bad_end in bad_intervals:
        if bad_start > prev_end:
            segment_duration = bad_start - prev_end
            if segment_duration >= min_clean_duration:
                clean.append((prev_end, bad_start))
        prev_end = max(prev_end, bad_end)

    # Handle segment after last artifact
    if prev_end < total_duration:
        remaining = total_duration - prev_end
        if remaining >= min_clean_duration:
            clean.append((prev_end, total_duration))

    return clean


def _per_channel_artifact_counts(
    data: np.ndarray,
    sfreq: float,
    amplitude_threshold_v: float,
    gradient_threshold_v: float,
    window_sec: float,
    overlap: float,
    ch_names: list[str],
) -> dict[str, int]:
    """Count artifact windows per channel.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_samples), in volts.
    sfreq : float
        Sampling frequency in Hz.
    amplitude_threshold_v : float
        Amplitude threshold in volts.
    gradient_threshold_v : float
        Gradient threshold in volts.
    window_sec : float
        Window size in seconds.
    overlap : float
        Overlap fraction (0.0-1.0).
    ch_names : list[str]
        Channel names.

    Returns
    -------
    dict[str, int]
        Number of artifact windows per channel.
    """
    n_samples = data.shape[1]
    win_samples = int(window_sec * sfreq)
    step_samples = max(1, int(win_samples * (1 - overlap)))
    gradients = np.abs(np.diff(data, axis=1))

    counts = {ch: 0 for ch in ch_names}
    for start_samp in range(0, n_samples - win_samples + 1, step_samples):
        end_samp = start_samp + win_samples
        for i, ch in enumerate(ch_names):
            amp_bad = np.max(np.abs(data[i, start_samp:end_samp])) > amplitude_threshold_v
            grad_end = min(end_samp, gradients.shape[1])
            grad_bad = np.max(gradients[i, start_samp:grad_end]) > gradient_threshold_v
            if amp_bad or grad_bad:
                counts[ch] += 1

    return counts


def _run_ica_cleaning(
    raw: mne.io.Raw,
    clean_segments: list[tuple[float, float]],
    n_components: int,
    max_iter: int,
) -> tuple[mne.io.Raw, list[int]]:
    """Apply ICA-based artifact removal.

    Fits ICA on clean data segments, identifies artifact components using
    kurtosis/variance heuristics (since EOG/ECG channels are typically not
    available in SEEG), and removes them.

    Parameters
    ----------
    raw : mne.io.Raw
        Preloaded raw data with artifact annotations.
    clean_segments : list[tuple[float, float]]
        (start, end) times of clean segments for ICA fitting.
    n_components : int
        Number of ICA components.
    max_iter : int
        Maximum iterations for ICA fitting.

    Returns
    -------
    tuple[mne.io.Raw, list[int]]
        Cleaned raw data and list of removed component indices.
    """
    n_channels = len(raw.ch_names)
    actual_n_components = min(n_components, n_channels - 1)

    if actual_n_components < 2:
        logger.warning(
            "Too few channels (%d) for ICA, skipping.", n_channels,
        )
        return raw, []

    ica = mne.preprocessing.ICA(
        n_components=actual_n_components,
        max_iter=max_iter,
        random_state=42,
        method="fastica",
    )

    # Fit ICA on clean segments only
    if clean_segments:
        # Create epochs from clean segments for fitting
        events = []
        event_id = 1
        sfreq = raw.info["sfreq"]
        for seg_start, seg_end in clean_segments:
            start_samp = int(seg_start * sfreq)
            events.append([start_samp, 0, event_id])

        if events:
            try:
                ica.fit(raw, verbose=False)
            except Exception as exc:
                logger.warning("ICA fitting failed: %s", exc)
                return raw, []
    else:
        logger.warning("No clean segments for ICA fitting, skipping.")
        return raw, []

    # Identify artifact components using kurtosis heuristic
    # Components with very high kurtosis are likely artifact-related
    sources = ica.get_sources(raw)
    source_data = sources.get_data()
    kurt_values = scipy_kurtosis(source_data, axis=1, fisher=True)

    # Also check variance: artifact components often have extreme variance
    variances = np.var(source_data, axis=1)
    var_mean = np.mean(variances)
    var_std = np.std(variances)

    components_to_remove = []
    for comp_idx in range(source_data.shape[0]):
        # High kurtosis (spiky, artifact-like)
        is_high_kurtosis = abs(kurt_values[comp_idx]) > 5.0
        # Extreme variance (outlier component)
        is_extreme_variance = False
        if var_std > 0:
            var_z = abs((variances[comp_idx] - var_mean) / var_std)
            is_extreme_variance = var_z > 3.0

        if is_high_kurtosis or is_extreme_variance:
            components_to_remove.append(comp_idx)

    # Try to find EOG/ECG channels for correlation-based detection
    eog_chs = mne.pick_types(raw.info, eog=True)
    ecg_chs = mne.pick_types(raw.info, ecg=True)

    if len(eog_chs) > 0:
        try:
            eog_indices, _ = ica.find_bads_eog(raw, verbose=False)
            components_to_remove.extend(eog_indices)
        except Exception:
            pass

    if len(ecg_chs) > 0:
        try:
            ecg_indices, _ = ica.find_bads_ecg(raw, verbose=False)
            components_to_remove.extend(ecg_indices)
        except Exception:
            pass

    # Deduplicate
    components_to_remove = sorted(set(components_to_remove))

    if components_to_remove:
        logger.info(
            "Removing %d ICA components: %s",
            len(components_to_remove),
            components_to_remove,
        )
        ica.exclude = components_to_remove
        raw = ica.apply(raw, verbose=False)
    else:
        logger.info("No artifact ICA components detected.")

    return raw, components_to_remove


def detect_artifacts(
    raw: mne.io.Raw,
    config: PipelineConfig | ArtifactConfig | None = None,
) -> ArtifactResult:
    """Detect and mark artifact segments in SEEG data.

    Applies amplitude-based and gradient-based artifact detection, merges
    overlapping bad segments, identifies clean segments, and optionally
    performs ICA-based artifact removal.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw SEEG data (will be copied, not modified in place). Must be
        preloaded or loadable.
    config : PipelineConfig | ArtifactConfig | None
        Pipeline or artifact configuration. If None, uses default
        ArtifactConfig values.

    Returns
    -------
    ArtifactResult
        Annotated raw data with artifact segments marked and clean
        segments identified.
    """
    # Resolve config
    if config is None:
        art_cfg = ArtifactConfig()
    elif isinstance(config, PipelineConfig):
        art_cfg = config.artifacts
    else:
        art_cfg = config

    raw = raw.copy().load_data()
    data = raw.get_data()  # (n_channels, n_samples), in volts
    sfreq = raw.info["sfreq"]
    total_duration = raw.times[-1] if len(raw.times) > 0 else 0.0
    ch_names = raw.ch_names

    # Convert thresholds from microvolts to volts (MNE convention)
    amplitude_threshold_v = art_cfg.amplitude_threshold_uv * 1e-6
    gradient_threshold_v = art_cfg.gradient_threshold_uv * 1e-6

    # 1. Amplitude-based artifact detection
    amp_artifacts = _detect_amplitude_artifacts(
        data, sfreq, amplitude_threshold_v,
        art_cfg.window_sec, art_cfg.overlap,
    )

    # 2. Gradient-based artifact detection
    grad_artifacts = _detect_gradient_artifacts(
        data, sfreq, gradient_threshold_v,
        art_cfg.window_sec, art_cfg.overlap,
    )

    # 3. Merge all artifact intervals
    all_artifacts = amp_artifacts + grad_artifacts
    merged_artifacts = _merge_intervals(all_artifacts)

    # 4. Create MNE Annotations for bad segments
    if merged_artifacts:
        onsets = [interval[0] for interval in merged_artifacts]
        durations = [interval[1] - interval[0] for interval in merged_artifacts]
        descriptions = ["BAD_artifact"] * len(merged_artifacts)
        artifact_annotations = mne.Annotations(
            onset=onsets,
            duration=durations,
            description=descriptions,
            orig_time=raw.info["meas_date"],
        )
    else:
        artifact_annotations = mne.Annotations(
            onset=[],
            duration=[],
            description=[],
            orig_time=raw.info["meas_date"],
        )

    # Apply annotations to raw
    existing_annotations = raw.annotations
    if existing_annotations is not None and len(existing_annotations) > 0:
        raw.set_annotations(existing_annotations + artifact_annotations)
    else:
        raw.set_annotations(artifact_annotations)

    # 5. Identify clean segments
    clean_segments = _find_clean_segments(
        merged_artifacts, total_duration, art_cfg.min_clean_duration_sec,
    )

    # 6. Compute artifact ratio
    artifact_duration = sum(
        end - start for start, end in merged_artifacts
    )
    artifact_ratio = artifact_duration / total_duration if total_duration > 0 else 0.0

    # Handle edge case: all data is artifact
    if artifact_ratio >= 1.0:
        artifact_ratio = 1.0
        clean_segments = []
        logger.warning(
            "All data marked as artifact (ratio=%.2f). "
            "Consider adjusting thresholds.",
            artifact_ratio,
        )

    # 7. Optionally run ICA
    ica_components_removed = None
    if art_cfg.use_ica:
        if clean_segments:
            raw, ica_components_removed = _run_ica_cleaning(
                raw, clean_segments,
                art_cfg.ica_n_components,
                art_cfg.ica_max_iter,
            )
        else:
            logger.warning(
                "Cannot run ICA: no clean segments available for fitting.",
            )
            ica_components_removed = []

    # 8. Build report
    per_channel_counts = _per_channel_artifact_counts(
        data, sfreq, amplitude_threshold_v, gradient_threshold_v,
        art_cfg.window_sec, art_cfg.overlap, ch_names,
    )
    worst_channels = sorted(
        per_channel_counts.items(), key=lambda x: x[1], reverse=True,
    )[:10]

    report = compute_artifact_report_dict(
        total_duration=total_duration,
        artifact_duration=artifact_duration,
        n_artifacts=len(merged_artifacts),
        n_amplitude=len(amp_artifacts),
        n_gradient=len(grad_artifacts),
        clean_segments=clean_segments,
        per_channel_counts=per_channel_counts,
        worst_channels=worst_channels,
        ica_components_removed=ica_components_removed,
    )

    return ArtifactResult(
        clean_raw=raw,
        artifact_annotations=artifact_annotations,
        n_artifacts=len(merged_artifacts),
        artifact_ratio=artifact_ratio,
        clean_segments=clean_segments,
        ica_components_removed=ica_components_removed,
        report=report,
    )


def get_clean_epochs(
    raw: mne.io.Raw,
    artifact_result: ArtifactResult,
    epoch_duration: float = 4.0,
) -> list[tuple[float, float]]:
    """Extract non-overlapping clean epoch boundaries from artifact result.

    Divides each clean segment into fixed-duration epochs suitable for
    connectivity or spectral analysis.

    Parameters
    ----------
    raw : mne.io.Raw
        The raw data (used only for total duration context).
    artifact_result : ArtifactResult
        Result from detect_artifacts().
    epoch_duration : float
        Duration of each epoch in seconds (default 4.0).

    Returns
    -------
    list[tuple[float, float]]
        (tmin, tmax) pairs for each clean epoch.
    """
    if epoch_duration <= 0:
        raise ValueError(
            f"epoch_duration must be positive, got {epoch_duration}",
        )

    epochs = []
    for seg_start, seg_end in artifact_result.clean_segments:
        seg_duration = seg_end - seg_start
        n_epochs = int(seg_duration // epoch_duration)
        for i in range(n_epochs):
            t_start = seg_start + i * epoch_duration
            t_end = t_start + epoch_duration
            epochs.append((t_start, t_end))

    return epochs


def compute_artifact_report(artifact_result: ArtifactResult) -> dict:
    """Generate a summary report from an ArtifactResult.

    Parameters
    ----------
    artifact_result : ArtifactResult
        Result from detect_artifacts().

    Returns
    -------
    dict
        Summary statistics including total/artifact/clean durations,
        per-channel artifact counts, and worst channels.
    """
    return artifact_result.report


def compute_artifact_report_dict(
    total_duration: float,
    artifact_duration: float,
    n_artifacts: int,
    n_amplitude: int,
    n_gradient: int,
    clean_segments: list[tuple[float, float]],
    per_channel_counts: dict[str, int],
    worst_channels: list[tuple[str, int]],
    ica_components_removed: list[int] | None,
) -> dict:
    """Build the artifact report dictionary.

    Parameters
    ----------
    total_duration : float
        Total recording duration in seconds.
    artifact_duration : float
        Total artifact duration in seconds.
    n_artifacts : int
        Number of merged artifact segments.
    n_amplitude : int
        Number of amplitude-based artifact windows (before merge).
    n_gradient : int
        Number of gradient-based artifact windows (before merge).
    clean_segments : list[tuple[float, float]]
        (start, end) of clean segments.
    per_channel_counts : dict[str, int]
        Artifact window counts per channel.
    worst_channels : list[tuple[str, int]]
        Top channels by artifact count.
    ica_components_removed : list[int] | None
        ICA components removed, or None.

    Returns
    -------
    dict
        Summary statistics.
    """
    clean_duration = sum(end - start for start, end in clean_segments)

    return {
        "total_duration_sec": total_duration,
        "artifact_duration_sec": artifact_duration,
        "clean_duration_sec": clean_duration,
        "n_artifact_segments": n_artifacts,
        "n_amplitude_detections": n_amplitude,
        "n_gradient_detections": n_gradient,
        "artifact_ratio": artifact_duration / total_duration if total_duration > 0 else 0.0,
        "n_clean_segments": len(clean_segments),
        "per_channel_artifact_counts": per_channel_counts,
        "worst_channels": worst_channels,
        "ica_components_removed": ica_components_removed,
    }
