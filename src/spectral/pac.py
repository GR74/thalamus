"""Phase-Amplitude Coupling (PAC) between theta phase and gamma amplitude.

Implements the Tort et al. (2010) modulation index for quantifying coupling
between the phase of low-frequency oscillations and the amplitude of
high-frequency oscillations across SEEG channels during seizures.
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from src.config import PipelineConfig

try:
    from src.gpu.accelerator import GPU_AVAILABLE
    from src.gpu.spectral import batch_pac_gpu
except ImportError:
    GPU_AVAILABLE = False


@dataclass
class PACResult:
    mi_matrix: np.ndarray       # (n_channels, n_channels) modulation index: phase from row, amplitude from col
    ch_names: list[str]
    phase_band: tuple[float, float]
    amp_band: tuple[float, float]
    method: str


def _bandpass_filter(
    data: np.ndarray,
    low: float,
    high: float,
    sfreq: float,
    order: int = 4,
) -> np.ndarray:
    """Apply Butterworth bandpass filter.

    Parameters
    ----------
    data : np.ndarray
        (n_samples,) input signal.
    low : float
        Lower cutoff frequency in Hz.
    high : float
        Upper cutoff frequency in Hz.
    sfreq : float
        Sampling frequency in Hz.
    order : int
        Filter order (default 4).

    Returns
    -------
    np.ndarray
        (n_samples,) filtered signal.
    """
    nyquist = sfreq / 2.0
    low_norm = low / nyquist
    high_norm = high / nyquist
    sos = butter(order, [low_norm, high_norm], btype="band", output="sos")
    return sosfiltfilt(sos, data)


def _modulation_index_tort(
    phase_signal: np.ndarray,
    amp_signal: np.ndarray,
    n_bins: int = 18,
) -> float:
    """Compute modulation index using the Tort et al. (2010) method.

    The modulation index quantifies how non-uniformly the amplitude of
    the high-frequency signal is distributed across phase bins of the
    low-frequency signal, using KL divergence from a uniform distribution.

    Parameters
    ----------
    phase_signal : np.ndarray
        (n_samples,) bandpass-filtered signal for phase extraction.
    amp_signal : np.ndarray
        (n_samples,) bandpass-filtered signal for amplitude extraction.
    n_bins : int
        Number of phase bins (default 18, i.e. 20 degrees each).

    Returns
    -------
    float
        Modulation index, normalized to [0, 1].
    """
    # Extract instantaneous phase and amplitude via Hilbert transform
    analytic_phase = hilbert(phase_signal)
    analytic_amp = hilbert(amp_signal)

    phase = np.angle(analytic_phase)
    amplitude = np.abs(analytic_amp)

    # Define phase bins from -pi to pi
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)

    # Assign each sample to a phase bin (1-indexed from digitize, shift to 0-indexed)
    bin_indices = np.digitize(phase, bin_edges) - 1
    # Clamp edge cases: values exactly at pi go to bin n_bins, put them in last bin
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    # Compute mean amplitude per phase bin
    mean_amps = np.zeros(n_bins)
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.any():
            mean_amps[b] = np.mean(amplitude[mask])

    # Handle edge case: no amplitude signal
    total = np.sum(mean_amps)
    if total == 0:
        return 0.0

    # Normalize to probability distribution
    p = mean_amps / total

    # KL divergence from uniform distribution
    # Add epsilon to avoid log(0)
    epsilon = 1e-10
    p_safe = p + epsilon
    d_kl = np.sum(p_safe * np.log(p_safe * n_bins))

    # Normalize by log(n_bins) to get MI in [0, 1]
    mi = d_kl / np.log(n_bins)

    return float(mi)


def compute_pac(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    phase_band: tuple[float, float] = (4, 8),
    amp_band: tuple[float, float] = (30, 100),
    method: str = "tort",
    n_bins: int = 18,
    config: PipelineConfig | None = None,
) -> PACResult:
    """Compute phase-amplitude coupling for all channel pairs.

    For each pair (i, j), computes the modulation index between the phase
    of channel i (filtered to phase_band) and the amplitude of channel j
    (filtered to amp_band). The resulting matrix is NOT symmetric:
    mi_matrix[i, j] = PAC(phase_i, amplitude_j).

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded raw data.
    tmin, tmax : float
        Time window in seconds (absolute time in recording).
    phase_band : tuple[float, float]
        Frequency band for phase extraction (default: theta 4-8 Hz).
    amp_band : tuple[float, float]
        Frequency band for amplitude extraction (default: gamma 30-100 Hz).
    method : str
        PAC method (default: "tort"). Currently only "tort" is supported.
    n_bins : int
        Number of phase bins for Tort method (default: 18).
    config : PipelineConfig, optional
        If provided, phase_band, amp_band, method, and n_bins are read
        from config.pac (explicit arguments take precedence over defaults
        only when config is provided and arguments match the function defaults).

    Returns
    -------
    PACResult
        Phase-amplitude coupling results with modulation index matrix.
    """
    # Use config values if provided and no explicit override
    if config is not None:
        pac_cfg = config.pac
        if phase_band == (4, 8):
            phase_band = tuple(pac_cfg.phase_band)
        if amp_band == (30, 100):
            amp_band = tuple(pac_cfg.amp_band)
        if method == "tort":
            method = pac_cfg.method
        if n_bins == 18:
            n_bins = pac_cfg.n_bins

    sfreq = raw.info["sfreq"]
    ch_names = raw.ch_names
    n_channels = len(ch_names)

    # Extract data segment
    start_sample = max(0, int(tmin * sfreq))
    end_sample = min(raw.n_times, int(tmax * sfreq))
    data = raw.get_data(start=start_sample, stop=end_sample)

    # GPU path: batched filtering + Hilbert + vectorized MI
    if GPU_AVAILABLE:
        mi_matrix = batch_pac_gpu(data, phase_band, amp_band, sfreq, n_bins)
    else:
        # Pre-filter all channels for both bands
        phase_filtered = np.zeros_like(data)
        amp_filtered = np.zeros_like(data)
        for ch_idx in range(n_channels):
            phase_filtered[ch_idx] = _bandpass_filter(
                data[ch_idx], phase_band[0], phase_band[1], sfreq,
            )
            amp_filtered[ch_idx] = _bandpass_filter(
                data[ch_idx], amp_band[0], amp_band[1], sfreq,
            )

        # Compute MI for all channel pairs
        mi_matrix = np.zeros((n_channels, n_channels))
        for i in range(n_channels):
            for j in range(n_channels):
                mi_matrix[i, j] = _modulation_index_tort(
                    phase_filtered[i], amp_filtered[j], n_bins,
                )

    return PACResult(
        mi_matrix=mi_matrix,
        ch_names=ch_names,
        phase_band=phase_band,
        amp_band=amp_band,
        method=method,
    )


def compute_pac_dynamic(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    phase_band: tuple[float, float] = (4, 8),
    amp_band: tuple[float, float] = (30, 100),
    method: str = "tort",
    n_bins: int = 18,
    window_sec: float = 4.0,
    overlap: float = 0.75,
    config: PipelineConfig | None = None,
) -> tuple[list[PACResult], np.ndarray]:
    """Compute sliding-window phase-amplitude coupling.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded raw data.
    tmin, tmax : float
        Overall analysis window in seconds.
    phase_band : tuple[float, float]
        Frequency band for phase extraction (default: theta 4-8 Hz).
    amp_band : tuple[float, float]
        Frequency band for amplitude extraction (default: gamma 30-100 Hz).
    method : str
        PAC method (default: "tort").
    n_bins : int
        Number of phase bins (default: 18).
    window_sec : float
        Window duration in seconds (default: 4.0).
    overlap : float
        Fractional overlap between windows (default: 0.75).
    config : PipelineConfig, optional
        If provided, parameters are read from config.pac and
        config.connectivity (for window_sec and overlap).

    Returns
    -------
    tuple[list[PACResult], np.ndarray]
        List of PACResult (one per window) and array of window center times.
    """
    # Use config values if provided
    if config is not None:
        pac_cfg = config.pac
        if phase_band == (4, 8):
            phase_band = tuple(pac_cfg.phase_band)
        if amp_band == (30, 100):
            amp_band = tuple(pac_cfg.amp_band)
        if method == "tort":
            method = pac_cfg.method
        if n_bins == 18:
            n_bins = pac_cfg.n_bins
        if window_sec == 4.0:
            window_sec = config.connectivity.window_sec
        if overlap == 0.75:
            overlap = config.connectivity.overlap

    sfreq = raw.info["sfreq"]
    ch_names = raw.ch_names
    n_channels = len(ch_names)

    # Sliding window parameters
    win_samples = int(window_sec * sfreq)
    step_samples = int(win_samples * (1 - overlap))

    start_sample = max(0, int(tmin * sfreq))
    end_sample = min(raw.n_times, int(tmax * sfreq))

    data_full = raw.get_data(start=start_sample, stop=end_sample)
    n_total = data_full.shape[1]

    # Build window start positions
    window_starts = list(range(0, n_total - win_samples + 1, step_samples))
    n_windows = len(window_starts)

    results: list[PACResult] = []
    times = np.zeros(n_windows)

    for w_idx, w_start in enumerate(window_starts):
        w_end = w_start + win_samples
        window_data = data_full[:, w_start:w_end]
        times[w_idx] = tmin + (w_start + win_samples / 2) / sfreq

        # Filter and compute MI for this window
        phase_filtered = np.zeros_like(window_data)
        amp_filtered = np.zeros_like(window_data)
        for ch_idx in range(n_channels):
            phase_filtered[ch_idx] = _bandpass_filter(
                window_data[ch_idx], phase_band[0], phase_band[1], sfreq,
            )
            amp_filtered[ch_idx] = _bandpass_filter(
                window_data[ch_idx], amp_band[0], amp_band[1], sfreq,
            )

        mi_matrix = np.zeros((n_channels, n_channels))
        for i in range(n_channels):
            for j in range(n_channels):
                mi_matrix[i, j] = _modulation_index_tort(
                    phase_filtered[i], amp_filtered[j], n_bins,
                )

        results.append(PACResult(
            mi_matrix=mi_matrix,
            ch_names=ch_names,
            phase_band=phase_band,
            amp_band=amp_band,
            method=method,
        ))

    return results, times


def aggregate_pac_to_roi(
    pac: PACResult,
    roi_mapping: dict[str, list[str]],
) -> pd.DataFrame:
    """Aggregate channel-level PAC to ROI-level summary.

    For each ROI pair (phase_roi, amp_roi), averages the modulation index
    across all channel pairs where phase channels belong to phase_roi
    and amplitude channels belong to amp_roi.

    Parameters
    ----------
    pac : PACResult
        Channel-level PAC result.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names belonging to that ROI.

    Returns
    -------
    pd.DataFrame
        Columns: phase_roi, amp_roi, mean_mi.
    """
    ch_to_idx = {ch: i for i, ch in enumerate(pac.ch_names)}
    roi_names = sorted(roi_mapping.keys())

    rows: list[dict[str, object]] = []

    for phase_roi in roi_names:
        phase_chs = [ch for ch in roi_mapping[phase_roi] if ch in ch_to_idx]
        for amp_roi in roi_names:
            amp_chs = [ch for ch in roi_mapping[amp_roi] if ch in ch_to_idx]

            if not phase_chs or not amp_chs:
                rows.append({
                    "phase_roi": phase_roi,
                    "amp_roi": amp_roi,
                    "mean_mi": 0.0,
                })
                continue

            # Collect MI values for all channel pairs
            mi_values: list[float] = []
            for ph_ch in phase_chs:
                ph_idx = ch_to_idx[ph_ch]
                for amp_ch in amp_chs:
                    amp_idx = ch_to_idx[amp_ch]
                    mi_values.append(pac.mi_matrix[ph_idx, amp_idx])

            mean_mi = float(np.mean(mi_values)) if mi_values else 0.0
            rows.append({
                "phase_roi": phase_roi,
                "amp_roi": amp_roi,
                "mean_mi": mean_mi,
            })

    return pd.DataFrame(rows)
