"""Robust gamma onset detection with temporal consistency.

Requires sustained crossing (>=300ms), SNR >= 2.0, and computes quality metrics:
onset_confidence, SNR, peak_gamma.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.spectral.gamma import compute_gamma_timecourse
from src.spectral.tfr import TFRResult


@dataclass
class OnsetResult:
    channel: str
    onset_time: float | None    # seconds relative to seizure onset, None if no onset
    onset_confidence: float     # quality metric (0+)
    snr: float                  # signal-to-noise at peak
    peak_gamma: float           # peak gamma power during seizure
    sustained: bool             # whether crossing lasted >=min_duration


def detect_gamma_onset(
    gamma_power: np.ndarray,
    times: np.ndarray,
    channel: str,
    baseline_window: tuple[float, float],
    config: PipelineConfig,
) -> OnsetResult:
    """Detect gamma onset for a single channel.

    Algorithm:
    1. Compute baseline stats (mu, sigma) over baseline window.
    2. Set threshold = mu + k * sigma.
    3. Smooth with 200ms window to reduce noise spikes.
    4. Find first sustained crossing (>=min_duration_ms).
    5. Require SNR >= 2.0 for valid detection.

    Parameters
    ----------
    gamma_power : np.ndarray
        (n_times,) gamma power for one channel.
    times : np.ndarray
        (n_times,) time axis.
    channel : str
        Channel name.
    baseline_window : tuple
        (start, end) seconds for baseline.
    config : PipelineConfig
        Configuration.

    Returns
    -------
    OnsetResult
    """
    gc = config.gamma_onset
    dt = np.median(np.diff(times))
    min_samples = int(gc.min_duration_ms / 1000.0 / dt)

    # Smooth gamma power with 200ms moving average
    smooth_win = max(1, int(0.2 / dt))
    if smooth_win > 1 and len(gamma_power) > smooth_win:
        kernel = np.ones(smooth_win) / smooth_win
        gamma_smoothed = np.convolve(gamma_power, kernel, mode="same")
    else:
        gamma_smoothed = gamma_power.copy()

    # Baseline stats — require at least 100 samples
    bl_mask = (times >= baseline_window[0]) & (times <= baseline_window[1])
    if bl_mask.sum() < 100:
        # Fall back to whatever we have but flag low confidence
        if bl_mask.sum() < 5:
            return OnsetResult(channel, None, 0.0, 0.0, 0.0, False)

    bl_data = gamma_smoothed[bl_mask]
    mu = np.mean(bl_data)
    sigma = np.std(bl_data)
    if sigma < 1e-20:
        sigma = 1e-20

    k = gc.threshold_k
    threshold = mu + k * sigma

    # Find above-threshold segments
    above = gamma_smoothed > threshold
    onset_time = None
    sustained = False

    # Scan for first sustained crossing
    i = 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            run_length = j - i
            if run_length >= min_samples:
                onset_time = times[i]
                sustained = True
                break
            i = j
        else:
            i += 1

    # Quality metrics
    peak_gamma = float(np.max(gamma_smoothed))
    if mu > 1e-15:
        snr = peak_gamma / mu
    elif sigma > 1e-15:
        snr = peak_gamma / sigma
    else:
        # Baseline is essentially zero — any signal is high SNR
        snr = float("inf") if peak_gamma > 1e-15 else 0.0

    # SNR gate: require SNR >= 2.0 for valid detection
    if sustained and snr < 2.0:
        onset_time = None
        sustained = False

    onset_confidence = (peak_gamma - threshold) / sigma if sigma > 0 else 0.0
    onset_confidence = max(0.0, onset_confidence)

    return OnsetResult(
        channel=channel,
        onset_time=onset_time,
        onset_confidence=float(onset_confidence),
        snr=float(snr),
        peak_gamma=float(peak_gamma),
        sustained=sustained,
    )


def detect_all_onsets(
    tfr: TFRResult,
    baseline_window: tuple[float, float],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Run gamma onset detection on all channels.

    Returns
    -------
    pd.DataFrame
        Columns: channel, onset_time, onset_confidence, snr, peak_gamma, sustained.
    """
    gamma = compute_gamma_timecourse(tfr, config)

    results = []
    for ch_idx, ch_name in enumerate(tfr.ch_names):
        result = detect_gamma_onset(
            gamma[ch_idx],
            tfr.times,
            ch_name,
            baseline_window,
            config,
        )
        results.append({
            "channel": result.channel,
            "onset_time": result.onset_time,
            "onset_confidence": result.onset_confidence,
            "snr": result.snr,
            "peak_gamma": result.peak_gamma,
            "sustained": result.sustained,
        })

    return pd.DataFrame(results)
