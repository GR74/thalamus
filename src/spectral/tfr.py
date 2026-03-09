"""Time-frequency decomposition engine using Morlet wavelets.

Dense frequency sampling in gamma range (1-120 Hz), sparse in ripple (120-250 Hz).
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from mne.time_frequency import tfr_array_morlet

from src.config import PipelineConfig

try:
    from src.gpu.accelerator import GPU_AVAILABLE, get_device_name
    from src.gpu.spectral import compute_tfr_gpu
except ImportError:
    GPU_AVAILABLE = False


@dataclass
class TFRResult:
    power: np.ndarray      # (n_channels, n_freqs, n_times)
    freqs: np.ndarray      # (n_freqs,)
    times: np.ndarray      # (n_times,)
    ch_names: list[str]
    sfreq: float
    baseline_applied: bool


def compute_tfr(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    config: PipelineConfig,
    baseline_window: tuple[float, float] | None = None,
) -> TFRResult:
    """Compute time-frequency representation using Morlet wavelets.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed raw data (preloaded).
    tmin, tmax : float
        Time window in seconds (absolute time in recording).
    config : PipelineConfig
        Pipeline configuration.
    baseline_window : tuple, optional
        (start, end) in seconds for baseline normalization (z-score).
        If None, no baseline correction applied.

    Returns
    -------
    TFRResult
        Time-frequency power matrix with metadata.
    """
    sfreq = raw.info["sfreq"]
    tfr_cfg = config.tfr

    # Build frequency array: dense in 1-120 Hz, sparse in 120-250 Hz
    freqs = tfr_cfg.get_freqs()
    n_cycles = tfr_cfg.get_n_cycles(freqs)

    # Extract data segment
    start_sample = int(tmin * sfreq)
    end_sample = int(tmax * sfreq)
    start_sample = max(0, start_sample)
    end_sample = min(raw.n_times, end_sample)

    data = raw.get_data(start=start_sample, stop=end_sample)
    n_channels, n_times = data.shape
    times = np.arange(n_times) / sfreq + tmin

    # Compute TFR — GPU or CPU
    if GPU_AVAILABLE:
        power = compute_tfr_gpu(data, freqs, sfreq, n_cycles)
    else:
        # Reshape for tfr_array_morlet: (n_epochs, n_channels, n_times)
        data_3d = data[np.newaxis, :, :]
        power = tfr_array_morlet(
            data_3d,
            sfreq=sfreq,
            freqs=freqs,
            n_cycles=n_cycles,
            output="power",
            zero_mean=True,
            use_fft=True,
            decim=1,
            n_jobs=1,
            verbose=False,
        )
        # power shape: (1, n_channels, n_freqs, n_times)
        power = power[0]  # (n_channels, n_freqs, n_times)

    # Baseline normalization (z-score)
    baseline_applied = False
    if baseline_window is not None:
        bl_start = baseline_window[0]
        bl_end = baseline_window[1]
        bl_mask = (times >= bl_start) & (times <= bl_end)
        if bl_mask.sum() > 10:
            bl_data = power[:, :, bl_mask]
            bl_mean = bl_data.mean(axis=2, keepdims=True)
            bl_std = bl_data.std(axis=2, keepdims=True)
            bl_std[bl_std < 1e-20] = 1e-20
            power = (power - bl_mean) / bl_std
            baseline_applied = True

    return TFRResult(
        power=power,
        freqs=freqs,
        times=times,
        ch_names=raw.ch_names,
        sfreq=sfreq,
        baseline_applied=baseline_applied,
    )
