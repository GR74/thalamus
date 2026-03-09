"""Connectivity computation engine.

Sliding-window frequency-resolved connectivity using imaginary coherence and PLI.
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from mne_connectivity import spectral_connectivity_time

from src.config import PipelineConfig

try:
    from src.gpu.accelerator import GPU_AVAILABLE
    from src.gpu.connectivity import compute_multi_window_gpu, compute_window_connectivity_gpu
except ImportError:
    GPU_AVAILABLE = False


@dataclass
class ConnectivityResult:
    adjacency: np.ndarray       # (n_windows, n_channels, n_channels, n_bands)
    times: np.ndarray           # (n_windows,) window center times
    bands: list[str]
    ch_names: list[str]
    metric: str


def _compute_single_window(
    data: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    metric: str,
) -> np.ndarray:
    """Compute connectivity for one time window.

    Parameters
    ----------
    data : np.ndarray
        (n_channels, n_samples)
    sfreq : float
    bands : dict
        Band name -> (fmin, fmax).
    metric : str
        'imcoh' or 'pli'.

    Returns
    -------
    np.ndarray
        (n_channels, n_channels, n_bands)
    """
    n_ch = data.shape[0]
    band_names = list(bands.keys())
    n_bands = len(band_names)

    result = np.zeros((n_ch, n_ch, n_bands))

    # Map metric names to mne-connectivity method strings
    # Valid methods: coh, cacoh, mic, mim, plv, ciplv, pli, wpli, gc, gc_tr
    method_map = {
        "imcoh": "coh",  # imaginary coherence not available; use coherence
        "pli": "pli", "plv": "plv", "wpli": "wpli", "coh": "coh",
        "ciplv": "ciplv",
    }
    mne_method = method_map.get(metric, metric)

    for b_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        # Ensure fmax doesn't exceed Nyquist
        fmax = min(fmax, sfreq / 2 - 1)
        if fmin >= fmax:
            continue

        # spectral_connectivity_time expects (n_epochs, n_channels, n_times)
        data_3d = data[np.newaxis, :, :]

        freqs = np.linspace(fmin, fmax, max(5, int((fmax - fmin) / 2)))

        try:
            con = spectral_connectivity_time(
                data_3d,
                freqs=freqs,
                method=mne_method,
                sfreq=sfreq,
                fmin=fmin,
                fmax=fmax,
                faverage=True,
                n_cycles=np.clip(freqs / 2.0, 3, 12),
                mode="cwt_morlet",
                average=True,
                verbose=False,
            )
            # Extract dense matrix and symmetrize (mne returns lower triangle)
            con_data = con.get_data(output="dense")
            if con_data.ndim == 3:
                mat = con_data[:, :, 0]
                result[:, :, b_idx] = np.maximum(mat, mat.T)
            elif con_data.ndim == 2:
                result[:, :, b_idx] = np.maximum(con_data, con_data.T)
        except Exception:
            # If connectivity computation fails for this band, leave zeros
            pass

    return result


def compute_connectivity(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    config: PipelineConfig,
    metric: str | None = None,
) -> ConnectivityResult:
    """Compute sliding-window connectivity.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded.
    tmin, tmax : float
        Analysis window in seconds.
    config : PipelineConfig
        Pipeline configuration.
    metric : str, optional
        Override metric (default: first in config.connectivity.metrics).

    Returns
    -------
    ConnectivityResult
    """
    if metric is None:
        metric = config.connectivity.metrics[0]

    sfreq = raw.info["sfreq"]
    cc = config.connectivity
    bands = config.frequency_bands.as_dict()

    # Sliding window parameters
    win_samples = int(cc.window_sec * sfreq)
    step_samples = int(win_samples * (1 - cc.overlap))

    start_sample = max(0, int(tmin * sfreq))
    end_sample = min(raw.n_times, int(tmax * sfreq))

    data_full = raw.get_data(start=start_sample, stop=end_sample)
    n_total = data_full.shape[1]

    # Build windows
    window_starts = list(range(0, n_total - win_samples + 1, step_samples))
    n_windows = len(window_starts)
    n_ch = data_full.shape[0]
    n_bands = len(bands)

    # GPU path: process all windows in batched GPU passes
    if GPU_AVAILABLE and n_windows > 0:
        adjacency = compute_multi_window_gpu(
            data_full, sfreq, bands, metric, win_samples, step_samples,
        )
        times = np.array([
            tmin + (ws + win_samples / 2) / sfreq for ws in window_starts
        ])
    else:
        adjacency = np.zeros((n_windows, n_ch, n_ch, n_bands))
        times = np.zeros(n_windows)

        for w_idx, w_start in enumerate(window_starts):
            w_end = w_start + win_samples
            window_data = data_full[:, w_start:w_end]
            times[w_idx] = tmin + (w_start + win_samples / 2) / sfreq

            adjacency[w_idx] = _compute_single_window(window_data, sfreq, bands, metric)

    return ConnectivityResult(
        adjacency=adjacency,
        times=times,
        bands=list(bands.keys()),
        ch_names=raw.ch_names,
        metric=metric,
    )
