"""Directional connectivity via Phase Slope Index (PSI).

Implements the Phase Slope Index (Nolte et al. 2008) for estimating
directional information flow between SEEG channels and thalamic/cortical
ROIs during seizure dynamics.

PSI is computed from the cross-spectral density: a positive PSI_ij indicates
that channel i leads channel j (information flows i -> j).
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd
from scipy.signal import csd

from src.config import PipelineConfig

try:
    from src.gpu.accelerator import GPU_AVAILABLE
    from src.gpu.spectral import welch_csd_gpu
except ImportError:
    GPU_AVAILABLE = False

THALAMIC_NUCLEI: set[str] = {"ANT", "PuM", "CM", "MD"}


@dataclass
class DirectionalConnectivityResult:
    """Result of PSI directional connectivity computation.

    Attributes
    ----------
    psi_matrix : np.ndarray
        (n_rois, n_rois) signed matrix. Positive value at [i, j] means
        ROI i drives ROI j.
    roi_names : list[str]
        Ordered ROI names corresponding to matrix axes.
    band : tuple[float, float]
        Frequency band (fmin, fmax) in Hz over which PSI was computed.
    net_direction : pd.DataFrame
        Summary table with columns: roi_from, roi_to, psi_value,
        direction_label. Only includes pairs with |PSI| > 0.
    """

    psi_matrix: np.ndarray
    roi_names: list[str]
    band: tuple[float, float]
    net_direction: pd.DataFrame


def _compute_channel_psi(
    data_i: np.ndarray,
    data_j: np.ndarray,
    sfreq: float,
    fmin: float,
    fmax: float,
    n_fft: int,
) -> float:
    """Compute PSI between two single-channel time series.

    Uses the Phase Slope Index formula from Nolte et al. (2008):
        PSI_ij = Im( sum_f  conj(C_ij(f)) * C_ij(f + df) )
    where C_ij(f) is the coherency (complex-valued) and the sum runs
    over frequency bins within [fmin, fmax].

    Parameters
    ----------
    data_i : np.ndarray
        (n_samples,) time series for channel i.
    data_j : np.ndarray
        (n_samples,) time series for channel j.
    sfreq : float
        Sampling frequency in Hz.
    fmin : float
        Lower frequency bound in Hz.
    fmax : float
        Upper frequency bound in Hz.
    n_fft : int
        FFT length (nperseg for Welch-style CSD estimation).

    Returns
    -------
    float
        Signed PSI value. Positive means channel i leads channel j.
    """
    noverlap = n_fft // 2

    # Cross-spectral density S_ij(f)
    freqs, s_ij = csd(
        data_i, data_j, fs=sfreq, nperseg=n_fft, noverlap=noverlap,
        window="hann",
    )
    # Auto-spectra S_ii(f) and S_jj(f)
    _, s_ii = csd(
        data_i, data_i, fs=sfreq, nperseg=n_fft, noverlap=noverlap,
        window="hann",
    )
    _, s_jj = csd(
        data_j, data_j, fs=sfreq, nperseg=n_fft, noverlap=noverlap,
        window="hann",
    )

    # Frequency resolution
    df = freqs[1] - freqs[0] if len(freqs) > 1 else sfreq / n_fft

    # Restrict to frequency band [fmin, fmax]
    band_mask = (freqs >= fmin) & (freqs <= fmax)
    band_indices = np.where(band_mask)[0]

    if len(band_indices) < 2:
        return 0.0

    # Compute coherency C_ij(f) = S_ij(f) / sqrt(S_ii(f) * S_jj(f))
    # with protection against near-zero auto-spectra
    denom = np.sqrt(np.abs(s_ii) * np.abs(s_jj))

    # Threshold: skip frequency bins where denominator is negligible
    eps = np.finfo(float).eps * 1e3
    valid = denom > eps

    coherency = np.zeros_like(s_ij)
    coherency[valid] = s_ij[valid] / denom[valid]

    # PSI = Im( sum_f conj(C_ij(f)) * C_ij(f + df) )
    # We iterate over consecutive frequency bin pairs within the band
    psi_sum = 0.0
    for idx in band_indices[:-1]:
        next_idx = idx + 1
        # Both bins must be valid and within band
        if not (valid[idx] and valid[next_idx]):
            continue
        if next_idx not in band_indices:
            continue
        psi_sum += np.imag(np.conj(coherency[idx]) * coherency[next_idx])

    return float(psi_sum)


def _build_net_direction(
    psi_matrix: np.ndarray,
    roi_names: list[str],
) -> pd.DataFrame:
    """Build a summary DataFrame of directional relationships.

    For each ROI pair (i, j) with i < j, if |PSI| > 0, create a row
    indicating the direction of information flow.

    Parameters
    ----------
    psi_matrix : np.ndarray
        (n_rois, n_rois) signed PSI matrix.
    roi_names : list[str]
        ROI names.

    Returns
    -------
    pd.DataFrame
        Columns: roi_from, roi_to, psi_value, direction_label.
    """
    rows: list[dict[str, object]] = []
    n_rois = len(roi_names)

    for i in range(n_rois):
        for j in range(i + 1, n_rois):
            psi_val = psi_matrix[i, j]
            if np.abs(psi_val) <= 0.0:
                continue

            if psi_val > 0:
                roi_from = roi_names[i]
                roi_to = roi_names[j]
            else:
                roi_from = roi_names[j]
                roi_to = roi_names[i]

            direction_label = f"{roi_from} \u2192 {roi_to}"

            rows.append({
                "roi_from": roi_from,
                "roi_to": roi_to,
                "psi_value": float(psi_val),
                "direction_label": direction_label,
            })

    return pd.DataFrame(rows, columns=["roi_from", "roi_to", "psi_value", "direction_label"])


def compute_psi(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    roi_mapping: dict[str, list[str]],
    band: tuple[float, float] = (30, 100),
    n_fft: int = 512,
    config: PipelineConfig | None = None,
) -> DirectionalConnectivityResult:
    """Compute Phase Slope Index at the ROI level.

    Extracts data from [tmin, tmax], computes channel-pair PSI using
    cross-spectral density, then aggregates to ROI level by averaging
    across all channel pairs within each ROI pair.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded SEEG data.
    tmin : float
        Start time in seconds.
    tmax : float
        End time in seconds.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names belonging to that ROI.
    band : tuple[float, float]
        Frequency band (fmin, fmax) in Hz for PSI computation.
        Default is gamma band (30, 100).
    n_fft : int
        FFT segment length in samples. Default 512.
    config : PipelineConfig, optional
        Pipeline configuration. If provided, band and n_fft are read
        from config.directional when not explicitly overridden.

    Returns
    -------
    DirectionalConnectivityResult
        ROI-level PSI matrix and net direction summary.
    """
    # Use config defaults if available and caller used default arguments
    if config is not None:
        if band == (30, 100) and hasattr(config, "directional"):
            band = (config.directional.band[0], config.directional.band[1])
        if n_fft == 512 and hasattr(config, "directional"):
            n_fft = config.directional.n_fft

    sfreq = raw.info["sfreq"]
    fmin, fmax = band

    # Extract data segment
    start_sample = max(0, int(tmin * sfreq))
    end_sample = min(raw.n_times, int(tmax * sfreq))
    data = raw.get_data(start=start_sample, stop=end_sample)
    ch_names = raw.ch_names

    ch_to_idx: dict[str, int] = {ch: i for i, ch in enumerate(ch_names)}

    # Sort ROI names for consistent ordering
    roi_names = sorted(roi_mapping.keys())
    n_rois = len(roi_names)

    # Compute channel-level PSI for all cross-ROI pairs, then aggregate
    psi_matrix = np.zeros((n_rois, n_rois))

    # Collect all unique channel pairs across ROIs
    all_pairs: list[tuple[int, int, int, int]] = []  # (ri, rj, ch_idx_a, ch_idx_b)
    for ri, roi_a in enumerate(roi_names):
        chs_a = [ch for ch in roi_mapping[roi_a] if ch in ch_to_idx]
        for rj, roi_b in enumerate(roi_names):
            if ri == rj:
                continue
            chs_b = [ch for ch in roi_mapping[roi_b] if ch in ch_to_idx]
            for ch_a in chs_a:
                idx_a = ch_to_idx[ch_a]
                for ch_b in chs_b:
                    idx_b = ch_to_idx[ch_b]
                    if idx_a != idx_b:
                        all_pairs.append((ri, rj, idx_a, idx_b))

    if GPU_AVAILABLE and all_pairs:
        # Batch GPU CSD for all pairs at once
        pairs_i = np.array([p[2] for p in all_pairs])
        pairs_j = np.array([p[3] for p in all_pairs])

        csd_all, csd_freqs = welch_csd_gpu(data, pairs_i, pairs_j, n_fft=n_fft, sfreq=sfreq)

        # Also need auto-spectra
        unique_chs = np.unique(np.concatenate([pairs_i, pairs_j]))
        auto_i = unique_chs
        auto_j = unique_chs
        auto_csd, _ = welch_csd_gpu(data, auto_i, auto_j, n_fft=n_fft, sfreq=sfreq)
        auto_map = {int(ch): k for k, ch in enumerate(unique_chs)}

        # Compute PSI for each pair from CSD
        band_mask = (csd_freqs >= fmin) & (csd_freqs <= fmax)
        band_idx = np.where(band_mask)[0]

        pair_psi_values: dict[tuple[int, int], list[float]] = {}
        for p_idx, (ri, rj, ci, cj) in enumerate(all_pairs):
            s_ij = csd_all[p_idx]
            s_ii = auto_csd[auto_map[ci]]
            s_jj = auto_csd[auto_map[cj]]

            denom = np.sqrt(np.abs(s_ii) * np.abs(s_jj))
            eps = np.finfo(float).eps * 1e3
            valid = denom > eps
            coherency = np.zeros_like(s_ij)
            coherency[valid] = s_ij[valid] / denom[valid]

            psi_sum = 0.0
            for idx in band_idx[:-1]:
                next_idx = idx + 1
                if valid[idx] and valid[next_idx] and next_idx in band_idx:
                    psi_sum += np.imag(np.conj(coherency[idx]) * coherency[next_idx])

            key = (ri, rj)
            if key not in pair_psi_values:
                pair_psi_values[key] = []
            pair_psi_values[key].append(psi_sum)

        for (ri, rj), vals in pair_psi_values.items():
            psi_matrix[ri, rj] = float(np.mean(vals))
    else:
        for ri, roi_a in enumerate(roi_names):
            chs_a = [ch for ch in roi_mapping[roi_a] if ch in ch_to_idx]
            for rj, roi_b in enumerate(roi_names):
                if ri == rj:
                    continue
                chs_b = [ch for ch in roi_mapping[roi_b] if ch in ch_to_idx]
                if not chs_a or not chs_b:
                    continue

                pair_psi_list: list[float] = []
                for ch_a in chs_a:
                    idx_a = ch_to_idx[ch_a]
                    for ch_b in chs_b:
                        idx_b = ch_to_idx[ch_b]
                        if idx_a == idx_b:
                            continue
                        psi_val = _compute_channel_psi(
                            data[idx_a], data[idx_b],
                            sfreq=sfreq, fmin=fmin, fmax=fmax, n_fft=n_fft,
                        )
                        pair_psi_list.append(psi_val)

                if pair_psi_list:
                    psi_matrix[ri, rj] = float(np.mean(pair_psi_list))

    # Build summary DataFrame
    net_direction = _build_net_direction(psi_matrix, roi_names)

    return DirectionalConnectivityResult(
        psi_matrix=psi_matrix,
        roi_names=roi_names,
        band=band,
        net_direction=net_direction,
    )


def compute_psi_dynamic(
    raw: mne.io.Raw,
    tmin: float,
    tmax: float,
    roi_mapping: dict[str, list[str]],
    band: tuple[float, float] = (30, 100),
    window_sec: float = 4.0,
    overlap: float = 0.75,
    config: PipelineConfig | None = None,
) -> tuple[list[DirectionalConnectivityResult], np.ndarray]:
    """Compute sliding-window PSI for dynamic directional analysis.

    Divides the time range [tmin, tmax] into overlapping windows and
    computes ROI-level PSI for each window.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded SEEG data.
    tmin : float
        Start time in seconds.
    tmax : float
        End time in seconds.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names belonging to that ROI.
    band : tuple[float, float]
        Frequency band (fmin, fmax) in Hz. Default (30, 100).
    window_sec : float
        Window length in seconds. Default 4.0.
    overlap : float
        Fractional overlap between consecutive windows (0 to <1).
        Default 0.75.
    config : PipelineConfig, optional
        Pipeline configuration. If provided, window_sec and overlap
        default to config.connectivity values.

    Returns
    -------
    tuple[list[DirectionalConnectivityResult], np.ndarray]
        List of per-window PSI results and array of window center
        times in seconds.
    """
    # Use config defaults if available
    if config is not None:
        if window_sec == 4.0 and hasattr(config, "connectivity"):
            window_sec = config.connectivity.window_sec
        if overlap == 0.75 and hasattr(config, "connectivity"):
            overlap = config.connectivity.overlap

    sfreq = raw.info["sfreq"]
    win_samples = int(window_sec * sfreq)
    step_samples = int(win_samples * (1.0 - overlap))

    # Determine sample range
    start_sample = max(0, int(tmin * sfreq))
    end_sample = min(raw.n_times, int(tmax * sfreq))
    n_total = end_sample - start_sample

    # Build window start positions (relative to start_sample)
    window_starts = list(range(0, n_total - win_samples + 1, step_samples))

    if not window_starts:
        # Segment too short for even one full window; use entire segment
        result = compute_psi(
            raw, tmin, tmax, roi_mapping,
            band=band, config=config,
        )
        center_time = (tmin + tmax) / 2.0
        return [result], np.array([center_time])

    results: list[DirectionalConnectivityResult] = []
    times = np.zeros(len(window_starts))

    for w_idx, w_start in enumerate(window_starts):
        # Convert window boundaries to absolute times
        w_tmin = tmin + w_start / sfreq
        w_tmax = w_tmin + window_sec

        # Clamp to data range
        w_tmax = min(w_tmax, tmax)

        # Window center time
        times[w_idx] = (w_tmin + w_tmax) / 2.0

        result = compute_psi(
            raw, w_tmin, w_tmax, roi_mapping,
            band=band, config=config,
        )
        results.append(result)

    return results, times
