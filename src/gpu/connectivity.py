"""GPU-accelerated connectivity computation.

Replaces mne_connectivity.spectral_connectivity_time with custom
PyTorch implementation using batched Morlet CWT + vectorized coherence/PLI.
"""

from __future__ import annotations

import numpy as np
import torch

from src.gpu.accelerator import get_device, to_numpy, to_tensor
from src.gpu.wavelets import cwt_morlet_complex_gpu


def _get_pairs_indices(n_ch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate upper-triangle channel pair indices."""
    idx_i, idx_j = torch.triu_indices(n_ch, n_ch, offset=1, device=device)
    return idx_i, idx_j


def coherence_from_cwt(
    cwt: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
) -> torch.Tensor:
    """Compute coherence for all channel pairs from CWT coefficients.

    Parameters
    ----------
    cwt : Tensor of shape (n_ch, n_freqs, n_times) complex
    idx_i, idx_j : pair index tensors

    Returns
    -------
    coh : Tensor of shape (n_pairs, n_freqs)
    """
    # Extract channel pair data
    xi = cwt[idx_i]  # (n_pairs, n_freqs, n_times)
    xj = cwt[idx_j]

    # Cross-spectral density: Sxy = mean(Xi * conj(Xj))
    sxy = torch.mean(xi * torch.conj(xj), dim=-1)  # (n_pairs, n_freqs)
    sxx = torch.mean(torch.abs(xi)**2, dim=-1)
    syy = torch.mean(torch.abs(xj)**2, dim=-1)

    # Coherence = |Sxy| / sqrt(Sxx * Syy)
    denom = torch.sqrt(sxx * syy).clamp(min=1e-12)
    coh = torch.abs(sxy) / denom

    return coh  # (n_pairs, n_freqs)


def pli_from_cwt(
    cwt: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
) -> torch.Tensor:
    """Compute Phase Lag Index for all channel pairs from CWT coefficients.

    Parameters
    ----------
    cwt : Tensor of shape (n_ch, n_freqs, n_times) complex
    idx_i, idx_j : pair index tensors

    Returns
    -------
    pli : Tensor of shape (n_pairs, n_freqs)
    """
    xi = cwt[idx_i]
    xj = cwt[idx_j]

    # Cross-spectrum
    sxy = xi * torch.conj(xj)  # (n_pairs, n_freqs, n_times)

    # PLI = |mean(sign(imag(Sxy)))|
    pli = torch.abs(torch.mean(torch.sign(sxy.imag), dim=-1))

    return pli  # (n_pairs, n_freqs)


def compute_window_connectivity_gpu(
    data: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    metric: str,
) -> np.ndarray:
    """GPU replacement for _compute_single_window.

    Parameters
    ----------
    data : array of shape (n_channels, n_samples)
    sfreq : float
    bands : dict of band_name -> (fmin, fmax)
    metric : 'coh' or 'pli'

    Returns
    -------
    result : array of shape (n_channels, n_channels, n_bands)
    """
    device = get_device()
    n_ch = data.shape[0]
    band_names = list(bands.keys())
    n_bands = len(band_names)
    result = np.zeros((n_ch, n_ch, n_bands))

    idx_i, idx_j = _get_pairs_indices(n_ch, device)

    for b_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        fmax = min(fmax, sfreq / 2 - 1)
        if fmin >= fmax:
            continue

        freqs = np.linspace(fmin, fmax, max(5, int((fmax - fmin) / 2)))
        n_cycles = np.clip(freqs / 2.0, 3, 12)

        # GPU CWT
        cwt = cwt_morlet_complex_gpu(data, freqs, sfreq, n_cycles)

        # Compute metric
        if metric in ("coh", "imcoh"):
            values = coherence_from_cwt(cwt, idx_i, idx_j)
        elif metric == "pli":
            values = pli_from_cwt(cwt, idx_i, idx_j)
        else:
            values = coherence_from_cwt(cwt, idx_i, idx_j)

        # Average across frequencies in this band
        band_values = to_numpy(values.mean(dim=-1))  # (n_pairs,)

        # Fill symmetric matrix
        mat = np.zeros((n_ch, n_ch))
        i_np = to_numpy(idx_i)
        j_np = to_numpy(idx_j)
        mat[i_np, j_np] = band_values
        mat[j_np, i_np] = band_values
        result[:, :, b_idx] = mat

    return result


def compute_multi_window_gpu(
    data_full: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    metric: str,
    win_samples: int,
    step_samples: int,
) -> np.ndarray:
    """Process ALL connectivity windows in batched GPU passes.

    Parameters
    ----------
    data_full : array of shape (n_channels, n_total_samples)
    sfreq : float
    bands : dict of band_name -> (fmin, fmax)
    metric : 'coh' or 'pli'
    win_samples : int, window size in samples
    step_samples : int, step size in samples

    Returns
    -------
    adjacency : array of shape (n_windows, n_channels, n_channels, n_bands)
    """
    device = get_device()
    n_ch, n_total = data_full.shape
    band_names = list(bands.keys())
    n_bands = len(band_names)

    # Build windows
    window_starts = list(range(0, n_total - win_samples + 1, step_samples))
    n_windows = len(window_starts)

    if n_windows == 0:
        return np.zeros((0, n_ch, n_ch, n_bands))

    # Stack all windows: (n_windows, n_ch, win_samples)
    windows = np.stack([
        data_full[:, ws:ws + win_samples] for ws in window_starts
    ])

    idx_i, idx_j = _get_pairs_indices(n_ch, device)
    adjacency = np.zeros((n_windows, n_ch, n_ch, n_bands))

    for b_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        fmax_adj = min(fmax, sfreq / 2 - 1)
        if fmin >= fmax_adj:
            continue

        freqs = np.linspace(fmin, fmax_adj, max(5, int((fmax_adj - fmin) / 2)))
        n_cycles = np.clip(freqs / 2.0, 3, 12)

        # Process windows in batches to fit in VRAM
        batch_size = _compute_batch_size(n_ch, win_samples, len(freqs))

        for batch_start in range(0, n_windows, batch_size):
            batch_end = min(batch_start + batch_size, n_windows)
            batch = windows[batch_start:batch_end]  # (batch, n_ch, win_samples)
            n_batch = batch.shape[0]

            # Reshape to (batch * n_ch, win_samples) for CWT
            flat = batch.reshape(n_batch * n_ch, win_samples)
            cwt_flat = cwt_morlet_complex_gpu(flat, freqs, sfreq, n_cycles)
            # cwt_flat: (batch * n_ch, n_freqs, win_samples)

            # Reshape back: (batch, n_ch, n_freqs, win_samples)
            cwt_4d = cwt_flat.reshape(n_batch, n_ch, len(freqs), win_samples)

            # Compute metric for each window in the batch
            for w in range(n_batch):
                cwt_w = cwt_4d[w]  # (n_ch, n_freqs, win_samples)

                if metric in ("coh", "imcoh"):
                    values = coherence_from_cwt(cwt_w, idx_i, idx_j)
                elif metric == "pli":
                    values = pli_from_cwt(cwt_w, idx_i, idx_j)
                else:
                    values = coherence_from_cwt(cwt_w, idx_i, idx_j)

                band_values = to_numpy(values.mean(dim=-1))

                mat = np.zeros((n_ch, n_ch))
                i_np = to_numpy(idx_i)
                j_np = to_numpy(idx_j)
                mat[i_np, j_np] = band_values
                mat[j_np, i_np] = band_values
                adjacency[batch_start + w, :, :, b_idx] = mat

    return adjacency


def _compute_batch_size(n_ch: int, n_times: int, n_freqs: int) -> int:
    """Estimate how many windows we can fit in GPU memory at once."""
    try:
        mem = torch.cuda.get_device_properties(0).total_mem
        # Each window needs: n_ch * n_freqs * n_times * 8 bytes (complex64)
        per_window = n_ch * n_freqs * n_times * 8
        # Use at most 50% of VRAM
        available = mem * 0.5
        batch = max(1, int(available / per_window))
        return min(batch, 64)  # cap at 64
    except Exception:
        return 8
