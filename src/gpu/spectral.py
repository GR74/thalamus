"""GPU-accelerated spectral analysis functions.

Provides GPU versions of TFR, Hilbert transform, bandpass filtering,
and Welch CSD for PSI computation.
"""

from __future__ import annotations

import numpy as np
import torch

from src.gpu.accelerator import get_device, to_numpy, to_tensor
from src.gpu.wavelets import cwt_morlet_gpu


def compute_tfr_gpu(
    data: np.ndarray,
    freqs: np.ndarray,
    sfreq: float,
    n_cycles: np.ndarray,
) -> np.ndarray:
    """GPU replacement for mne.time_frequency.tfr_array_morlet.

    Parameters
    ----------
    data : array of shape (n_channels, n_times)
    freqs : array of shape (n_freqs,)
    sfreq : float
    n_cycles : array of shape (n_freqs,)

    Returns
    -------
    power : array of shape (n_channels, n_freqs, n_times)
    """
    return cwt_morlet_gpu(data, freqs, sfreq, n_cycles)


def hilbert_gpu(data: np.ndarray) -> np.ndarray:
    """Compute analytic signal via FFT-based Hilbert transform on GPU.

    Parameters
    ----------
    data : array of shape (n_channels, n_times) or (n_times,)

    Returns
    -------
    analytic : complex array, same shape as input
    """
    device = get_device()
    squeeze = False
    if data.ndim == 1:
        data = data[np.newaxis, :]
        squeeze = True

    x = to_tensor(data.astype(np.float32))
    n = x.shape[-1]

    # FFT
    X = torch.fft.fft(x, dim=-1)

    # Create the Hilbert multiplier: h[0]=1, h[1:N/2]=2, h[N/2]=1, h[N/2+1:]=0
    h = torch.zeros(n, device=device)
    h[0] = 1.0
    if n % 2 == 0:
        h[1:n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1:(n + 1) // 2] = 2.0

    # Apply
    analytic = torch.fft.ifft(X * h, dim=-1)

    result = to_numpy(analytic).astype(np.complex128)
    if squeeze:
        result = result[0]
    return result


def bandpass_gpu(
    data: np.ndarray,
    fmin: float,
    fmax: float,
    sfreq: float,
) -> np.ndarray:
    """FFT-based bandpass filter on GPU.

    Parameters
    ----------
    data : array of shape (n_channels, n_times) or (n_times,)
    fmin, fmax : band edges in Hz
    sfreq : sampling frequency

    Returns
    -------
    filtered : same shape as input
    """
    device = get_device()
    squeeze = False
    if data.ndim == 1:
        data = data[np.newaxis, :]
        squeeze = True

    x = to_tensor(data.astype(np.float32))
    n = x.shape[-1]

    # FFT
    X = torch.fft.rfft(x, dim=-1)

    # Frequency axis
    freqs = torch.fft.rfftfreq(n, d=1.0 / sfreq, device=device)

    # Bandpass mask with smooth roll-off (cosine taper at edges)
    transition = max(1.0, (fmax - fmin) * 0.05)  # 5% transition band

    mask = torch.zeros_like(freqs)
    in_band = (freqs >= fmin) & (freqs <= fmax)
    mask[in_band] = 1.0

    # Smooth lower edge
    lower_trans = (freqs >= (fmin - transition)) & (freqs < fmin)
    if lower_trans.any():
        mask[lower_trans] = 0.5 * (1 + torch.cos(
            np.pi * (fmin - freqs[lower_trans]) / transition
        ))

    # Smooth upper edge
    upper_trans = (freqs > fmax) & (freqs <= (fmax + transition))
    if upper_trans.any():
        mask[upper_trans] = 0.5 * (1 + torch.cos(
            np.pi * (freqs[upper_trans] - fmax) / transition
        ))

    # Apply filter
    X_filtered = X * mask
    result = torch.fft.irfft(X_filtered, n=n, dim=-1)

    out = to_numpy(result)
    if squeeze:
        out = out[0]
    return out


def welch_csd_gpu(
    data: np.ndarray,
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
    n_fft: int = 512,
    noverlap: int = 256,
    sfreq: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched Welch cross-spectral density on GPU.

    Computes CSD for all channel pairs simultaneously.

    Parameters
    ----------
    data : array of shape (n_channels, n_times)
    pairs_i, pairs_j : arrays of channel indices for each pair
    n_fft : FFT window size
    noverlap : overlap between windows
    sfreq : sampling frequency

    Returns
    -------
    csd : complex array of shape (n_pairs, n_fft_bins)
    freqs : array of shape (n_fft_bins,)
    """
    device = get_device()
    n_ch, n_times = data.shape
    n_pairs = len(pairs_i)
    step = n_fft - noverlap

    # Segment data into overlapping windows
    starts = list(range(0, n_times - n_fft + 1, step))
    n_segs = len(starts)

    if n_segs == 0:
        n_bins = n_fft // 2 + 1
        return np.zeros((n_pairs, n_bins), dtype=np.complex128), np.fft.rfftfreq(n_fft, 1.0 / sfreq)

    # Stack segments: (n_segs, n_ch, n_fft)
    segments = np.stack([data[:, s:s + n_fft] for s in starts])

    x = to_tensor(segments.astype(np.float32))  # (n_segs, n_ch, n_fft)

    # Apply Hanning window
    window = torch.hann_window(n_fft, device=device)
    x = x * window

    # FFT: (n_segs, n_ch, n_fft_bins)
    X = torch.fft.rfft(x, dim=-1)

    # Extract pair data
    Xi = X[:, pairs_i, :]  # (n_segs, n_pairs, n_fft_bins)
    Xj = X[:, pairs_j, :]

    # Cross-spectral density: mean across segments
    csd = torch.mean(Xi * torch.conj(Xj), dim=0)  # (n_pairs, n_fft_bins)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sfreq)
    return to_numpy(csd).astype(np.complex128), freqs


def batch_pac_gpu(
    data: np.ndarray,
    phase_band: tuple[float, float],
    amp_band: tuple[float, float],
    sfreq: float,
    n_bins: int = 18,
) -> np.ndarray:
    """Compute PAC modulation index for all channel pairs on GPU.

    Parameters
    ----------
    data : array of shape (n_channels, n_times)
    phase_band : (fmin, fmax) for phase extraction
    amp_band : (fmin, fmax) for amplitude extraction
    sfreq : sampling frequency
    n_bins : number of phase bins

    Returns
    -------
    mi_matrix : array of shape (n_channels, n_channels)
        Modulation index for each (phase_channel, amp_channel) pair.
    """
    device = get_device()
    n_ch = data.shape[0]

    # Bandpass filter all channels for both bands
    phase_filtered = bandpass_gpu(data, phase_band[0], phase_band[1], sfreq)
    amp_filtered = bandpass_gpu(data, amp_band[0], amp_band[1], sfreq)

    # Hilbert transform
    phase_analytic = hilbert_gpu(phase_filtered)
    amp_analytic = hilbert_gpu(amp_filtered)

    # Extract phase and amplitude
    phases = np.angle(phase_analytic)  # (n_ch, n_times)
    amplitudes = np.abs(amp_analytic)  # (n_ch, n_times)

    # Move to GPU for vectorized MI computation
    phases_gpu = to_tensor(phases.astype(np.float32))
    amps_gpu = to_tensor(amplitudes.astype(np.float32))

    # Phase bins
    bin_edges = torch.linspace(-np.pi, np.pi, n_bins + 1, device=device)

    # Compute MI for all pairs
    mi_matrix = np.zeros((n_ch, n_ch))
    log_n_bins = np.log(n_bins)

    for i in range(n_ch):
        phase_i = phases_gpu[i]  # (n_times,)

        # Digitize phase into bins
        bin_idx = torch.bucketize(phase_i, bin_edges[1:-1])  # (n_times,)

        for j in range(n_ch):
            amp_j = amps_gpu[j]  # (n_times,)

            # Mean amplitude per bin
            mean_amp = torch.zeros(n_bins, device=device)
            for b in range(n_bins):
                mask = bin_idx == b
                if mask.any():
                    mean_amp[b] = amp_j[mask].mean()

            # Normalize to probability distribution
            total = mean_amp.sum()
            if total > 0:
                p = mean_amp / total
                p = p.clamp(min=1e-12)
                # KL divergence from uniform
                uniform = 1.0 / n_bins
                kl = (p * torch.log(p / uniform)).sum()
                mi_matrix[i, j] = kl.item() / log_n_bins

    return mi_matrix
