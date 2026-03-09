"""GPU-accelerated Morlet wavelet continuous wavelet transform.

Used by both TFR computation and connectivity estimation.
All operations run on GPU via PyTorch FFT.
"""

from __future__ import annotations

import numpy as np
import torch

from src.gpu.accelerator import get_device, to_numpy, to_tensor




def _compute_cwt_complex(
    data: np.ndarray,
    freqs: np.ndarray,
    sfreq: float,
    n_cycles: np.ndarray,
) -> torch.Tensor:
    """Core CWT using full complex FFT to preserve complex output.

    Returns complex tensor on GPU of shape (n_channels, n_freqs, n_times).
    """
    device = get_device()
    n_ch, n_times = data.shape

    # Compute max wavelet length
    sigmas_t = n_cycles / (2.0 * np.pi * freqs)
    max_wavelet_len = int(np.max(sigmas_t) * sfreq * 5) * 2 + 1

    total_fft = 1
    while total_fft < n_times + max_wavelet_len:
        total_fft *= 2

    # Build wavelets in frequency domain using full FFT
    wavelets_fft_list = []
    for f, nc in zip(freqs, n_cycles):
        sigma_t = nc / (2.0 * np.pi * f)
        t_len = int(sigma_t * sfreq * 5)
        t = np.arange(-t_len, t_len + 1) / sfreq

        gaussian = np.exp(-t**2 / (2 * sigma_t**2))
        wavelet = gaussian * np.exp(2j * np.pi * f * t)
        wavelet /= np.sqrt(0.5 * np.sum(np.abs(wavelet)**2))

        padded = np.zeros(total_fft, dtype=np.complex128)
        padded[:len(wavelet)] = wavelet
        wfft = np.fft.fft(padded)
        wavelets_fft_list.append(wfft)

    wavelets_fft = torch.tensor(
        np.stack(wavelets_fft_list), dtype=torch.complex64, device=device,
    )

    # Data to complex and FFT
    data_gpu = to_tensor(data.astype(np.float32))
    data_complex = data_gpu.to(torch.complex64)
    data_padded = torch.nn.functional.pad(data_complex, (0, total_fft - n_times))
    data_fft = torch.fft.fft(data_padded, dim=-1)  # (n_ch, total_fft)

    # Broadcast: (n_ch, 1, total_fft) * (1, n_freqs, total_fft)
    data_fft = data_fft.unsqueeze(1)
    wavelets_fft = wavelets_fft.unsqueeze(0)

    conv_fft = data_fft * wavelets_fft
    conv = torch.fft.ifft(conv_fft, dim=-1)  # complex output

    return conv[:, :, :n_times]


def cwt_morlet_gpu(
    data: np.ndarray,
    freqs: np.ndarray,
    sfreq: float,
    n_cycles: np.ndarray,
) -> np.ndarray:
    """Compute Morlet CWT on GPU, returning power.

    Parameters
    ----------
    data : array of shape (n_channels, n_times)
    freqs : array of shape (n_freqs,)
    sfreq : float
    n_cycles : array of shape (n_freqs,)

    Returns
    -------
    cwt_power : array of shape (n_channels, n_freqs, n_times)
    """
    cwt = _compute_cwt_complex(data, freqs, sfreq, n_cycles)
    power = (cwt.real**2 + cwt.imag**2)
    return to_numpy(power.float())


def cwt_morlet_complex_gpu(
    data: np.ndarray,
    freqs: np.ndarray,
    sfreq: float,
    n_cycles: np.ndarray,
) -> torch.Tensor:
    """Compute Morlet CWT on GPU, returning complex coefficients (stays on GPU).

    Parameters
    ----------
    data : array of shape (n_channels, n_times)
    freqs : array of shape (n_freqs,)
    sfreq : float
    n_cycles : array of shape (n_freqs,)

    Returns
    -------
    cwt_complex : Tensor of shape (n_channels, n_freqs, n_times) complex64
    """
    return _compute_cwt_complex(data, freqs, sfreq, n_cycles)


