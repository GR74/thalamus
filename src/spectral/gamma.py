"""Band power extraction, specializing in gamma (30-100 Hz)."""

from __future__ import annotations

import numpy as np

from src.config import PipelineConfig
from src.spectral.tfr import TFRResult


def extract_band_power(
    tfr: TFRResult, band: tuple[float, float],
) -> np.ndarray:
    """Extract mean power in a frequency band.

    Parameters
    ----------
    tfr : TFRResult
        Time-frequency result.
    band : tuple[float, float]
        (low_freq, high_freq) in Hz.

    Returns
    -------
    np.ndarray
        Shape (n_channels, n_times) — mean power in band.
    """
    freq_mask = (tfr.freqs >= band[0]) & (tfr.freqs <= band[1])
    if freq_mask.sum() == 0:
        raise ValueError(f"No frequencies in band {band}")
    return tfr.power[:, freq_mask, :].mean(axis=1)


def compute_gamma_timecourse(
    tfr: TFRResult, config: PipelineConfig,
) -> np.ndarray:
    """Extract gamma-band (30-100 Hz) power timecourse.

    Returns
    -------
    np.ndarray
        Shape (n_channels, n_times).
    """
    band = tuple(config.gamma_onset.band)
    return extract_band_power(tfr, band)


def compute_all_band_timecourses(
    tfr: TFRResult, config: PipelineConfig,
) -> dict[str, np.ndarray]:
    """Extract power timecourses for all configured frequency bands.

    Returns
    -------
    dict[str, np.ndarray]
        Band name -> (n_channels, n_times) array.
    """
    bands = config.frequency_bands.as_dict()
    result = {}
    for name, (lo, hi) in bands.items():
        freq_mask = (tfr.freqs >= lo) & (tfr.freqs <= hi)
        if freq_mask.sum() > 0:
            result[name] = tfr.power[:, freq_mask, :].mean(axis=1)
    return result
