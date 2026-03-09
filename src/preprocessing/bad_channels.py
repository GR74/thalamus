"""Multi-criteria bad channel detection for SEEG.

Checks: flatline, kurtosis, line noise ratio, variance z-score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np
from scipy.stats import kurtosis

from src.config import PipelineConfig


@dataclass
class BadChannelReport:
    flatline: list[str] = field(default_factory=list)
    high_kurtosis: list[str] = field(default_factory=list)
    high_line_noise: list[str] = field(default_factory=list)
    high_variance: list[str] = field(default_factory=list)
    all_bad: list[str] = field(default_factory=list)


def detect_bad_channels(
    raw: mne.io.Raw, config: PipelineConfig,
) -> BadChannelReport:
    """Run all bad-channel detection criteria.

    Parameters
    ----------
    raw : mne.io.Raw
        Must be preloaded.
    config : PipelineConfig
        Uses bad_channel_detection sub-config.

    Returns
    -------
    BadChannelReport
        Lists of bad channels by each criterion plus union.
    """
    bcd = config.bad_channel_detection
    data = raw.get_data()  # (n_ch, n_samples)
    ch_names = raw.ch_names
    sfreq = raw.info["sfreq"]

    report = BadChannelReport()

    # 1. Flatline detection: std below threshold
    stds = np.std(data, axis=1)
    for i, ch in enumerate(ch_names):
        if stds[i] < bcd.flatline_threshold:
            report.flatline.append(ch)

    # 2. Kurtosis: catches spiky or abnormally flat distributions
    kurt_vals = kurtosis(data, axis=1, fisher=True)
    for i, ch in enumerate(ch_names):
        if abs(kurt_vals[i]) > bcd.kurtosis_threshold:
            report.high_kurtosis.append(ch)

    # 3. Line noise ratio: power at line_freq / broadband power
    n_fft = min(int(sfreq * 2), data.shape[1])
    for i, ch in enumerate(ch_names):
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
        psd = np.abs(np.fft.rfft(data[i, :n_fft])) ** 2

        line_freq = config.filters.line_freq
        line_band = (freqs >= line_freq - 2) & (freqs <= line_freq + 2)
        broad_band = (freqs >= 1) & (freqs <= sfreq / 2 - 1)

        if broad_band.sum() > 0 and line_band.sum() > 0:
            line_power = np.mean(psd[line_band])
            broad_power = np.mean(psd[broad_band])
            if broad_power > 0:
                ratio = line_power / broad_power
                if ratio > bcd.line_noise_ratio_threshold:
                    report.high_line_noise.append(ch)

    # 4. Variance z-score: outliers relative to other channels
    variances = np.var(data, axis=1)
    if len(variances) > 1:
        var_mean = np.mean(variances)
        var_std = np.std(variances)
        if var_std > 0:
            z_scores = (variances - var_mean) / var_std
            for i, ch in enumerate(ch_names):
                if abs(z_scores[i]) > bcd.variance_zscore_threshold:
                    report.high_variance.append(ch)

    # Union
    all_bad = set(
        report.flatline
        + report.high_kurtosis
        + report.high_line_noise
        + report.high_variance
    )
    report.all_bad = sorted(all_bad)

    return report
