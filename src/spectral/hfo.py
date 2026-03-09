"""High-frequency oscillation (HFO) detection for SEEG data.

Detects ripples (80-250 Hz) and fast ripples (250-500 Hz) using an
RMS-envelope thresholding approach.  Events are filtered by duration,
minimum cycle count, and peak amplitude.  Provides per-channel rates,
co-occurrence analysis, and SOZ enrichment testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal as sig
from scipy.stats import mannwhitneyu

from src.config import HFOConfig, PipelineConfig


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class HFOEvent:
    channel: str
    start_time: float
    end_time: float
    duration_ms: float
    peak_amplitude: float
    peak_frequency: float
    hfo_type: str  # "ripple" or "fast_ripple"


@dataclass
class HFOResult:
    events: list[HFOEvent]
    rates: pd.DataFrame        # channel, roi, ripple_rate, fast_ripple_rate (per min)
    co_occurrence: pd.DataFrame  # channel pairs with co-occurring HFOs
    soz_enrichment: dict       # whether HFO rates are higher in SOZ vs non-SOZ


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bandpass_filter(
    data: np.ndarray,
    sfreq: float,
    low: float,
    high: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_times).
    sfreq : float
        Sampling frequency in Hz.
    low, high : float
        Band edges in Hz.
    order : int
        Filter order (default 4).

    Returns
    -------
    np.ndarray
        Filtered data, same shape as input.
    """
    nyq = sfreq / 2.0
    # Clamp to Nyquist
    if high >= nyq:
        high = nyq - 1.0
    if low >= high:
        raise ValueError(
            f"Cannot bandpass {low}-{high} Hz at sfreq={sfreq} Hz "
            f"(Nyquist={nyq} Hz)"
        )
    sos = sig.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sig.sosfiltfilt(sos, data, axis=-1)


def _rms_envelope(data: np.ndarray, win_samples: int) -> np.ndarray:
    """Compute sliding-window RMS envelope.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_times).
    win_samples : int
        Window length in samples.

    Returns
    -------
    np.ndarray
        RMS envelope, same shape as input.
    """
    win_samples = max(win_samples, 1)
    kernel = np.ones(win_samples) / win_samples
    squared = data ** 2
    # Convolve each channel independently
    envelope = np.zeros_like(squared)
    for ch in range(squared.shape[0]):
        envelope[ch] = np.convolve(squared[ch], kernel, mode="same")
    return np.sqrt(envelope)


def _peak_frequency(
    segment: np.ndarray,
    sfreq: float,
    band: tuple[float, float],
) -> float:
    """Estimate peak frequency of a 1-D signal segment via Welch PSD.

    Parameters
    ----------
    segment : np.ndarray
        1-D time-series for a single event.
    sfreq : float
        Sampling frequency.
    band : tuple[float, float]
        Frequency band of interest.

    Returns
    -------
    float
        Peak frequency in Hz within the band.
    """
    nperseg = min(len(segment), 256)
    if nperseg < 4:
        return (band[0] + band[1]) / 2.0
    freqs, psd = sig.welch(segment, fs=sfreq, nperseg=nperseg)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if mask.sum() == 0:
        return (band[0] + band[1]) / 2.0
    return float(freqs[mask][np.argmax(psd[mask])])


def _merge_events(
    events: list[HFOEvent],
    merge_gap_ms: float,
) -> list[HFOEvent]:
    """Merge HFO events on the same channel that are closer than *merge_gap_ms*.

    When two events are merged the resulting event spans from the earliest
    start to the latest end.  Peak amplitude and frequency are taken from the
    event with the higher peak amplitude.

    Parameters
    ----------
    events : list[HFOEvent]
        Events sorted by (channel, start_time).
    merge_gap_ms : float
        Maximum gap in milliseconds between events to merge.

    Returns
    -------
    list[HFOEvent]
        Merged events list.
    """
    if len(events) <= 1:
        return list(events)

    gap_sec = merge_gap_ms / 1000.0
    sorted_events = sorted(events, key=lambda e: (e.channel, e.hfo_type, e.start_time))
    merged: list[HFOEvent] = [sorted_events[0]]

    for ev in sorted_events[1:]:
        prev = merged[-1]
        if (
            ev.channel == prev.channel
            and ev.hfo_type == prev.hfo_type
            and (ev.start_time - prev.end_time) <= gap_sec
        ):
            # Merge: extend duration, keep highest peak
            new_end = max(prev.end_time, ev.end_time)
            if ev.peak_amplitude > prev.peak_amplitude:
                peak_amp = ev.peak_amplitude
                peak_freq = ev.peak_frequency
            else:
                peak_amp = prev.peak_amplitude
                peak_freq = prev.peak_frequency
            merged[-1] = HFOEvent(
                channel=prev.channel,
                start_time=prev.start_time,
                end_time=new_end,
                duration_ms=(new_end - prev.start_time) * 1000.0,
                peak_amplitude=peak_amp,
                peak_frequency=peak_freq,
                hfo_type=prev.hfo_type,
            )
        else:
            merged.append(ev)

    return merged


def _detect_single_band(
    data: np.ndarray,
    sfreq: float,
    ch_names: list[str],
    band: tuple[float, float],
    hfo_type: str,
    tmin: float,
    config: HFOConfig,
) -> list[HFOEvent]:
    """Detect HFO events in one frequency band across all channels.

    Steps
    -----
    1. Bandpass filter in *band*.
    2. Compute RMS envelope (3 ms window for ripples, 1 ms for fast ripples).
    3. Threshold at mean + threshold_sd * std per channel.
    4. Find contiguous above-threshold segments.
    5. Filter by duration, minimum cycles, and peak amplitude.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_channels, n_times), raw (unfiltered) data.
    sfreq : float
        Sampling frequency in Hz.
    ch_names : list[str]
        Channel names matching first axis of *data*.
    band : tuple[float, float]
        (low, high) frequency in Hz.
    hfo_type : str
        ``"ripple"`` or ``"fast_ripple"``.
    tmin : float
        Absolute time of the first sample (seconds).
    config : HFOConfig
        Detection parameters.

    Returns
    -------
    list[HFOEvent]
        Detected events for this band.
    """
    n_channels, n_times = data.shape
    events: list[HFOEvent] = []

    # ---- 1. Bandpass filter ----
    try:
        filtered = _bandpass_filter(data, sfreq, band[0], band[1])
    except ValueError:
        # Band exceeds Nyquist — nothing to detect
        return events

    # ---- 2. RMS envelope ----
    win_ms = 3.0 if hfo_type == "ripple" else 1.0
    win_samples = max(1, int(win_ms / 1000.0 * sfreq))
    envelope = _rms_envelope(filtered, win_samples)

    # Precompute minimum-samples for duration and cycle count constraints
    min_dur_samples = max(1, int(config.min_duration_ms / 1000.0 * sfreq))
    max_dur_samples = int(config.max_duration_ms / 1000.0 * sfreq)
    centre_freq = (band[0] + band[1]) / 2.0
    min_cycle_samples = max(1, int(config.min_cycles / centre_freq * sfreq))

    for ch_idx in range(n_channels):
        env = envelope[ch_idx]
        ch_filt = filtered[ch_idx]

        # ---- 3. Threshold ----
        mu = np.mean(env)
        sd = np.std(env)
        if sd < 1e-20:
            continue
        threshold = mu + config.threshold_sd * sd
        peak_amp_threshold = mu + config.min_peak_amplitude_sd * sd

        above = env > threshold

        # ---- 4. Find contiguous above-threshold segments ----
        i = 0
        while i < n_times:
            if above[i]:
                j = i
                while j < n_times and above[j]:
                    j += 1
                seg_len = j - i

                # ---- 5. Filter by duration ----
                if min_dur_samples <= seg_len <= max_dur_samples:
                    # Check minimum cycles
                    if seg_len >= min_cycle_samples:
                        seg_env = env[i:j]
                        seg_peak = float(np.max(seg_env))

                        # Verify peak amplitude
                        if seg_peak >= peak_amp_threshold:
                            start_t = tmin + i / sfreq
                            end_t = tmin + j / sfreq
                            dur_ms = seg_len / sfreq * 1000.0

                            # Peak frequency from the filtered segment
                            seg_raw = ch_filt[i:j]
                            peak_freq = _peak_frequency(seg_raw, sfreq, band)

                            events.append(HFOEvent(
                                channel=ch_names[ch_idx],
                                start_time=start_t,
                                end_time=end_t,
                                duration_ms=dur_ms,
                                peak_amplitude=seg_peak,
                                peak_frequency=peak_freq,
                                hfo_type=hfo_type,
                            ))

                i = j
            else:
                i += 1

    return events


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_hfos(
    raw,
    tmin: float | None = None,
    tmax: float | None = None,
    config: PipelineConfig | None = None,
    roi_mapping: dict[str, str] | None = None,
    soz_channels: list[str] | None = None,
) -> HFOResult:
    """Detect ripple and fast-ripple HFOs from an MNE Raw object.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw SEEG recording (should already be preprocessed).
    tmin, tmax : float | None
        Time window (seconds) to analyse.  Defaults to full recording.
    config : PipelineConfig | None
        Pipeline configuration.  If ``None``, default ``HFOConfig`` is used.
    roi_mapping : dict[str, str] | None
        Channel name -> ROI label mapping for rate aggregation.
    soz_channels : list[str] | None
        List of channels in the seizure onset zone.  If provided,
        SOZ enrichment is computed.

    Returns
    -------
    HFOResult
    """
    hfo_cfg: HFOConfig
    if config is not None:
        hfo_cfg = config.hfo
        sfreq = config.sampling_rate
    else:
        hfo_cfg = HFOConfig()
        sfreq = raw.info["sfreq"]

    # Extract data in the requested window
    if tmin is None:
        tmin = raw.times[0]
    if tmax is None:
        tmax = raw.times[-1]

    data, times = raw.get_data(tmin=tmin, tmax=tmax, return_times=True)
    ch_names = list(raw.ch_names)

    # Ensure consistent sfreq from the raw object
    sfreq = raw.info["sfreq"]

    # Detect ripples
    ripple_band = tuple(hfo_cfg.ripple_band)
    ripple_events = _detect_single_band(
        data, sfreq, ch_names, ripple_band, "ripple", tmin, hfo_cfg,
    )

    # Detect fast ripples
    fr_band = tuple(hfo_cfg.fast_ripple_band)
    fr_events = _detect_single_band(
        data, sfreq, ch_names, fr_band, "fast_ripple", tmin, hfo_cfg,
    )

    # Merge nearby events within each band
    all_events = _merge_events(ripple_events, hfo_cfg.merge_gap_ms)
    all_events += _merge_events(fr_events, hfo_cfg.merge_gap_ms)

    # Compute rates
    duration_sec = tmax - tmin
    rates_df = compute_hfo_rates(all_events, ch_names, duration_sec, roi_mapping)

    # Co-occurrence
    cooc_df = compute_hfo_cooccurrence(all_events)

    # SOZ enrichment
    if soz_channels is not None and len(soz_channels) > 0:
        enrichment = compute_soz_enrichment(rates_df, soz_channels)
    else:
        enrichment = {}

    return HFOResult(
        events=all_events,
        rates=rates_df,
        co_occurrence=cooc_df,
        soz_enrichment=enrichment,
    )


def compute_hfo_rates(
    events: list[HFOEvent],
    ch_names: list[str],
    duration_sec: float,
    roi_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Compute HFO rates (events per minute) per channel and ROI.

    Parameters
    ----------
    events : list[HFOEvent]
        Detected HFO events.
    ch_names : list[str]
        All channel names (including those with zero events).
    duration_sec : float
        Total analysis window duration in seconds.
    roi_mapping : dict[str, str] | None
        Channel name -> ROI label.

    Returns
    -------
    pd.DataFrame
        Columns: channel, roi, ripple_rate, fast_ripple_rate, total_rate.
        Rates are events per minute.
    """
    duration_min = duration_sec / 60.0
    if duration_min <= 0:
        duration_min = 1e-10  # prevent division by zero

    # Count events per channel and type
    ripple_counts: dict[str, int] = {}
    fr_counts: dict[str, int] = {}
    for ev in events:
        if ev.hfo_type == "ripple":
            ripple_counts[ev.channel] = ripple_counts.get(ev.channel, 0) + 1
        else:
            fr_counts[ev.channel] = fr_counts.get(ev.channel, 0) + 1

    rows = []
    for ch in ch_names:
        r_count = ripple_counts.get(ch, 0)
        fr_count = fr_counts.get(ch, 0)
        roi = roi_mapping.get(ch, "unknown") if roi_mapping else "unknown"
        rows.append({
            "channel": ch,
            "roi": roi,
            "ripple_rate": r_count / duration_min,
            "fast_ripple_rate": fr_count / duration_min,
            "total_rate": (r_count + fr_count) / duration_min,
        })

    return pd.DataFrame(rows)


def compute_hfo_cooccurrence(
    events: list[HFOEvent],
    max_delay_ms: float = 50.0,
) -> pd.DataFrame:
    """Find channel pairs with temporally co-occurring HFOs.

    Two events are considered co-occurring when their temporal overlap or
    gap is within *max_delay_ms*.

    Parameters
    ----------
    events : list[HFOEvent]
        All detected HFO events.
    max_delay_ms : float
        Maximum allowable delay (ms) between event midpoints to count as
        co-occurring.

    Returns
    -------
    pd.DataFrame
        Columns: channel_a, channel_b, co_occurrence_count, hfo_type.
        Empty DataFrame if fewer than 2 events.
    """
    if len(events) < 2:
        return pd.DataFrame(columns=["channel_a", "channel_b", "co_occurrence_count", "hfo_type"])

    max_delay_sec = max_delay_ms / 1000.0

    # Group events by hfo_type
    by_type: dict[str, list[HFOEvent]] = {}
    for ev in events:
        by_type.setdefault(ev.hfo_type, []).append(ev)

    rows: list[dict] = []
    for hfo_type, type_events in by_type.items():
        # Sort by midpoint time
        type_events_sorted = sorted(
            type_events, key=lambda e: (e.start_time + e.end_time) / 2.0
        )
        midpoints = np.array([
            (e.start_time + e.end_time) / 2.0 for e in type_events_sorted
        ])
        n = len(type_events_sorted)

        pair_counts: dict[tuple[str, str], int] = {}
        for i in range(n):
            for j in range(i + 1, n):
                if midpoints[j] - midpoints[i] > max_delay_sec:
                    break  # sorted, so all subsequent j will be even farther
                ch_a = type_events_sorted[i].channel
                ch_b = type_events_sorted[j].channel
                if ch_a == ch_b:
                    continue
                pair = (min(ch_a, ch_b), max(ch_a, ch_b))
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        for (ch_a, ch_b), count in pair_counts.items():
            rows.append({
                "channel_a": ch_a,
                "channel_b": ch_b,
                "co_occurrence_count": count,
                "hfo_type": hfo_type,
            })

    if not rows:
        return pd.DataFrame(columns=["channel_a", "channel_b", "co_occurrence_count", "hfo_type"])

    return pd.DataFrame(rows).sort_values("co_occurrence_count", ascending=False).reset_index(drop=True)


def compute_soz_enrichment(
    rates_df: pd.DataFrame,
    soz_channels: list[str],
) -> dict:
    """Test whether HFO rates are enriched in SOZ channels.

    Uses a Mann-Whitney U test comparing per-channel total HFO rates in
    SOZ vs non-SOZ channels.

    Parameters
    ----------
    rates_df : pd.DataFrame
        Output of :func:`compute_hfo_rates`.
    soz_channels : list[str]
        Channel names in the seizure onset zone.

    Returns
    -------
    dict
        Keys: ``soz_mean_rate``, ``non_soz_mean_rate``, ``u_statistic``,
        ``p_value``, ``enriched`` (bool), and per-type breakdowns.
    """
    soz_set = set(soz_channels)
    soz_mask = rates_df["channel"].isin(soz_set)

    soz_rates = rates_df.loc[soz_mask, "total_rate"].values
    non_soz_rates = rates_df.loc[~soz_mask, "total_rate"].values

    result: dict = {
        "soz_mean_rate": float(np.mean(soz_rates)) if len(soz_rates) > 0 else 0.0,
        "non_soz_mean_rate": float(np.mean(non_soz_rates)) if len(non_soz_rates) > 0 else 0.0,
        "n_soz": int(soz_mask.sum()),
        "n_non_soz": int((~soz_mask).sum()),
    }

    # Mann-Whitney requires at least 1 observation in each group
    if len(soz_rates) > 0 and len(non_soz_rates) > 0:
        try:
            u_stat, p_val = mannwhitneyu(
                soz_rates, non_soz_rates, alternative="greater",
            )
            result["u_statistic"] = float(u_stat)
            result["p_value"] = float(p_val)
            result["enriched"] = bool(p_val < 0.05)
        except ValueError:
            # All values identical or other edge case
            result["u_statistic"] = np.nan
            result["p_value"] = 1.0
            result["enriched"] = False
    else:
        result["u_statistic"] = np.nan
        result["p_value"] = np.nan
        result["enriched"] = False

    # Per-type breakdown
    for rate_col, label in [("ripple_rate", "ripple"), ("fast_ripple_rate", "fast_ripple")]:
        soz_vals = rates_df.loc[soz_mask, rate_col].values
        nsoz_vals = rates_df.loc[~soz_mask, rate_col].values
        result[f"{label}_soz_mean"] = float(np.mean(soz_vals)) if len(soz_vals) > 0 else 0.0
        result[f"{label}_non_soz_mean"] = float(np.mean(nsoz_vals)) if len(nsoz_vals) > 0 else 0.0

    return result
