"""Synthetic SEEG data generator for pipeline development.

Generates realistic multi-channel SEEG with cortical and thalamic contacts,
including seizure patterns, interictal spikes, and background oscillations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert


# ---------------------------------------------------------------------------
# Channel layout
# ---------------------------------------------------------------------------

CORTICAL_SHAFTS = {
    "LA": {"hemisphere": "L", "region": "left_amygdala", "tissue": "cortex", "n": 5},
    "LH": {"hemisphere": "L", "region": "left_hippocampus", "tissue": "hippocampus", "n": 5},
    "LT": {"hemisphere": "L", "region": "left_temporal", "tissue": "cortex", "n": 5},
    "LF": {"hemisphere": "L", "region": "left_frontal", "tissue": "cortex", "n": 5},
    "LI": {"hemisphere": "L", "region": "left_insula", "tissue": "cortex", "n": 5},
    "LP": {"hemisphere": "L", "region": "left_parietal", "tissue": "cortex", "n": 5},
}

THALAMIC_SHAFTS = {
    "ANT": {"hemisphere": "L", "nucleus": "ANT", "tissue": "thalamus", "n": 3},
    "PuM": {"hemisphere": "L", "nucleus": "PuM", "tissue": "thalamus", "n": 3},
    "CM":  {"hemisphere": "L", "nucleus": "CM",  "tissue": "thalamus", "n": 3},
    "MD":  {"hemisphere": "L", "nucleus": "MD",  "tissue": "thalamus", "n": 3},
}


@dataclass
class SyntheticPatientSpec:
    patient_id: str
    age: int = 32
    sex: str = "F"
    epilepsy_type: str = "left_mesial_temporal"
    lesion_type: str = "MTS"
    epilepsy_duration: int = 15
    implant_side: str = "L"
    sfreq: float = 1000.0
    n_seizures: int = 3
    recording_duration: float = 300.0  # seconds total
    soz_region: str = "left_hippocampus"
    engel_class: str = "II"
    dbs_target: str = "ANT"


@dataclass
class GroundTruth:
    """Known true values for validating pipeline accuracy."""
    seizure_onsets: dict[str, float]       # seizure_id -> onset time (s)
    seizure_durations: dict[str, float]    # seizure_id -> duration (s)
    channel_onset_times: dict[str, dict[str, float]]  # seizure_id -> {channel: onset_time}
    soz_channels: list[str]
    thalamic_delays: dict[str, float]      # nucleus -> delay_ms used in generation
    interictal_spike_times: list[float]


@dataclass
class SyntheticResult:
    raw: mne.io.RawArray
    contacts: pd.DataFrame
    seizures: pd.DataFrame
    labels: pd.DataFrame
    subjects: pd.DataFrame
    outcome: pd.DataFrame
    ground_truth: GroundTruth
    spec: SyntheticPatientSpec


# ---------------------------------------------------------------------------
# Signal generation primitives
# ---------------------------------------------------------------------------

def _generate_pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n_samples)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1.0
    fft *= 1.0 / np.sqrt(freqs)
    return np.fft.irfft(fft, n=n_samples)


def _generate_oscillatory_burst(
    t: np.ndarray, freq: float, onset: float, duration: float, amplitude: float,
) -> np.ndarray:
    center = onset + duration / 2
    sigma = duration / 6
    envelope = np.exp(-0.5 * ((t - center) / sigma) ** 2)
    return amplitude * np.sin(2 * np.pi * freq * t) * envelope


def _generate_interictal_spike(
    t: np.ndarray, onset: float, amplitude: float = 300e-6, width: float = 0.02,
) -> np.ndarray:
    sigma = width / 4
    spike = amplitude * np.exp(-0.5 * ((t - onset) / sigma) ** 2)
    slow_onset = onset + width
    slow_sigma = width * 3
    spike -= (amplitude * 0.4) * np.exp(-0.5 * ((t - slow_onset) / slow_sigma) ** 2)
    return spike


def _bandpass(signal: np.ndarray, lo: float, hi: float, sfreq: float) -> np.ndarray:
    nyq = sfreq / 2
    lo_n = max(lo / nyq, 0.001)
    hi_n = min(hi / nyq, 0.999)
    b, a = butter(4, [lo_n, hi_n], btype="band")
    return filtfilt(b, a, signal)


def _generate_seizure_pattern(
    t: np.ndarray,
    onset: float,
    duration: float,
    sfreq: float,
    rng: np.random.Generator,
    pattern: str = "lvfa",
) -> np.ndarray:
    """Generate a seizure-like pattern.

    Patterns:
      lvfa: Low-voltage fast activity → evolving rhythmic discharge → termination burst
    """
    signal = np.zeros_like(t)
    mask = (t >= onset) & (t < onset + duration)
    seg_t = t[mask] - onset

    # Phase 1: LVFA onset (0-20% of duration) — gamma/beta burst
    p1_end = duration * 0.2
    p1_mask = seg_t < p1_end
    if np.any(p1_mask):
        lvfa = 200e-6 * np.sin(2 * np.pi * 40 * seg_t[p1_mask])
        lvfa += 150e-6 * np.sin(2 * np.pi * 70 * seg_t[p1_mask])
        lvfa += 100e-6 * np.sin(2 * np.pi * 90 * seg_t[p1_mask])
        lvfa *= np.linspace(0.3, 1.0, p1_mask.sum())
        idx = np.where(mask)[0][p1_mask]
        signal[idx] = lvfa

    # Phase 2: Evolving rhythmic discharge (20-80%)
    p2_mask = (seg_t >= p1_end) & (seg_t < duration * 0.8)
    if np.any(p2_mask):
        p2_t = seg_t[p2_mask] - p1_end
        p2_dur = duration * 0.6
        freq_evolve = 8 + 20 * (p2_t / p2_dur)  # 8→28 Hz chirp
        phase = 2 * np.pi * np.cumsum(freq_evolve) / sfreq
        rhythmic = 400e-6 * np.sin(phase)
        # Strong gamma riding on rhythmic discharge
        gamma_riding = 200e-6 * np.sin(2 * np.pi * 50 * p2_t)
        gamma_riding += 150e-6 * np.sin(2 * np.pi * 80 * p2_t)
        env = np.sin(np.pi * p2_t / p2_dur) ** 0.5
        idx = np.where(mask)[0][p2_mask]
        signal[idx] = (rhythmic + gamma_riding) * env

    # Phase 3: Termination (80-100%) — high-amplitude slow + burst suppression
    p3_mask = seg_t >= duration * 0.8
    if np.any(p3_mask):
        p3_t = seg_t[p3_mask] - duration * 0.8
        p3_dur = duration * 0.2
        slow = 500e-6 * np.sin(2 * np.pi * 2 * p3_t)
        decay = np.exp(-3 * p3_t / p3_dur)
        idx = np.where(mask)[0][p3_mask]
        signal[idx] = slow * decay

    return signal


def _generate_theta_gamma_coupling(
    t: np.ndarray, onset: float, duration: float,
    theta_freq: float = 6.0, gamma_freq: float = 50.0,
    theta_amp: float = 200e-6, gamma_amp: float = 150e-6,
) -> np.ndarray:
    """Generate theta-gamma cross-frequency coupling (phase-amplitude).

    Gamma amplitude is modulated by theta phase, creating nested oscillations
    characteristic of thalamo-cortical seizure dynamics.
    """
    signal = np.zeros_like(t)
    mask = (t >= onset) & (t < onset + duration)
    if not np.any(mask):
        return signal
    seg_t = t[mask]
    # Theta carrier
    theta = np.sin(2 * np.pi * theta_freq * seg_t)
    # Gamma envelope modulated by theta phase (peaks at theta trough)
    gamma_env = 0.5 * (1 + theta)  # 0 to 1 modulation
    gamma = gamma_amp * gamma_env * np.sin(2 * np.pi * gamma_freq * seg_t)
    # Add theta component
    signal[mask] = theta_amp * theta + gamma
    return signal


def _generate_thalamic_seizure(
    cortical_seizure: np.ndarray,
    t: np.ndarray,
    onset: float,
    duration: float,
    sfreq: float,
    rng: np.random.Generator,
    nucleus: str,
    delay_ms: float = 50.0,
) -> np.ndarray:
    """Generate thalamic seizure response with stage-dependent coupling.

    Coupling varies by seizure phase:
      - Onset (0-20%): coupling = 0.9 (thalamus follows cortex)
      - Propagation (20-80%): coupling = 1.2 (bidirectional amplification)
      - Termination (80-100%): coupling = 0.3 (thalamus decouples)

    Each nucleus has distinct spectral profiles per stage.
    Cross-frequency coupling (theta-gamma nesting) is added.
    """
    signal = np.zeros_like(t)
    delay_samples = int(delay_ms * sfreq / 1000)

    # Stage-dependent coupling coefficients — moderate contrast
    STAGE_COUPLING = {"onset": 0.9, "propagation": 1.4, "termination": 0.2}

    mask = (t >= onset) & (t < onset + duration)
    if not np.any(mask):
        return signal

    idx = np.where(mask)[0]
    seg_t = t[mask] - onset

    # Phase boundaries
    p1_end = duration * 0.2   # onset
    p2_end = duration * 0.8   # propagation
    p1_mask = seg_t < p1_end
    p2_mask = (seg_t >= p1_end) & (seg_t < p2_end)
    p3_mask = seg_t >= p2_end

    # Build stage-varying coupling envelope
    coupling_env = np.zeros(len(seg_t))
    coupling_env[p1_mask] = STAGE_COUPLING["onset"]
    coupling_env[p2_mask] = STAGE_COUPLING["propagation"]
    coupling_env[p3_mask] = STAGE_COUPLING["termination"]

    # Delayed copy of cortical signal with stage-dependent coupling
    if delay_samples > 0:
        src_start = max(0, idx[0] - delay_samples)
        src_end = min(len(t), idx[-1] + 1 - delay_samples)
        if src_end > src_start:
            n_copy = min(src_end - src_start, len(idx))
            signal[idx[:n_copy]] = (
                coupling_env[:n_copy]
                * cortical_seizure[src_start:src_start + n_copy]
            )

    # Reciprocal thalamic feedback during propagation
    prop_start = onset + p1_end
    prop_dur = p2_end - p1_end
    feedback = _generate_oscillatory_burst(
        t, 12.0, prop_start, prop_dur, 200e-6,
    )
    signal += feedback * 0.8

    # Nucleus-specific stage profiles
    if nucleus == "ANT":
        # ANT: strong theta at onset, theta-gamma coupling during propagation
        signal += _generate_oscillatory_burst(
            t, 6.0, onset, duration * 0.25, 300e-6,
        )
        # Propagation: theta-gamma nesting (creates distinct connectivity)
        signal += _generate_theta_gamma_coupling(
            t, prop_start, prop_dur,
            theta_freq=6.0, gamma_freq=45.0,
            theta_amp=300e-6, gamma_amp=250e-6,
        )
        # Sustained gamma during onset+propagation
        signal += _generate_oscillatory_burst(
            t, 45.0, onset, duration * 0.7, 200e-6,
        )
    elif nucleus == "PuM":
        # PuM: gamma at onset, heavily involved in termination
        signal += _generate_oscillatory_burst(
            t, 55.0, onset, duration * 0.3, 150e-6,
        )
        # Strong termination burst
        term_start = onset + duration * 0.7
        signal += _generate_oscillatory_burst(
            t, 3.0, term_start, duration * 0.35, 400e-6,
        )
        signal += _generate_oscillatory_burst(
            t, 6.0, term_start, duration * 0.3, 200e-6,
        )
        # Theta-gamma during propagation
        signal += _generate_theta_gamma_coupling(
            t, prop_start, prop_dur * 0.5,
            theta_freq=7.0, gamma_freq=55.0,
            theta_amp=200e-6, gamma_amp=180e-6,
        )
    elif nucleus == "CM":
        # CM: early gamma burst, strong delta at termination
        signal += _generate_oscillatory_burst(
            t, 40.0, onset + 0.05, duration * 0.3, 150e-6,
        )
        # Prominent delta at termination
        term_start = onset + duration * 0.75
        signal += _generate_oscillatory_burst(
            t, 2.0, term_start, duration * 0.3, 450e-6,
        )
        # Gamma during propagation
        signal += _generate_oscillatory_burst(
            t, 40.0, prop_start, prop_dur * 0.6, 180e-6,
        )
    elif nucleus == "MD":
        # MD: moderate coupling, gamma + theta
        signal += _generate_oscillatory_burst(
            t, 50.0, onset + 0.1, duration * 0.5, 180e-6,
        )
        signal += _generate_oscillatory_burst(
            t, 7.0, onset, duration * 0.6, 150e-6,
        )
        # Theta-gamma coupling during propagation
        signal += _generate_theta_gamma_coupling(
            t, prop_start, prop_dur * 0.7,
            theta_freq=7.0, gamma_freq=50.0,
            theta_amp=200e-6, gamma_amp=180e-6,
        )

    return signal


# ---------------------------------------------------------------------------
# Full patient generator
# ---------------------------------------------------------------------------

def _build_channel_layout(spec: SyntheticPatientSpec) -> tuple[list[str], list[dict]]:
    """Build channel names and metadata for all contacts."""
    ch_names = []
    ch_meta = []

    for shaft_id, info in CORTICAL_SHAFTS.items():
        for i in range(1, info["n"] + 1):
            name = f"{shaft_id}{i}"
            ch_names.append(name)
            ch_meta.append({
                "contact": name,
                "shaft_id": shaft_id,
                "hemisphere": info["hemisphere"],
                "anatomical_region": info["region"],
                "thalamic_nucleus": "n/a",
                "tissue_type": info["tissue"],
            })

    for shaft_id, info in THALAMIC_SHAFTS.items():
        for i in range(1, info["n"] + 1):
            name = f"{shaft_id}{i}"
            ch_names.append(name)
            ch_meta.append({
                "contact": name,
                "shaft_id": shaft_id,
                "hemisphere": info["hemisphere"],
                "anatomical_region": f"thalamus_{info['nucleus']}",
                "thalamic_nucleus": info["nucleus"],
                "tissue_type": info["tissue"],
            })

    return ch_names, ch_meta


def _generate_electrode_coords(
    ch_meta: list[dict], rng: np.random.Generator,
) -> list[dict]:
    """Generate plausible MNI-like coordinates for each contact."""
    region_centers = {
        "left_amygdala": (-24, -4, -18),
        "left_hippocampus": (-28, -20, -12),
        "left_temporal": (-52, -30, -4),
        "left_frontal": (-30, 30, 20),
        "left_insula": (-36, 6, 4),
        "left_parietal": (-40, -50, 40),
        "thalamus_ANT": (-8, -4, 10),
        "thalamus_PuM": (-14, -28, 6),
        "thalamus_CM": (-6, -16, 4),
        "thalamus_MD": (-6, -16, 10),
    }
    for meta in ch_meta:
        region = meta["anatomical_region"]
        cx, cy, cz = region_centers.get(region, (0, 0, 0))
        contact_num = int(meta["contact"][-1])
        meta["x"] = cx + contact_num * 2.0 + rng.normal(0, 0.5)
        meta["y"] = cy + rng.normal(0, 0.5)
        meta["z"] = cz + rng.normal(0, 0.5)
    return ch_meta


def generate_synthetic_patient(
    spec: SyntheticPatientSpec | None = None,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Generate a complete synthetic patient with seizures and interictal activity.

    Parameters
    ----------
    spec : SyntheticPatientSpec, optional
        Patient specification. Uses defaults if None.
    rng_seed : int
        Random seed for reproducibility.

    Returns
    -------
    SyntheticResult
        Contains MNE Raw, metadata DataFrames, and spec.
    """
    if spec is None:
        spec = SyntheticPatientSpec(patient_id="P01")

    rng = np.random.default_rng(rng_seed)
    sfreq = spec.sfreq
    n_samples = int(spec.recording_duration * sfreq)
    t = np.arange(n_samples) / sfreq

    ch_names, ch_meta = _build_channel_layout(spec)
    ch_meta = _generate_electrode_coords(ch_meta, rng)
    n_channels = len(ch_names)

    # Determine SOZ channels
    soz_channels = [
        m["contact"] for m in ch_meta
        if m["anatomical_region"] == spec.soz_region
    ]

    # ---- Generate seizure times ----
    usable_dur = spec.recording_duration - 40  # leave margin at end
    spacing = usable_dur / (spec.n_seizures + 1)
    seizure_onsets = [spacing * (i + 1) for i in range(spec.n_seizures)]
    seizure_durations = [
        rng.uniform(15, 40) for _ in range(spec.n_seizures)
    ]
    seizure_types = ["FIAS", "FBTCS", "focal_aware"][: spec.n_seizures]
    while len(seizure_types) < spec.n_seizures:
        seizure_types.append("FIAS")

    # ---- Build signals ----
    data = np.zeros((n_channels, n_samples))

    for ch_idx, meta in enumerate(ch_meta):
        # Background: pink noise
        bg = _generate_pink_noise(n_samples, rng) * 50e-6

        # Add resting oscillations
        bg += 30e-6 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))  # alpha
        bg += 20e-6 * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 2 * np.pi))   # theta

        # Line noise artifact
        bg += 5e-6 * np.sin(2 * np.pi * 60 * t + rng.uniform(0, 2 * np.pi))

        data[ch_idx] = bg

    # ---- Add seizures (with ground truth tracking) ----
    gt_seizure_onsets = {}
    gt_seizure_durations = {}
    gt_channel_onsets: dict[str, dict[str, float]] = {}
    gt_thalamic_delays = {"ANT": 30, "PuM": 80, "CM": 150, "MD": 60}

    cortical_seizures = {}
    for sz_idx, (onset, dur) in enumerate(zip(seizure_onsets, seizure_durations)):
        sz_id = f"SZ{sz_idx + 1:02d}"
        gt_seizure_onsets[sz_id] = onset
        gt_seizure_durations[sz_id] = dur
        gt_channel_onsets[sz_id] = {}

        soz_pattern = _generate_seizure_pattern(t, onset, dur, sfreq, rng)
        cortical_seizures[sz_idx] = soz_pattern

        for ch_idx, meta in enumerate(ch_meta):
            if meta["contact"] in soz_channels:
                # Add contact-specific variation (amplitude + slight phase shift)
                # so bipolar re-referencing doesn't cancel the signal
                contact_num = int("".join(filter(str.isdigit, meta["contact"])) or "1")
                amp_scale = 1.0 + 0.3 * (contact_num - 3) / 2  # varies 0.7-1.3
                phase_shift = contact_num * 0.005  # slight temporal shift per contact
                shifted_pattern = np.roll(soz_pattern, int(phase_shift * sfreq)) * amp_scale
                data[ch_idx] += shifted_pattern
                gt_channel_onsets[sz_id][meta["contact"]] = onset
            elif meta["tissue_type"] == "thalamus":
                nucleus = meta["thalamic_nucleus"]
                delay = gt_thalamic_delays.get(nucleus, 50)
                if seizure_types[sz_idx] == "FBTCS":
                    delay *= 0.5
                thal_sig = _generate_thalamic_seizure(
                    soz_pattern, t, onset, dur, sfreq, rng, nucleus, delay,
                )
                # Add contact-specific variation to survive bipolar re-ref
                contact_num = int("".join(filter(str.isdigit, meta["contact"])) or "1")
                amp_scale = 1.0 + 0.25 * (contact_num - 2)  # varies 0.75-1.25
                phase_shift = contact_num * 0.003
                thal_sig = np.roll(thal_sig, int(phase_shift * sfreq)) * amp_scale
                data[ch_idx] += thal_sig
                gt_channel_onsets[sz_id][meta["contact"]] = onset + delay / 1000.0
            elif meta["tissue_type"] in ("cortex", "hippocampus"):
                prop_delay = rng.uniform(1.0, 5.0)
                prop_onset = onset + prop_delay
                if prop_onset < onset + dur:
                    prop_dur = dur - prop_delay
                    prop_pattern = _generate_seizure_pattern(
                        t, prop_onset, prop_dur, sfreq, rng,
                    )
                    data[ch_idx] += 0.3 * prop_pattern
                    gt_channel_onsets[sz_id][meta["contact"]] = prop_onset

        # ---- Shared thalamo-cortical coupling noise ----
        # Creates broadband gamma coherence between thalamic and cortical
        # channels with constant phase offset (via Hilbert), so imcoh is
        # non-zero and consistent across the low_gamma band.
        # ALL channels receive the same coupling amplitude (different phases
        # for thalamic vs cortical) to avoid variance-based bad channel flagging.
        coupling_seed = rng.standard_normal(n_samples)
        coupling_base = _bandpass(coupling_seed, 28, 62, sfreq)
        coupling_base /= (np.std(coupling_base) + 1e-20)
        coupling_quad = np.imag(hilbert(coupling_base))
        coupling_quad /= (np.std(coupling_quad) + 1e-20)

        # Stage-dependent amplitude envelope
        nuc_phase = {
            "ANT": np.pi / 4, "PuM": np.pi / 3,
            "CM": np.pi / 5, "MD": 2 * np.pi / 7,
        }
        tc_env = np.zeros(n_samples)
        sz_mask = (t >= onset) & (t < onset + dur)
        if np.any(sz_mask):
            s_t = t[sz_mask] - onset
            s_idx = np.where(sz_mask)[0]
            tc_env[s_idx[s_t < dur * 0.2]] = 200e-6
            tc_env[s_idx[(s_t >= dur * 0.2) & (s_t < dur * 0.8)]] = 350e-6
            tc_env[s_idx[s_t >= dur * 0.8]] = 50e-6
            sw = max(1, int(0.3 * sfreq))
            tc_env = np.convolve(tc_env, np.ones(sw) / sw, mode="same")

        for ch_idx, meta in enumerate(ch_meta):
            cn = int("".join(filter(str.isdigit, meta["contact"])) or "1")
            if meta["tissue_type"] == "thalamus":
                nuc = meta["thalamic_nucleus"]
                alpha = nuc_phase.get(nuc, np.pi / 4)
                shifted = (
                    coupling_base * np.cos(alpha)
                    + coupling_quad * np.sin(alpha)
                )
                av = 0.5 + 0.2 * cn
                data[ch_idx] += shifted * tc_env * av
            else:
                # All cortical channels get the reference coupling signal
                av = 0.6 + 0.15 * cn
                data[ch_idx] += coupling_base * tc_env * av

    # ---- Add interictal spikes (between seizures) ----
    interictal_windows = []
    prev_end = 0
    for onset, dur in zip(seizure_onsets, seizure_durations):
        if onset - prev_end > 20:
            interictal_windows.append((prev_end + 5, onset - 5))
        prev_end = onset + dur
    if spec.recording_duration - prev_end > 20:
        interictal_windows.append((prev_end + 5, spec.recording_duration - 5))

    all_spike_times = []
    for win_start, win_end in interictal_windows:
        n_spikes = rng.integers(3, 10)
        spike_times = rng.uniform(win_start, win_end, n_spikes)
        all_spike_times.extend(spike_times.tolist())
        for spike_t in spike_times:
            for ch_idx, meta in enumerate(ch_meta):
                if meta["contact"] in soz_channels:
                    data[ch_idx] += _generate_interictal_spike(t, spike_t, 250e-6)
                elif meta["tissue_type"] == "thalamus":
                    # Thalamic spike echo with delay
                    delay = rng.uniform(0.02, 0.08)
                    data[ch_idx] += _generate_interictal_spike(
                        t, spike_t + delay, 100e-6, width=0.025,
                    )

    # ---- Create MNE Raw ----
    info = mne.create_info(
        ch_names=ch_names,
        sfreq=sfreq,
        ch_types=["seeg"] * n_channels,
    )
    info["line_freq"] = spec.sfreq  # required for BIDS
    info["line_freq"] = 60.0
    raw = mne.io.RawArray(data, info, verbose=False)

    # ---- Build metadata DataFrames ----
    contacts_df = pd.DataFrame([
        {
            "patient_id": spec.patient_id,
            "contact": m["contact"],
            "shaft_id": m["shaft_id"],
            "hemisphere": m["hemisphere"],
            "x": round(m["x"], 2),
            "y": round(m["y"], 2),
            "z": round(m["z"], 2),
            "anatomical_region": m["anatomical_region"],
            "thalamic_nucleus": m["thalamic_nucleus"],
            "tissue_type": m["tissue_type"],
            "is_bad": False,
        }
        for m in ch_meta
    ])

    seizures_df = pd.DataFrame([
        {
            "patient_id": spec.patient_id,
            "seizure_id": f"SZ{i + 1:02d}",
            "bids_path": f"sub-{spec.patient_id}/ses-presurgery/ieeg/"
                         f"sub-{spec.patient_id}_ses-presurgery_task-seizure_run-01_ieeg.fif",
            "onset_time": round(onset, 2),
            "end_time": round(onset + dur, 2),
            "clinical_type": sz_type,
            "SOZ_region": spec.soz_region,
            "sleep_state": "wake",
        }
        for i, (onset, dur, sz_type) in enumerate(
            zip(seizure_onsets, seizure_durations, seizure_types)
        )
    ])

    labels_rows = []
    for sz_row in seizures_df.itertuples():
        for m in ch_meta:
            if m["contact"] in soz_channels:
                role = "SOZ_onset"
                soz_flag = True
            elif m["tissue_type"] == "thalamus":
                role = "thalamus"
                soz_flag = False
            else:
                role = "late_propagation"
                soz_flag = False
            labels_rows.append({
                "patient_id": spec.patient_id,
                "seizure_id": sz_row.seizure_id,
                "contact": m["contact"],
                "role": role,
                "SOZ_flag": soz_flag,
                "include_in_analysis": True,
            })
    labels_df = pd.DataFrame(labels_rows)

    subjects_df = pd.DataFrame([{
        "patient_id": spec.patient_id,
        "age": spec.age,
        "sex": spec.sex,
        "epilepsy_type": spec.epilepsy_type,
        "lesion_type": spec.lesion_type,
        "epilepsy_duration": spec.epilepsy_duration,
        "implant_side": spec.implant_side,
        "sampling_rate": spec.sfreq,
    }])

    outcome_df = pd.DataFrame([{
        "patient_id": spec.patient_id,
        "surgery_type": "resection",
        "Engel_class": spec.engel_class,
        "ILAE_class": "3",
        "DBS_target": spec.dbs_target,
        "DBS_response": "responder",
    }])

    ground_truth = GroundTruth(
        seizure_onsets=gt_seizure_onsets,
        seizure_durations=gt_seizure_durations,
        channel_onset_times=gt_channel_onsets,
        soz_channels=soz_channels,
        thalamic_delays=gt_thalamic_delays,
        interictal_spike_times=sorted(all_spike_times),
    )

    return SyntheticResult(
        raw=raw,
        contacts=contacts_df,
        seizures=seizures_df,
        labels=labels_df,
        subjects=subjects_df,
        outcome=outcome_df,
        ground_truth=ground_truth,
        spec=spec,
    )


def write_metadata(result: SyntheticResult, metadata_dir: str | Path) -> None:
    """Write all metadata TSV files."""
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    result.subjects.to_csv(metadata_dir / "subjects.tsv", sep="\t", index=False)
    result.contacts.to_csv(metadata_dir / "contacts.tsv", sep="\t", index=False)
    result.seizures.to_csv(metadata_dir / "seizures.tsv", sep="\t", index=False)
    result.labels.to_csv(metadata_dir / "labels.tsv", sep="\t", index=False)
    result.outcome.to_csv(metadata_dir / "outcome.tsv", sep="\t", index=False)
