"""BIDS-iEEG read/write helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mne

from src.config import PipelineConfig
from src.io.metadata import load_seizures


@dataclass
class RecordingSpec:
    raw_path: Path
    onset_time: float
    end_time: float
    sfreq: float
    patient_id: str
    seizure_id: str


def get_recording_spec(
    patient_id: str, seizure_id: str, config: PipelineConfig,
) -> RecordingSpec:
    seizures = load_seizures(config, patient_id)
    row = seizures[seizures["seizure_id"] == seizure_id].iloc[0]

    raw_path = config.get_path("bids_root") / row["bids_path"]

    return RecordingSpec(
        raw_path=raw_path,
        onset_time=float(row["onset_time"]),
        end_time=float(row["end_time"]),
        sfreq=config.sampling_rate,
        patient_id=patient_id,
        seizure_id=seizure_id,
    )


def load_raw(spec: RecordingSpec) -> mne.io.Raw:
    raw = mne.io.read_raw_fif(str(spec.raw_path), preload=True, verbose=False)
    return raw


def save_raw(raw: mne.io.Raw, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(str(output_path), overwrite=True, verbose=False)
