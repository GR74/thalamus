"""Metadata table loaders — drive all analysis from TSV tables, never hardcode."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PipelineConfig


def _meta_path(config: PipelineConfig) -> Path:
    return config.get_path("metadata")


def load_subjects(config: PipelineConfig) -> pd.DataFrame:
    return pd.read_csv(_meta_path(config) / "subjects.tsv", sep="\t")


def load_contacts(
    config: PipelineConfig, patient_id: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(_meta_path(config) / "contacts.tsv", sep="\t")
    if patient_id is not None:
        df = df[df["patient_id"] == patient_id].reset_index(drop=True)
    return df


def load_seizures(
    config: PipelineConfig, patient_id: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(_meta_path(config) / "seizures.tsv", sep="\t")
    if patient_id is not None:
        df = df[df["patient_id"] == patient_id].reset_index(drop=True)
    return df


def load_labels(
    config: PipelineConfig,
    patient_id: str | None = None,
    seizure_id: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(_meta_path(config) / "labels.tsv", sep="\t")
    if patient_id is not None:
        df = df[df["patient_id"] == patient_id]
    if seizure_id is not None:
        df = df[df["seizure_id"] == seizure_id]
    return df.reset_index(drop=True)


def load_outcome(
    config: PipelineConfig, patient_id: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(_meta_path(config) / "outcome.tsv", sep="\t")
    if patient_id is not None:
        df = df[df["patient_id"] == patient_id].reset_index(drop=True)
    return df


def get_soz_channels(
    patient_id: str, seizure_id: str, config: PipelineConfig,
) -> list[str]:
    labels = load_labels(config, patient_id, seizure_id)
    return labels[labels["SOZ_flag"] == True]["contact"].tolist()


def get_thalamic_channels(
    patient_id: str, config: PipelineConfig, nucleus: str | None = None,
) -> list[str]:
    contacts = load_contacts(config, patient_id)
    thal = contacts[contacts["tissue_type"] == "thalamus"]
    if nucleus is not None:
        thal = thal[thal["thalamic_nucleus"] == nucleus]
    return thal["contact"].tolist()


def get_roi_mapping(
    patient_id: str, config: PipelineConfig,
) -> dict[str, list[str]]:
    """Map each channel to its ROI for aggregation.

    Returns dict like: {"SOZ": ["LH1", "LH2", ...], "ANT": ["ANT1", ...], ...}
    """
    contacts = load_contacts(config, patient_id)

    roi_map: dict[str, list[str]] = {}
    for _, row in contacts.iterrows():
        if row["tissue_type"] == "thalamus":
            roi = row["thalamic_nucleus"]
        else:
            roi = row["anatomical_region"]
        roi_map.setdefault(roi, []).append(row["contact"])

    return roi_map


def get_channel_to_roi(
    patient_id: str, config: PipelineConfig,
) -> dict[str, str]:
    """Inverse mapping: channel name -> ROI name."""
    roi_map = get_roi_mapping(patient_id, config)
    ch_to_roi = {}
    for roi, channels in roi_map.items():
        for ch in channels:
            ch_to_roi[ch] = roi
    return ch_to_roi
