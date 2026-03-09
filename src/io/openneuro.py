"""OpenNeuro dataset loader.

Downloads and parses BIDS-format iEEG datasets from OpenNeuro
for integration into the thalamo-cortical pipeline.

Supports ds003029 (ECoG) and ds004100 (SEEG with MNI coordinates).
"""

from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd


def download_dataset(
    output_dir: str | Path,
    dataset_id: str = "ds004100",
    subjects: list[str] | None = None,
) -> Path:
    """Download a dataset from OpenNeuro using openneuro-py.

    Parameters
    ----------
    output_dir : str | Path
        Directory to download into.
    dataset_id : str
        OpenNeuro dataset ID (default: ds004100).
    subjects : list[str], optional
        Specific subjects to download (e.g., ['sub-HUP060']).
        Downloads all if None.

    Returns
    -------
    Path
        Path to the downloaded dataset root.
    """
    output_dir = Path(output_dir)
    dataset_dir = output_dir / dataset_id
    if dataset_dir.exists():
        print(f"  Dataset already exists at {dataset_dir}")
        return dataset_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import openneuro
        include = []
        if subjects:
            for sub in subjects:
                include.append(f"{sub}/")
        openneuro.download(
            dataset=dataset_id,
            target_dir=str(dataset_dir),
            include=include or None,
        )
    except ImportError:
        raise ImportError(
            "openneuro-py is required for dataset download. "
            "Install with: pip install openneuro-py"
        )

    return dataset_dir


def list_subjects(bids_root: str | Path) -> list[str]:
    """List available subject directories in the BIDS dataset."""
    bids_root = Path(bids_root)
    return sorted([
        d.name for d in bids_root.iterdir()
        if d.is_dir() and d.name.startswith("sub-")
    ])


def list_runs(
    bids_root: str | Path,
    subject: str,
    session: str | None = None,
) -> list[Path]:
    """List iEEG run files for a subject."""
    bids_root = Path(bids_root)
    sub_dir = bids_root / subject
    if not sub_dir.exists():
        return []

    runs = []
    # Search for ieeg files across sessions
    for ses_dir in sorted(sub_dir.iterdir()):
        if session and ses_dir.name != session:
            continue
        ieeg_dir = ses_dir / "ieeg" if ses_dir.is_dir() else None
        if ieeg_dir and ieeg_dir.exists():
            for f in sorted(ieeg_dir.iterdir()):
                if f.suffix in (".edf", ".vhdr", ".fif", ".set") and "_ieeg" in f.name:
                    runs.append(f)

    return runs


def load_channels_tsv(
    bids_root: str | Path,
    subject: str,
    session: str | None = None,
    run: str | None = None,
) -> pd.DataFrame:
    """Load BIDS channels.tsv for a subject/session/run.

    Returns DataFrame with columns: name, type, units, status, etc.
    """
    bids_root = Path(bids_root)
    sub_dir = bids_root / subject

    # Search for channels.tsv
    for ses_dir in sorted(sub_dir.iterdir()):
        if session and ses_dir.name != session:
            continue
        ieeg_dir = ses_dir / "ieeg" if ses_dir.is_dir() else None
        if ieeg_dir and ieeg_dir.exists():
            for f in sorted(ieeg_dir.iterdir()):
                if f.name.endswith("_channels.tsv"):
                    if run and run not in f.name:
                        continue
                    return pd.read_csv(f, sep="\t")

    return pd.DataFrame()


def load_electrodes_tsv(
    bids_root: str | Path,
    subject: str,
    session: str | None = None,
) -> pd.DataFrame:
    """Load BIDS electrodes.tsv with coordinates."""
    bids_root = Path(bids_root)
    sub_dir = bids_root / subject

    for ses_dir in sorted(sub_dir.iterdir()):
        if session and ses_dir.name != session:
            continue
        ieeg_dir = ses_dir / "ieeg" if ses_dir.is_dir() else None
        if ieeg_dir and ieeg_dir.exists():
            for f in sorted(ieeg_dir.iterdir()):
                if f.name.endswith("_electrodes.tsv"):
                    return pd.read_csv(f, sep="\t")

    return pd.DataFrame()


def load_raw(
    ieeg_path: str | Path,
    channels_tsv: pd.DataFrame | None = None,
    preload: bool = True,
) -> mne.io.Raw:
    """Load a raw iEEG file.

    Supports .edf, .vhdr, .fif, .set formats.
    Marks bad channels from channels.tsv if provided.
    """
    ieeg_path = Path(ieeg_path)
    suffix = ieeg_path.suffix.lower()

    if suffix == ".edf":
        raw = mne.io.read_raw_edf(str(ieeg_path), preload=preload, verbose=False)
    elif suffix == ".vhdr":
        raw = mne.io.read_raw_brainvision(str(ieeg_path), preload=preload, verbose=False)
    elif suffix == ".fif":
        raw = mne.io.read_raw_fif(str(ieeg_path), preload=preload, verbose=False)
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(str(ieeg_path), preload=preload, verbose=False)
    else:
        raise ValueError(f"Unsupported format: {suffix}")

    # Mark bad channels from channels.tsv
    if channels_tsv is not None and "status" in channels_tsv.columns:
        bad_chs = channels_tsv[
            channels_tsv["status"].str.lower() == "bad"
        ]["name"].tolist()
        raw.info["bads"] = [ch for ch in bad_chs if ch in raw.ch_names]

    return raw


def build_contacts_from_bids(
    electrodes_tsv: pd.DataFrame,
    channels_tsv: pd.DataFrame,
    patient_id: str,
    roi_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build a contacts DataFrame compatible with the pipeline from BIDS metadata.

    Parameters
    ----------
    electrodes_tsv : pd.DataFrame
        BIDS electrodes.tsv with name, x, y, z columns.
    channels_tsv : pd.DataFrame
        BIDS channels.tsv with name, type, status columns.
    patient_id : str
        Patient identifier.
    roi_map : dict, optional
        Channel name -> ROI label mapping (from electrode layout or atlas).

    Returns
    -------
    pd.DataFrame
        Pipeline-compatible contacts table.
    """
    # Use electrodes_tsv if available, otherwise fall back to channels_tsv
    if electrodes_tsv.empty or "name" not in electrodes_tsv.columns:
        source = channels_tsv
        has_coords = False
    else:
        source = electrodes_tsv
        has_coords = True

    rows = []
    for _, row_data in source.iterrows():
        name = row_data["name"]

        # Get bad-channel status from channels_tsv
        is_bad = False
        ch_info = channels_tsv[channels_tsv["name"] == name]
        if not ch_info.empty and "status" in ch_info.columns:
            is_bad = str(ch_info.iloc[0]["status"]).lower() == "bad"

        # Skip non-ECoG/SEEG channels (MISC, etc.)
        if not ch_info.empty and "type" in ch_info.columns:
            ch_type = str(ch_info.iloc[0]["type"]).upper()
            if ch_type not in ("ECOG", "SEEG", "EEG"):
                continue

        # Infer shaft from channel name (letters prefix)
        shaft_id = "".join(filter(str.isalpha, name))

        # Determine tissue type and region from roi_map or name heuristics
        roi = roi_map.get(name, "unknown") if roi_map else "unknown"
        thalamic_nuclei = {"ANT", "PuM", "CM", "MD", "VPL", "VPM", "VA", "VL"}
        if roi.upper() in thalamic_nuclei or "thalamus" in roi.lower():
            tissue_type = "thalamus"
            thal_nucleus = roi.upper() if roi.upper() in thalamic_nuclei else "n/a"
        elif "hippocampus" in roi.lower():
            tissue_type = "hippocampus"
            thal_nucleus = "n/a"
        else:
            tissue_type = "cortex"
            thal_nucleus = "n/a"

        # Parse coordinates (may be 'n/a')
        x = y = z = 0.0
        if has_coords:
            try:
                x = float(row_data.get("x", 0))
                y = float(row_data.get("y", 0))
                z = float(row_data.get("z", 0))
            except (ValueError, TypeError):
                pass

        # Infer hemisphere from name prefix or coordinates
        hem = "L"
        if name and name[0] == "R":
            hem = "R"
        elif x > 0:
            hem = "R"

        rows.append({
            "patient_id": patient_id,
            "contact": name,
            "shaft_id": shaft_id,
            "hemisphere": hem,
            "x": x,
            "y": y,
            "z": z,
            "anatomical_region": roi,
            "thalamic_nucleus": thal_nucleus,
            "tissue_type": tissue_type,
            "is_bad": is_bad,
        })

    return pd.DataFrame(rows)
