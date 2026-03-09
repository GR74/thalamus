"""Main SEEG preprocessing pipeline.

Steps: bad channel detection → notch filter → bandpass → bipolar re-reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.preprocessing.bad_channels import BadChannelReport, detect_bad_channels


@dataclass
class PreprocResult:
    raw: mne.io.Raw
    bad_channel_report: BadChannelReport
    reference_type: str
    filters_applied: dict
    channels_dropped: list[str]


def _get_bipolar_pairs(
    contacts: pd.DataFrame, ch_names: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Build bipolar montage from adjacent contacts on each shaft.

    Returns (anodes, cathodes, new_names).
    """
    anodes = []
    cathodes = []
    new_names = []

    for shaft_id in contacts["shaft_id"].unique():
        shaft_contacts = contacts[contacts["shaft_id"] == shaft_id]["contact"].tolist()
        # Keep only channels present in the raw data
        shaft_contacts = [c for c in shaft_contacts if c in ch_names]
        # Sort by contact number
        shaft_contacts.sort(key=lambda x: int("".join(filter(str.isdigit, x)) or "0"))

        for i in range(len(shaft_contacts) - 1):
            anodes.append(shaft_contacts[i])
            cathodes.append(shaft_contacts[i + 1])
            new_names.append(f"{shaft_contacts[i]}-{shaft_contacts[i + 1]}")

    return anodes, cathodes, new_names


def preprocess(
    raw: mne.io.Raw,
    contacts: pd.DataFrame,
    config: PipelineConfig,
) -> PreprocResult:
    """Run the full preprocessing pipeline.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw SEEG data (will be copied, not modified in place).
    contacts : pd.DataFrame
        Contact metadata table for this patient.
    config : PipelineConfig
        Pipeline configuration.

    Returns
    -------
    PreprocResult
        Preprocessed raw + report.
    """
    raw = raw.copy().load_data()
    filters = config.filters

    # 1. Mark bad channels from contacts.tsv
    metadata_bads = contacts[contacts["is_bad"] == True]["contact"].tolist()
    existing_bads = [ch for ch in metadata_bads if ch in raw.ch_names]
    raw.info["bads"].extend(existing_bads)

    # 2. Automated bad channel detection
    # Skip auto-detection if BIDS already provides bad channel labels
    # (clinical curation is more reliable for real data)
    if raw.info["bads"]:
        bad_report = BadChannelReport()
    else:
        bad_report = detect_bad_channels(raw, config)
        raw.info["bads"] = list(set(raw.info["bads"] + bad_report.all_bad))

    # 3. Notch filter at line frequency harmonics
    nyquist = raw.info["sfreq"] / 2.0
    valid_notch = [f for f in filters.notch_harmonics if f < nyquist]
    if valid_notch:
        raw.notch_filter(
            freqs=valid_notch,
            verbose=False,
        )

    # 4. Band-pass filter (respect Nyquist)
    h_freq = min(filters.h_freq, nyquist - 1)
    raw.filter(
        l_freq=filters.l_freq,
        h_freq=h_freq,
        verbose=False,
    )

    filters_applied = {
        "l_freq": filters.l_freq,
        "h_freq": filters.h_freq,
        "notch": filters.notch_harmonics,
    }

    # 5. Re-reference
    channels_dropped = list(raw.info["bads"])
    if config.reference == "bipolar":
        # Drop bad channels before bipolar re-referencing
        if raw.info["bads"]:
            raw.drop_channels(raw.info["bads"])
        good_contacts = contacts[~contacts["contact"].isin(channels_dropped)]
        anodes, cathodes, bp_names = _get_bipolar_pairs(good_contacts, raw.ch_names)

        if anodes:
            raw = mne.set_bipolar_reference(
                raw,
                anode=anodes,
                cathode=cathodes,
                ch_name=bp_names,
                drop_refs=True,
                copy=False,
                verbose=False,
            )
    elif config.reference == "car":
        raw.set_eeg_reference("average", verbose=False)

    return PreprocResult(
        raw=raw,
        bad_channel_report=bad_report,
        reference_type=config.reference,
        filters_applied=filters_applied,
        channels_dropped=channels_dropped,
    )
