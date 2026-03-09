"""Ground truth validation for synthetic SEEG data.

Compares detected onsets against known true onsets to evaluate
pipeline accuracy with MAE, precision, and recall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.simulation.synthetic import GroundTruth


@dataclass
class ValidationResult:
    mae: float                  # Mean absolute error of onset detection (seconds)
    median_ae: float            # Median absolute error
    precision: float            # Fraction of detections that are correct (within tolerance)
    recall: float               # Fraction of true onsets that were detected
    n_detected: int
    n_true: int
    per_channel_errors: dict[str, float]  # channel -> error (detected - true)


def validate_onsets(
    detected_df: pd.DataFrame,
    ground_truth: GroundTruth,
    seizure_id: str,
    tolerance_sec: float = 1.0,
) -> ValidationResult:
    """Validate detected gamma onsets against ground truth.

    Parameters
    ----------
    detected_df : pd.DataFrame
        Output from detect_all_onsets. Must have columns: channel, onset_time, sustained.
    ground_truth : GroundTruth
        Known true onset times.
    seizure_id : str
        Which seizure to validate.
    tolerance_sec : float
        Tolerance window for counting a detection as correct.

    Returns
    -------
    ValidationResult
    """
    true_onsets = ground_truth.channel_onset_times.get(seizure_id, {})

    detected = detected_df[detected_df["sustained"]].copy()

    errors = {}
    true_positives = 0
    false_positives = 0

    for _, row in detected.iterrows():
        ch = row["channel"]
        det_time = row["onset_time"]

        # For bipolar channels, match on the anode
        anode = ch.split("-")[0] if "-" in ch else ch

        if anode in true_onsets and det_time is not None:
            error = det_time - true_onsets[anode]
            errors[ch] = error
            if abs(error) <= tolerance_sec:
                true_positives += 1
            else:
                false_positives += 1
        elif det_time is not None:
            false_positives += 1

    # Count how many true onsets were detected
    n_true = len(true_onsets)
    n_detected = len(detected)

    # For channels with true onsets, check if they were detected
    detected_anodes = set()
    for ch in detected["channel"]:
        anode = ch.split("-")[0] if "-" in ch else ch
        detected_anodes.add(anode)

    true_detected = sum(1 for ch in true_onsets if ch in detected_anodes)

    abs_errors = [abs(e) for e in errors.values()]
    mae = float(np.mean(abs_errors)) if abs_errors else float("inf")
    median_ae = float(np.median(abs_errors)) if abs_errors else float("inf")

    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_detected / max(1, n_true)

    return ValidationResult(
        mae=mae,
        median_ae=median_ae,
        precision=precision,
        recall=recall,
        n_detected=n_detected,
        n_true=n_true,
        per_channel_errors=errors,
    )


def print_validation_report(result: ValidationResult) -> str:
    """Format validation results as a readable report."""
    lines = [
        "=== Onset Detection Validation ===",
        f"  True onsets:      {result.n_true}",
        f"  Detected onsets:  {result.n_detected}",
        f"  MAE:              {result.mae:.3f} s",
        f"  Median AE:        {result.median_ae:.3f} s",
        f"  Precision:        {result.precision:.2%}",
        f"  Recall:           {result.recall:.2%}",
    ]

    if result.per_channel_errors:
        lines.append("  Per-channel errors (s):")
        for ch, err in sorted(result.per_channel_errors.items()):
            lines.append(f"    {ch:>15s}: {err:+.3f}")

    return "\n".join(lines)
