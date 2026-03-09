"""Outcome prediction from thalamic network features.

Extracts per-patient thalamic features (onset latency, network metrics,
connectivity) and builds logistic regression models predicting surgical
outcome (Engel class). Falls back to Mann-Whitney U tests when sklearn
is not available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.connectivity.roi import ROIConnectivityResult
from src.spectral.recruitment import RecruitmentResult

THALAMIC_NUCLEI = {"ANT", "PuM", "CM", "MD"}

# Engel classes considered "good" outcome
_GOOD_ENGEL = {"I", "IA", "IB", "IC", "ID"}


@dataclass
class ThalamicFeatures:
    """Per-patient thalamic network feature set for outcome modelling."""

    patient_id: str
    features: dict[str, float]
    engel_class: str
    ilae_class: str


@dataclass
class OutcomeModelResult:
    """Results from outcome prediction model fitting."""

    feature_matrix: pd.DataFrame        # patients x features
    outcome_vector: pd.Series           # Engel class per patient
    coefficients: dict[str, float] | None
    odds_ratios: dict[str, float] | None
    auc_roc: float | None
    feature_importance: pd.DataFrame    # feature, importance, p_value
    loo_auc: float | None = None
    loo_predictions: np.ndarray | None = None
    cv_scores: list[float] | None = None


def _assign_stage(
    time: float,
    seizure_onset: float,
    seizure_end: float,
) -> str:
    """Assign a seizure stage label based on relative timing.

    Stage boundaries (relative to seizure duration):
      - pre-onset: t < seizure_onset
      - onset: 0-20% of seizure duration
      - propagation: 20-80% of seizure duration
      - termination: 80-100% of seizure duration
    """
    if time < seizure_onset:
        return "pre-onset"
    sz_duration = seizure_end - seizure_onset
    if sz_duration <= 0:
        return "onset"
    rel = (time - seizure_onset) / sz_duration
    if rel < 0.2:
        return "onset"
    elif rel < 0.8:
        return "propagation"
    else:
        return "termination"


def extract_thalamic_features(
    patient_id: str,
    onsets_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    roi_conn: ROIConnectivityResult,
    recruitment: RecruitmentResult,
    roi_mapping: dict[str, list[str]],
    seizure_onset: float,
    seizure_end: float,
    engel_class: str = "",
    ilae_class: str = "",
) -> ThalamicFeatures:
    """Extract thalamic network features for a single patient.

    Parameters
    ----------
    patient_id : str
        Patient identifier (e.g., 'P01').
    onsets_df : pd.DataFrame
        Gamma onset results. Columns: channel, onset_time, sustained, ...
    metrics_df : pd.DataFrame
        Dynamic network metrics (from compute_dynamic_metrics).
        Columns: time, roi, tissue_type, metric, value.
    roi_conn : ROIConnectivityResult
        ROI-level connectivity with adjacency (n_win, n_rois, n_rois, n_bands).
    recruitment : RecruitmentResult
        Recruitment timing analysis result.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names.
    seizure_onset : float
        Seizure onset time in seconds.
    seizure_end : float
        Seizure end time in seconds.
    engel_class : str
        Engel outcome class (e.g., 'IA', 'II').
    ilae_class : str
        ILAE outcome class.

    Returns
    -------
    ThalamicFeatures
    """
    features: dict[str, float] = {}

    # --- Onset latency features ---

    # Thalamic onset latencies relative to SOZ median
    thal_latencies: list[float] = []
    for nucleus, onset_time in recruitment.thalamic_onset_by_nucleus.items():
        thal_latencies.append(onset_time - recruitment.soz_median_onset)

    features["mean_thal_onset_latency"] = (
        float(np.mean(thal_latencies)) if thal_latencies else float("nan")
    )
    features["earliest_thal_onset_latency"] = (
        float(np.min(thal_latencies)) if thal_latencies else float("nan")
    )

    # --- Network metric features (stage-based) ---

    # Identify thalamic ROIs in metrics_df
    thal_rois = [
        roi for roi in metrics_df["roi"].unique()
        if roi in THALAMIC_NUCLEI
    ]

    # Assign stages to metrics_df time points
    metrics_with_stage = metrics_df.copy()
    metrics_with_stage["stage"] = metrics_with_stage["time"].apply(
        lambda t: _assign_stage(t, seizure_onset, seizure_end)
    )

    # Mean thalamic node_strength during onset stage
    onset_strength = metrics_with_stage[
        (metrics_with_stage["roi"].isin(thal_rois))
        & (metrics_with_stage["metric"] == "node_strength")
        & (metrics_with_stage["stage"] == "onset")
    ]["value"]
    features["mean_thal_strength_onset"] = (
        float(onset_strength.mean()) if len(onset_strength) > 0 else float("nan")
    )

    # Mean thalamic node_strength during propagation stage
    prop_strength = metrics_with_stage[
        (metrics_with_stage["roi"].isin(thal_rois))
        & (metrics_with_stage["metric"] == "node_strength")
        & (metrics_with_stage["stage"] == "propagation")
    ]["value"]
    features["mean_thal_strength_prop"] = (
        float(prop_strength.mean()) if len(prop_strength) > 0 else float("nan")
    )

    # Max thalamic betweenness during propagation
    prop_betweenness = metrics_with_stage[
        (metrics_with_stage["roi"].isin(thal_rois))
        & (metrics_with_stage["metric"] == "betweenness")
        & (metrics_with_stage["stage"] == "propagation")
    ]["value"]
    features["max_thal_betweenness"] = (
        float(prop_betweenness.max()) if len(prop_betweenness) > 0 else float("nan")
    )

    # Mean thalamic participation_coef during propagation
    prop_participation = metrics_with_stage[
        (metrics_with_stage["roi"].isin(thal_rois))
        & (metrics_with_stage["metric"] == "participation_coef")
        & (metrics_with_stage["stage"] == "propagation")
    ]["value"]
    features["mean_thal_participation"] = (
        float(prop_participation.mean())
        if len(prop_participation) > 0
        else float("nan")
    )

    # --- Thalamus-cortex connectivity at onset ---

    thal_roi_indices: list[int] = []
    cortical_roi_indices: list[int] = []
    for idx, name in enumerate(roi_conn.roi_names):
        if name in THALAMIC_NUCLEI:
            thal_roi_indices.append(idx)
        else:
            cortical_roi_indices.append(idx)

    # Identify onset windows from roi_conn.times
    onset_win_mask = np.array([
        _assign_stage(t, seizure_onset, seizure_end) == "onset"
        for t in roi_conn.times
    ])

    if (
        onset_win_mask.any()
        and len(thal_roi_indices) > 0
        and len(cortical_roi_indices) > 0
    ):
        # Use first band (index 0) for thalamo-cortical connectivity
        onset_adj = roi_conn.adjacency[onset_win_mask, :, :, 0]
        thal_cortex_values: list[float] = []
        for ti in thal_roi_indices:
            for ci in cortical_roi_indices:
                vals = onset_adj[:, ti, ci]
                thal_cortex_values.extend(vals.tolist())
        features["thal_cortex_conn_onset"] = (
            float(np.mean(thal_cortex_values))
            if thal_cortex_values
            else float("nan")
        )
    else:
        features["thal_cortex_conn_onset"] = float("nan")

    # --- Thalamic detection count ---

    # Count thalamic nuclei with at least one sustained gamma onset
    thal_channels_with_onset: set[str] = set()
    sustained_onsets = onsets_df[onsets_df["sustained"] == True]  # noqa: E712
    for _, row in sustained_onsets.iterrows():
        ch = row["channel"]
        # Check if channel belongs to a thalamic ROI
        for nuc in THALAMIC_NUCLEI:
            if nuc in roi_mapping and ch in roi_mapping[nuc]:
                thal_channels_with_onset.add(nuc)
                break

    features["n_thal_detected"] = float(len(thal_channels_with_onset))

    # --- Thalamic recruitment span ---

    if len(thal_latencies) >= 2:
        features["thal_recruitment_span"] = float(
            np.max(thal_latencies) - np.min(thal_latencies)
        )
    elif len(thal_latencies) == 1:
        features["thal_recruitment_span"] = 0.0
    else:
        features["thal_recruitment_span"] = float("nan")

    return ThalamicFeatures(
        patient_id=patient_id,
        features=features,
        engel_class=engel_class,
        ilae_class=ilae_class,
    )


def build_outcome_model(
    features_list: list[ThalamicFeatures],
    outcome_binary: bool = True,
) -> OutcomeModelResult:
    """Build outcome prediction model from per-patient thalamic features.

    If scikit-learn is available, fits a logistic regression with L2
    regularisation on the full sample (for coefficients and odds ratios).
    When the cohort has n >= 5 patients with both outcome classes,
    honest AUC-ROC is estimated via leave-one-out cross-validation
    (LOO-CV). Each LOO fold independently fits StandardScaler +
    LogisticRegression on the training set and predicts on the held-out
    sample. If LOO-CV fails (e.g., a single-class training fold),
    stratified 5-fold CV is used as a fallback. The LOO/CV AUC
    overwrites ``auc_roc`` so that the primary AUC is always the
    honestly-estimated one.

    When scikit-learn is not available, falls back to per-feature
    Mann-Whitney U tests comparing good vs poor outcome groups.

    Parameters
    ----------
    features_list : list[ThalamicFeatures]
        One entry per patient.
    outcome_binary : bool
        If True, binarise Engel class to 'good' (I/IA/IB/IC/ID) vs 'poor'.

    Returns
    -------
    OutcomeModelResult
        Includes ``loo_auc``, ``loo_predictions``, and ``cv_scores``
        when cross-validation was performed.
    """
    if not features_list:
        return OutcomeModelResult(
            feature_matrix=pd.DataFrame(),
            outcome_vector=pd.Series(dtype=str),
            coefficients=None,
            odds_ratios=None,
            auc_roc=None,
            feature_importance=pd.DataFrame(
                columns=["feature", "importance", "p_value"]
            ),
        )

    # Build feature matrix
    rows: list[dict[str, float]] = []
    patient_ids: list[str] = []
    outcomes: list[str] = []

    for tf in features_list:
        rows.append(tf.features)
        patient_ids.append(tf.patient_id)
        outcomes.append(tf.engel_class)

    feature_matrix = pd.DataFrame(rows, index=patient_ids)
    outcome_vector = pd.Series(outcomes, index=patient_ids, name="engel_class")

    # Binarise outcome
    if outcome_binary:
        binary_outcome = outcome_vector.apply(
            lambda x: "good" if x.upper() in _GOOD_ENGEL else "poor"
        )
    else:
        binary_outcome = outcome_vector

    # Drop features that are entirely NaN
    feature_matrix = feature_matrix.dropna(axis=1, how="all")
    # Fill remaining NaN with column median (robust to outliers)
    feature_matrix = feature_matrix.fillna(feature_matrix.median())

    coefficients: dict[str, float] | None = None
    odds_ratios: dict[str, float] | None = None
    auc_roc: float | None = None
    importance_rows: list[dict[str, float | str]] = []

    loo_auc: float | None = None
    loo_predictions: np.ndarray | None = None
    cv_scores_list: list[float] | None = None

    # Try sklearn logistic regression
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        if outcome_binary:
            y = (binary_outcome == "good").astype(int).values
        else:
            # Use label encoding for non-binary
            unique_labels = sorted(outcome_vector.unique())
            label_map = {lab: i for i, lab in enumerate(unique_labels)}
            y = outcome_vector.map(label_map).values

        X = feature_matrix.values
        feature_names = list(feature_matrix.columns)

        # Standardise features (full-sample fit for coefficients)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Fit logistic regression on full data for coefficients/odds_ratios
        model = LogisticRegression(
            penalty="l2",
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        model.fit(X_scaled, y)

        # Extract coefficients
        coefs = model.coef_.ravel()
        coefficients = {
            name: float(c) for name, c in zip(feature_names, coefs)
        }
        odds_ratios = {
            name: float(np.exp(c)) for name, c in zip(feature_names, coefs)
        }

        # --- LOO-CV for honest AUC estimation ---
        n_patients = len(y)
        n_classes = len(np.unique(y))

        if n_patients >= 5 and n_classes > 1:
            from sklearn.model_selection import LeaveOneOut, StratifiedKFold
            from sklearn.metrics import roc_auc_score

            # Attempt LOO-CV
            loo_success = False
            try:
                loo = LeaveOneOut()
                loo_probs = np.zeros(n_patients, dtype=float)

                for train_idx, test_idx in loo.split(X):
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train = y[train_idx]

                    # Check that both classes are present in the train fold
                    if len(np.unique(y_train)) < 2:
                        raise ValueError(
                            "Single-class fold in LOO-CV"
                        )

                    fold_scaler = StandardScaler()
                    X_train_sc = fold_scaler.fit_transform(X_train)
                    X_test_sc = fold_scaler.transform(X_test)

                    fold_model = LogisticRegression(
                        penalty="l2",
                        C=1.0,
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=42,
                    )
                    fold_model.fit(X_train_sc, y_train)
                    loo_probs[test_idx] = fold_model.predict_proba(
                        X_test_sc
                    )[:, 1]

                loo_auc = float(roc_auc_score(y, loo_probs))
                loo_predictions = loo_probs
                loo_success = True
            except (ValueError, np.linalg.LinAlgError):
                # LOO failed (e.g., single-class fold), fall back
                loo_success = False

            if not loo_success:
                # Fallback: stratified 5-fold CV
                n_folds = min(5, n_patients)
                skf = StratifiedKFold(
                    n_splits=n_folds, shuffle=True, random_state=42,
                )
                fold_scores: list[float] = []
                skf_probs = np.zeros(n_patients, dtype=float)

                try:
                    for train_idx, test_idx in skf.split(X, y):
                        X_train, X_test = X[train_idx], X[test_idx]
                        y_train, y_test = y[train_idx], y[test_idx]

                        if len(np.unique(y_train)) < 2:
                            continue

                        fold_scaler = StandardScaler()
                        X_train_sc = fold_scaler.fit_transform(X_train)
                        X_test_sc = fold_scaler.transform(X_test)

                        fold_model = LogisticRegression(
                            penalty="l2",
                            C=1.0,
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=42,
                        )
                        fold_model.fit(X_train_sc, y_train)
                        probs = fold_model.predict_proba(X_test_sc)[:, 1]
                        skf_probs[test_idx] = probs

                        if len(np.unique(y_test)) > 1:
                            fold_scores.append(
                                float(roc_auc_score(y_test, probs))
                            )

                    if fold_scores:
                        cv_scores_list = fold_scores
                        loo_auc = float(np.mean(fold_scores))
                        loo_predictions = skf_probs
                except (ValueError, np.linalg.LinAlgError):
                    pass

        # Full-sample AUC (refit AUC, not honest)
        if n_classes > 1:
            from sklearn.metrics import roc_auc_score

            y_prob = model.predict_proba(X_scaled)[:, 1]
            auc_roc = float(roc_auc_score(y, y_prob))
        # Use LOO AUC as the primary auc_roc when available
        if loo_auc is not None:
            auc_roc = loo_auc

        # Feature importance from absolute coefficient value
        for name, c in zip(feature_names, coefs):
            importance_rows.append({
                "feature": name,
                "importance": float(np.abs(c)),
                "p_value": float("nan"),  # logistic regression doesn't provide p-values directly
            })

    except ImportError:
        # Fallback: Mann-Whitney U per feature
        if outcome_binary:
            good_mask = binary_outcome == "good"
            poor_mask = binary_outcome == "poor"
        else:
            # Cannot run Mann-Whitney without binary split
            good_mask = pd.Series(False, index=outcome_vector.index)
            poor_mask = pd.Series(False, index=outcome_vector.index)

        for col in feature_matrix.columns:
            good_vals = feature_matrix.loc[good_mask, col].dropna().values
            poor_vals = feature_matrix.loc[poor_mask, col].dropna().values

            if len(good_vals) >= 2 and len(poor_vals) >= 2:
                stat, p_val = scipy_stats.mannwhitneyu(
                    good_vals, poor_vals, alternative="two-sided",
                )
                importance = -np.log10(max(p_val, 1e-300))
            else:
                p_val = float("nan")
                importance = 0.0

            importance_rows.append({
                "feature": col,
                "importance": float(importance),
                "p_value": float(p_val),
            })

    feature_importance = pd.DataFrame(importance_rows)
    if len(feature_importance) > 0:
        feature_importance = feature_importance.sort_values(
            "importance", ascending=False,
        ).reset_index(drop=True)

    return OutcomeModelResult(
        feature_matrix=feature_matrix,
        outcome_vector=outcome_vector,
        coefficients=coefficients,
        odds_ratios=odds_ratios,
        auc_roc=auc_roc,
        feature_importance=feature_importance,
        loo_auc=loo_auc,
        loo_predictions=loo_predictions,
        cv_scores=cv_scores_list,
    )


def compute_spatial_thalamic_gradient(
    contacts_df: pd.DataFrame,
    onsets_df: pd.DataFrame,
    gamma_power: np.ndarray,
    times: np.ndarray,
    ch_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute spatial gradient of gamma onset and power along thalamic shafts.

    For each thalamic contact, correlates electrode position along the shaft
    with onset latency and peak gamma power to characterise within-nucleus
    spatial gradients.

    Parameters
    ----------
    contacts_df : pd.DataFrame
        Columns: contact, thalamic_nucleus, x, y, z, shaft_id, tissue_type.
    onsets_df : pd.DataFrame
        Gamma onset results. Columns: channel, onset_time, sustained, ...
    gamma_power : np.ndarray
        Shape (n_channels, n_times) — gamma band power per channel.
    times : np.ndarray
        Shape (n_times,) — time axis in seconds.
    ch_names : list[str]
        Channel names corresponding to rows of gamma_power.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        contact_df : per-contact data with columns: contact, nucleus, x, y, z,
            onset_latency, peak_gamma, distance_to_centroid, shaft_position.
        summary_df : per-nucleus gradient summary with columns: nucleus, metric,
            spearman_rho, p_value.
    """
    # Filter to thalamic contacts
    thal_contacts = contacts_df[
        contacts_df["tissue_type"] == "thalamus"
    ].copy()

    if len(thal_contacts) == 0:
        empty_contact = pd.DataFrame(columns=[
            "contact", "nucleus", "x", "y", "z",
            "onset_latency", "peak_gamma", "distance_to_centroid",
            "shaft_position",
        ])
        empty_summary = pd.DataFrame(columns=[
            "nucleus", "metric", "spearman_rho", "p_value",
        ])
        return empty_contact, empty_summary

    # Build channel name lookup for onsets (bipolar channels: anode-cathode)
    # Map anode name -> onset_time from onsets_df
    onset_lookup: dict[str, float] = {}
    for _, row in onsets_df.iterrows():
        if row["sustained"]:
            ch = str(row["channel"])
            anode = ch.split("-")[0] if "-" in ch else ch
            onset_time = row["onset_time"]
            if onset_time is not None and not np.isnan(onset_time):
                onset_lookup[anode] = float(onset_time)

    # Build channel name -> index for gamma_power lookup
    ch_to_idx: dict[str, int] = {ch: i for i, ch in enumerate(ch_names)}

    # Compute per-nucleus centroid
    nucleus_coords: dict[str, list[np.ndarray]] = {}
    for _, row in thal_contacts.iterrows():
        nuc = str(row["thalamic_nucleus"])
        if nuc not in THALAMIC_NUCLEI:
            continue
        coord = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
        if nuc not in nucleus_coords:
            nucleus_coords[nuc] = []
        nucleus_coords[nuc].append(coord)

    nucleus_centroids: dict[str, np.ndarray] = {
        nuc: np.mean(coords, axis=0)
        for nuc, coords in nucleus_coords.items()
        if len(coords) > 0
    }

    # Extract shaft position from contact name (trailing digits)
    def _extract_shaft_position(contact_name: str) -> int:
        """Extract the contact number from names like 'ANT1', 'PuM3'."""
        match = re.search(r"(\d+)$", contact_name)
        return int(match.group(1)) if match else 0

    # Build per-contact data
    contact_rows: list[dict[str, float | str | int]] = []
    for _, row in thal_contacts.iterrows():
        contact = str(row["contact"])
        nuc = str(row["thalamic_nucleus"])
        if nuc not in THALAMIC_NUCLEI:
            continue

        x, y, z = float(row["x"]), float(row["y"]), float(row["z"])
        coord = np.array([x, y, z])

        # Onset latency
        onset_latency = onset_lookup.get(contact, float("nan"))

        # Peak gamma power — find matching channel in ch_names
        # Try exact contact name first, then look for bipolar channels
        # starting with this contact as the anode
        peak_gamma = float("nan")
        matched_idx: int | None = None
        if contact in ch_to_idx:
            matched_idx = ch_to_idx[contact]
        else:
            # Look for bipolar channel with this contact as anode
            for ch_name, idx in ch_to_idx.items():
                if ch_name.startswith(contact + "-") or ch_name == contact:
                    matched_idx = idx
                    break

        if matched_idx is not None and matched_idx < gamma_power.shape[0]:
            peak_gamma = float(np.max(gamma_power[matched_idx]))

        # Distance to nucleus centroid
        distance_to_centroid = float("nan")
        if nuc in nucleus_centroids:
            distance_to_centroid = float(
                np.linalg.norm(coord - nucleus_centroids[nuc])
            )

        shaft_position = _extract_shaft_position(contact)

        contact_rows.append({
            "contact": contact,
            "nucleus": nuc,
            "x": x,
            "y": y,
            "z": z,
            "onset_latency": onset_latency,
            "peak_gamma": peak_gamma,
            "distance_to_centroid": distance_to_centroid,
            "shaft_position": shaft_position,
        })

    contact_df = pd.DataFrame(contact_rows)

    # Compute per-nucleus Spearman correlations
    summary_rows: list[dict[str, float | str]] = []
    for nuc in sorted(THALAMIC_NUCLEI):
        nuc_data = contact_df[contact_df["nucleus"] == nuc]
        if len(nuc_data) < 3:
            # Need at least 3 points for meaningful correlation
            for metric_name in ["onset_latency", "peak_gamma"]:
                summary_rows.append({
                    "nucleus": nuc,
                    "metric": metric_name,
                    "spearman_rho": float("nan"),
                    "p_value": float("nan"),
                })
            continue

        shaft_pos = nuc_data["shaft_position"].values

        # Spearman: shaft_position vs onset_latency
        latencies = nuc_data["onset_latency"].values
        valid_lat = ~np.isnan(latencies)
        if valid_lat.sum() >= 3:
            rho_lat, p_lat = scipy_stats.spearmanr(
                shaft_pos[valid_lat], latencies[valid_lat],
            )
        else:
            rho_lat, p_lat = float("nan"), float("nan")

        summary_rows.append({
            "nucleus": nuc,
            "metric": "onset_latency",
            "spearman_rho": float(rho_lat),
            "p_value": float(p_lat),
        })

        # Spearman: shaft_position vs peak_gamma
        peak_gammas = nuc_data["peak_gamma"].values
        valid_pg = ~np.isnan(peak_gammas)
        if valid_pg.sum() >= 3:
            rho_pg, p_pg = scipy_stats.spearmanr(
                shaft_pos[valid_pg], peak_gammas[valid_pg],
            )
        else:
            rho_pg, p_pg = float("nan"), float("nan")

        summary_rows.append({
            "nucleus": nuc,
            "metric": "peak_gamma",
            "spearman_rho": float(rho_pg),
            "p_value": float(p_pg),
        })

    summary_df = pd.DataFrame(summary_rows)

    return contact_df, summary_df
