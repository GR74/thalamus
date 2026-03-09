"""
Thalamo-Cortical SEEG Analysis Dashboard
=========================================
Interactive Streamlit dashboard for exploring pipeline results.

Launch with:
    streamlit run dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Page config & global style
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Thalamo-Cortical SEEG Analysis Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
    /* Dark background overrides */
    .stApp {
        background-color: #0a0a23;
    }
    header[data-testid="stHeader"] {
        background-color: #0a0a23;
    }
    section[data-testid="stSidebar"] {
        background-color: #12122b;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0e0ff;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #1a1a3e;
        border: 1px solid #2c2c54;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #a0a0d0 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e0e0ff !important;
    }

    /* Dataframe styling */
    .stDataFrame {
        border: 1px solid #2c2c54;
        border-radius: 8px;
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #1a1a3e 0%, #0a0a23 100%);
        border-left: 4px solid #4a90d9;
        padding: 10px 16px;
        margin: 20px 0 12px 0;
        border-radius: 0 8px 8px 0;
    }
    .section-header h3 {
        color: #e0e0ff;
        margin: 0;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #a0a0d0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #4a90d9 !important;
    }

    /* Warning/info boxes */
    div[data-testid="stAlert"] {
        background-color: #1a1a3e;
        border: 1px solid #2c2c54;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


def _load_tsv(path: Path) -> pd.DataFrame | None:
    """Load a TSV file; return None if missing or empty."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, sep="\t")
        if df.empty:
            return None
        return df
    except Exception:
        return None


def _load_txt(path: Path) -> str | None:
    """Load a plain text file; return None if missing."""
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def _show_image(path: Path, caption: str = "", use_width: int | None = None) -> None:
    """Display a PNG image or show a warning if missing."""
    if path.exists():
        kwargs = {"caption": caption}
        if use_width is not None:
            kwargs["width"] = use_width
        st.image(str(path), **kwargs)
    else:
        st.warning(f"Image not found: {path.name}")


def _embed_html(path: Path, height: int = 600) -> None:
    """Embed an interactive Plotly HTML file using an iframe."""
    if path.exists():
        html_content = path.read_text(encoding="utf-8")
        components.html(html_content, height=height, scrolling=True)
    else:
        st.warning(f"Interactive figure not found: {path.name}")


def _section_header(title: str) -> None:
    """Render a styled section header."""
    st.markdown(
        f'<div class="section-header"><h3>{title}</h3></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Discover patients
# ---------------------------------------------------------------------------

def _discover_patients() -> list[str]:
    """Find patient IDs from result files (pattern: {PID}_gamma_onsets.tsv)."""
    patients: set[str] = set()
    if RESULTS_DIR.exists():
        for f in RESULTS_DIR.glob("*_gamma_onsets.tsv"):
            name = f.stem  # e.g. P01_gamma_onsets
            pid = name.replace("_gamma_onsets", "")
            if pid and not pid.startswith("group"):
                patients.add(pid)
    return sorted(patients)


def _has_group_results() -> bool:
    """Check whether group-level aggregated results exist."""
    return (RESULTS_DIR / "group_permutation_tests.tsv").exists()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Thalamo-Cortical SEEG")
    st.markdown("---")

    patients = _discover_patients()
    if not patients:
        st.error("No patient results found in results/ directory. Run the pipeline first.")
        st.stop()

    patient_id = st.selectbox("Patient", patients, index=0)

    st.markdown("---")

    sections = [
        "Overview",
        "Spectral Analysis",
        "Connectivity & Network",
        "Recruitment & Propagation",
        "PAC & Hub Dynamics",
        "Thalamic Features & Outcome",
    ]
    if _has_group_results():
        sections.append("Group Analysis")

    section = st.radio("Analysis Section", sections, index=0)

    st.markdown("---")
    st.caption("Singh Thalamus Pipeline")
    st.caption(f"Project root: {PROJECT_ROOT}")


# ---------------------------------------------------------------------------
# Reusable data loaders (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_patient_metadata(pid: str):
    """Load all metadata tables for a patient."""
    subjects = _load_tsv(METADATA_DIR / "subjects.tsv")
    contacts = _load_tsv(METADATA_DIR / "contacts.tsv")
    seizures = _load_tsv(METADATA_DIR / "seizures.tsv")
    outcome = _load_tsv(METADATA_DIR / "outcome.tsv")
    labels = _load_tsv(METADATA_DIR / "labels.tsv")

    # Filter to patient if multi-patient metadata
    if subjects is not None and "patient_id" in subjects.columns:
        row = subjects[subjects["patient_id"] == pid]
        if not row.empty:
            subjects = row
    if contacts is not None and "patient_id" in contacts.columns:
        contacts = contacts[contacts["patient_id"] == pid]
    if seizures is not None and "patient_id" in seizures.columns:
        seizures = seizures[seizures["patient_id"] == pid]
    if outcome is not None and "patient_id" in outcome.columns:
        outcome = outcome[outcome["patient_id"] == pid]

    return subjects, contacts, seizures, outcome, labels


@st.cache_data(show_spinner=False)
def load_patient_results(pid: str):
    """Load all result TSV files for a patient."""
    return {
        "gamma_onsets": _load_tsv(RESULTS_DIR / f"{pid}_gamma_onsets.tsv"),
        "network_metrics": _load_tsv(RESULTS_DIR / f"{pid}_network_metrics.tsv"),
        "permutation_tests": _load_tsv(RESULTS_DIR / f"{pid}_permutation_tests.tsv"),
        "onset_latency_CI": _load_tsv(RESULTS_DIR / f"{pid}_onset_latency_CI.tsv"),
        "hub_dynamics": _load_tsv(RESULTS_DIR / f"{pid}_hub_dynamics.tsv"),
        "pac_roi": _load_tsv(RESULTS_DIR / f"{pid}_pac_roi.tsv"),
        "propagation_velocity": _load_tsv(RESULTS_DIR / f"{pid}_propagation_velocity.tsv"),
        "psi_directions": _load_tsv(RESULTS_DIR / f"{pid}_psi_directions.tsv"),
        "thalamic_features": _load_tsv(RESULTS_DIR / f"{pid}_thalamic_features.tsv"),
        "thalamic_gradient": _load_tsv(RESULTS_DIR / f"{pid}_thalamic_gradient.tsv"),
        "gradient_summary": _load_tsv(RESULTS_DIR / f"{pid}_gradient_summary.tsv"),
        "recruitment_order": _load_tsv(RESULTS_DIR / f"{pid}_recruitment_order.tsv"),
        "cortical_thalamic_ranking": _load_tsv(RESULTS_DIR / f"{pid}_cortical_thalamic_ranking.tsv"),
        "interictal_gamma": _load_tsv(RESULTS_DIR / f"{pid}_interictal_gamma.tsv"),
        "validation_report": _load_txt(RESULTS_DIR / f"{pid}_validation_report.txt"),
        # Strength CIs per nucleus
        "ANT_strength_CI": _load_tsv(RESULTS_DIR / f"{pid}_ANT_strength_CI.tsv"),
        "PuM_strength_CI": _load_tsv(RESULTS_DIR / f"{pid}_PuM_strength_CI.tsv"),
        "CM_strength_CI": _load_tsv(RESULTS_DIR / f"{pid}_CM_strength_CI.tsv"),
        "MD_strength_CI": _load_tsv(RESULTS_DIR / f"{pid}_MD_strength_CI.tsv"),
    }


# ---------------------------------------------------------------------------
# SECTION: Overview
# ---------------------------------------------------------------------------

def render_overview(pid: str) -> None:
    st.title(f"Patient {pid} -- Overview")

    subjects, contacts, seizures, outcome, labels = load_patient_metadata(pid)
    results = load_patient_results(pid)

    # --- Top-level metrics ---
    col1, col2, col3, col4 = st.columns(4)

    n_seizures = len(seizures) if seizures is not None else "?"
    n_channels = len(contacts) if contacts is not None else "?"
    onsets = results["gamma_onsets"]
    n_sustained = int(onsets["sustained"].sum()) if onsets is not None else "?"
    perm = results["permutation_tests"]
    n_sig = int(perm["significant"].sum()) if perm is not None else "?"
    n_total_tests = len(perm) if perm is not None else "?"

    col1.metric("Seizures", n_seizures)
    col2.metric("Channels", n_channels)
    col3.metric("Sustained Onsets", n_sustained)
    col4.metric("Significant Tests", f"{n_sig}/{n_total_tests}")

    # --- Subject info ---
    _section_header("Subject Information")
    if subjects is not None and not subjects.empty:
        st.dataframe(subjects, use_container_width=True, hide_index=True)
    else:
        st.info("No subject metadata found.")

    # --- Outcome ---
    if outcome is not None and not outcome.empty:
        _section_header("Surgical Outcome")
        st.dataframe(outcome, use_container_width=True, hide_index=True)

    # --- Seizures ---
    _section_header("Seizure Events")
    if seizures is not None:
        st.dataframe(seizures, use_container_width=True, hide_index=True)
    else:
        st.info("No seizure data found.")

    # --- Contacts ---
    _section_header("Electrode Contacts")
    if contacts is not None:
        with st.expander(f"Show all {len(contacts)} contacts", expanded=False):
            st.dataframe(contacts, use_container_width=True, hide_index=True)
    else:
        st.info("No contact data found.")

    # --- Validation report ---
    _section_header("Onset Detection Validation")
    report = results["validation_report"]
    if report is not None:
        st.code(report, language="text")
    else:
        st.info("No validation report found.")

    # --- 3D electrode map ---
    _section_header("3D Electrode Positions")
    _show_image(FIGURES_DIR / f"{pid}_electrodes_3d.png", "Electrode positions (colored by tissue type)")

    html_path = FIGURES_DIR / f"{pid}_electrodes_interactive.html"
    if html_path.exists():
        with st.expander("Interactive 3D Electrode Map", expanded=False):
            _embed_html(html_path, height=550)


# ---------------------------------------------------------------------------
# SECTION: Spectral Analysis
# ---------------------------------------------------------------------------

def render_spectral(pid: str) -> None:
    st.title(f"Patient {pid} -- Spectral Analysis")

    results = load_patient_results(pid)

    # --- Spectrogram ---
    _section_header("Time-Frequency Spectrograms")

    col1, col2 = st.columns(2)
    with col1:
        _show_image(FIGURES_DIR / f"{pid}_spectrogram_SOZ.png", "SOZ Channel Spectrogram")
    with col2:
        _show_image(FIGURES_DIR / f"{pid}_gamma_timecourses.png", "Gamma Timecourses by ROI")

    # Interactive multi-channel spectrogram
    multi_spec = FIGURES_DIR / f"{pid}_multi_spectrogram.html"
    if multi_spec.exists():
        _section_header("Multi-Channel Spectrogram (Interactive)")
        _embed_html(multi_spec, height=600)

    # --- Gamma onset ---
    _section_header("Gamma Onset Detection")

    col1, col2 = st.columns(2)
    with col1:
        _show_image(FIGURES_DIR / f"{pid}_onset_raster.png", "Onset Raster Plot")
    with col2:
        _show_image(FIGURES_DIR / f"{pid}_onset_latencies.png", "Onset Latency Distribution")

    # Onset table
    onsets = results["gamma_onsets"]
    if onsets is not None:
        _section_header("Gamma Onset Table")

        # Summary filter
        show_only_sustained = st.checkbox("Show only sustained onsets", value=True)
        if show_only_sustained:
            display_df = onsets[onsets["sustained"] == True].copy()  # noqa: E712
        else:
            display_df = onsets.copy()

        # Format numeric columns for readability
        float_cols = display_df.select_dtypes(include="float").columns
        format_dict = {c: "{:.3f}" for c in float_cols}
        st.dataframe(
            display_df.style.format(format_dict, na_rep="--"),
            use_container_width=True,
            hide_index=True,
        )

        # Quick stats
        sustained = onsets[onsets["sustained"] == True]  # noqa: E712
        if not sustained.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Median Onset Time (s)", f"{sustained['onset_time'].median():.2f}")
            col2.metric("Mean SNR", f"{sustained['snr'].median():.2f}")
            col3.metric("Mean Peak Gamma", f"{sustained['peak_gamma'].mean():.2f}")

    # Onset latency CIs
    ci_df = results["onset_latency_CI"]
    if ci_df is not None:
        _section_header("Bootstrap CIs for Onset Latency (by Thalamic Nucleus)")
        st.dataframe(
            ci_df.style.format({
                "median_latency_s": "{:.3f}",
                "ci_low": "{:.3f}",
                "ci_high": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# SECTION: Connectivity & Network
# ---------------------------------------------------------------------------

def render_connectivity(pid: str) -> None:
    st.title(f"Patient {pid} -- Connectivity & Network")

    results = load_patient_results(pid)

    # --- Connectivity matrices ---
    _section_header("ROI Connectivity Matrices")

    col1, col2 = st.columns(2)
    with col1:
        _show_image(FIGURES_DIR / f"{pid}_connectivity_low_gamma.png", "Low Gamma Coherence")
    with col2:
        _show_image(FIGURES_DIR / f"{pid}_connectivity_high_gamma.png", "High Gamma Coherence")

    _show_image(FIGURES_DIR / f"{pid}_connectivity_all_bands.png", "All Frequency Bands")

    # Stage progression
    _section_header("Connectivity Stage Progression")
    _show_image(FIGURES_DIR / f"{pid}_connectivity_progression.png", "ROI Connectivity by Seizure Stage")

    # Interactive evolution
    evo_html = FIGURES_DIR / f"{pid}_connectivity_evolution_ANT.html"
    if evo_html.exists():
        _section_header("ANT Connectivity Evolution (Interactive)")
        _embed_html(evo_html, height=500)

    # Cortical-thalamic ranking
    _section_header("Cortical-Thalamic Coupling")
    col1, col2 = st.columns(2)
    with col1:
        _show_image(FIGURES_DIR / f"{pid}_cortical_thalamic_ranking.png", "Cortical Predictors of Thalamic Activity")
    with col2:
        _show_image(FIGURES_DIR / f"{pid}_lag_heatmap.png", "Lag Heatmap")

    ranking = results["cortical_thalamic_ranking"]
    if ranking is not None:
        with st.expander("Cortical-Thalamic Ranking Table"):
            st.dataframe(
                ranking.style.format({
                    "mean_corr_to_thalamus": "{:.4f}",
                    "mean_lag_ms": "{:.1f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

    # --- Network figures ---
    _section_header("Network Topology at Seizure Onset")

    col1, col2 = st.columns(2)
    with col1:
        _show_image(FIGURES_DIR / f"{pid}_network_circular.png", "Circular Layout")
    with col2:
        _show_image(FIGURES_DIR / f"{pid}_network_spring.png", "Spring Layout")

    # Hub comparison
    _show_image(FIGURES_DIR / f"{pid}_hub_comparison.png", "Hub Comparison")

    # Thalamic fingerprint
    _section_header("Thalamic Network Fingerprint")
    _show_image(FIGURES_DIR / f"{pid}_thalamic_fingerprint.png", "Radar chart of thalamic metrics across seizure stages")

    # Metric evolution
    _section_header("Dynamic Network Metrics (Interactive)")
    tabs = st.tabs(["Node Strength", "Participation Coefficient"])
    with tabs[0]:
        _embed_html(FIGURES_DIR / f"{pid}_strength_evolution.html", height=450)
    with tabs[1]:
        _embed_html(FIGURES_DIR / f"{pid}_participation_evolution.html", height=450)

    # Network metrics table
    net_df = results["network_metrics"]
    if net_df is not None:
        _section_header("Network Metrics Table")
        with st.expander(f"Full network metrics ({len(net_df)} rows)", expanded=False):
            st.dataframe(net_df, use_container_width=True, hide_index=True)

    # Permutation tests
    perm = results["permutation_tests"]
    if perm is not None:
        _section_header("Permutation Tests (Stage Comparisons)")
        # Color significant rows
        def _highlight_sig(row):
            if row["significant"]:
                return ["background-color: #1a472a; color: #90ee90"] * len(row)
            return [""] * len(row)

        st.dataframe(
            perm.style.apply(_highlight_sig, axis=1).format({
                "observed_diff": "{:.4f}",
                "p_value": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # Strength CIs per nucleus
    ci_frames = []
    for nuc in ["ANT", "PuM", "CM", "MD"]:
        ci = results.get(f"{nuc}_strength_CI")
        if ci is not None:
            ci_frames.append(ci)
    if ci_frames:
        _section_header("Bootstrap CIs for Node Strength by Stage")
        combined = pd.concat(ci_frames, ignore_index=True)
        st.dataframe(
            combined.style.format({
                "mean_strength": "{:.4f}",
                "ci_low": "{:.4f}",
                "ci_high": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# SECTION: Recruitment & Propagation
# ---------------------------------------------------------------------------

def render_recruitment(pid: str) -> None:
    st.title(f"Patient {pid} -- Recruitment & Propagation")

    results = load_patient_results(pid)

    # Recruitment waterfall
    _section_header("Gamma Recruitment Waterfall")
    _show_image(FIGURES_DIR / f"{pid}_recruitment_waterfall.png", "Channel recruitment order")

    # Interactive 3D recruitment
    recruit_3d = FIGURES_DIR / f"{pid}_recruitment_3d.html"
    if recruit_3d.exists():
        _section_header("3D Recruitment Sequence (Interactive)")
        _embed_html(recruit_3d, height=600)

    # Recruitment order table
    recruit = results["recruitment_order"]
    if recruit is not None:
        _section_header("Recruitment Order")
        st.dataframe(
            recruit.style.format({
                "onset_time": "{:.3f}",
                "latency_rel_soz": "{:.3f}",
            }, na_rep="--"),
            use_container_width=True,
            hide_index=True,
        )

    # Propagation velocity
    _section_header("Propagation Velocity")
    vel = results["propagation_velocity"]
    if vel is not None:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(
                vel.style.format({
                    "distance_mm": "{:.2f}",
                    "time_diff_s": "{:.3f}",
                    "velocity_mm_per_s": "{:.3f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
        with col2:
            st.metric("Mean Velocity (mm/s)", f"{vel['velocity_mm_per_s'].mean():.2f}")
            st.metric("Median Velocity (mm/s)", f"{vel['velocity_mm_per_s'].median():.2f}")
            st.metric("Pairs Computed", len(vel))
    else:
        st.info("No propagation velocity data found.")

    # 3D onset propagation
    prop_3d = FIGURES_DIR / f"{pid}_propagation_3d.html"
    if prop_3d.exists():
        _section_header("3D Onset Propagation (Interactive)")
        _embed_html(prop_3d, height=600)

    # PSI flow
    _section_header("Phase Slope Index (PSI) -- Directional Connectivity")
    _show_image(FIGURES_DIR / f"{pid}_psi_flow.png", "PSI Flow Diagram")

    psi = results["psi_directions"]
    if psi is not None:
        with st.expander("PSI Direction Table"):
            st.dataframe(
                psi.style.format({"psi_value": "{:.6f}"}),
                use_container_width=True,
                hide_index=True,
            )

    # Interictal gamma
    _section_header("Interictal Gamma Burden")
    interictal_html = FIGURES_DIR / f"{pid}_interictal_gamma_3d.html"
    if interictal_html.exists():
        _embed_html(interictal_html, height=550)

    ig = results["interictal_gamma"]
    if ig is not None:
        with st.expander("Interictal Gamma Table"):
            st.dataframe(ig, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# SECTION: PAC & Hub Dynamics
# ---------------------------------------------------------------------------

def render_pac_hubs(pid: str) -> None:
    st.title(f"Patient {pid} -- PAC & Hub Dynamics")

    results = load_patient_results(pid)

    # PAC matrix
    _section_header("Phase-Amplitude Coupling (PAC)")
    _show_image(FIGURES_DIR / f"{pid}_pac_matrix.png", "ROI-level PAC matrix (theta phase x gamma amplitude)")

    pac = results["pac_roi"]
    if pac is not None:
        with st.expander("PAC ROI Table"):
            st.dataframe(
                pac.style.format({"mean_mi": "{:.6f}"}),
                use_container_width=True,
                hide_index=True,
            )

    # Hub evolution
    _section_header("Hub Dynamics Over Time (Interactive)")
    hub_html = FIGURES_DIR / f"{pid}_hub_evolution.html"
    if hub_html.exists():
        _embed_html(hub_html, height=550)
    else:
        st.info("No hub evolution figure found.")

    # Hub dynamics table
    hubs = results["hub_dynamics"]
    if hubs is not None:
        _section_header("Hub Dynamics Table")

        # Summary metrics
        thal_hubs = hubs[(hubs["tissue_type"] == "thalamus") & (hubs["is_hub"])]
        n_thal_hub_nuclei = thal_hubs["roi"].nunique() if not thal_hubs.empty else 0
        n_total_hub_events = len(hubs[hubs["is_hub"]]) if not hubs.empty else 0

        col1, col2, col3 = st.columns(3)
        col1.metric("Thalamic Nuclei as Hubs", n_thal_hub_nuclei)
        col2.metric("Total Hub Events", n_total_hub_events)
        col3.metric("Time Windows", hubs["time"].nunique())

        # Filterable table
        show_hubs_only = st.checkbox("Show hub events only", value=True, key="hub_filter")
        if show_hubs_only:
            display_hubs = hubs[hubs["is_hub"]].copy()
        else:
            display_hubs = hubs.copy()

        with st.expander(f"Hub dynamics ({len(display_hubs)} rows)", expanded=False):
            st.dataframe(
                display_hubs.style.format({"hub_score": "{:.4f}", "time": "{:.1f}"}),
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# SECTION: Thalamic Features & Outcome
# ---------------------------------------------------------------------------

def render_thalamic_features(pid: str) -> None:
    st.title(f"Patient {pid} -- Thalamic Features & Outcome")

    results = load_patient_results(pid)

    # Thalamic features
    _section_header("Extracted Thalamic Features")
    feat = results["thalamic_features"]
    if feat is not None:
        # Transpose for readability (features as rows)
        feat_t = feat.T
        feat_t.columns = ["Value"]
        feat_t.index.name = "Feature"
        st.dataframe(feat_t, use_container_width=True)
    else:
        st.info("No thalamic features found.")

    # Feature importance (only from group analysis)
    _section_header("Feature Importance")
    fi_path = FIGURES_DIR / "group_feature_importance.png"
    if fi_path.exists():
        _show_image(fi_path, "Feature importance for surgical outcome prediction")
    else:
        st.info("Feature importance plot available after group analysis (run_group_analysis.py).")

    # Thalamic gradient
    _section_header("Thalamic Spatial Gradient")
    _show_image(FIGURES_DIR / f"{pid}_thalamic_gradient.png", "Onset latency vs distance to centroid by nucleus")

    grad = results["thalamic_gradient"]
    if grad is not None:
        with st.expander("Thalamic Gradient Data"):
            st.dataframe(grad, use_container_width=True, hide_index=True)

    grad_summary = results["gradient_summary"]
    if grad_summary is not None:
        _section_header("Gradient Summary by Nucleus")
        st.dataframe(grad_summary, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# SECTION: Group Analysis
# ---------------------------------------------------------------------------

def render_group() -> None:
    st.title("Group Analysis")
    st.markdown("Aggregated results across all patients in the cohort.")

    # Group figures
    _section_header("Onset Latencies Across Patients")
    _show_image(FIGURES_DIR / "group_onset_latencies.png", "Gamma onset timing by ROI (all patients)")

    _section_header("Thalamic Node Strength by Seizure Stage")
    _show_image(FIGURES_DIR / "group_network_strength.png", "Violin plots of thalamic node strength")

    _section_header("Clinical Correlations")
    _show_image(FIGURES_DIR / "group_clinical_correlation.png", "Thalamic strength vs epilepsy duration and Engel class")

    _section_header("Permutation Test Summary")
    _show_image(FIGURES_DIR / "group_stats_summary.png", "Group-level significance table")

    # Feature importance
    fi_path = FIGURES_DIR / "group_feature_importance.png"
    if fi_path.exists():
        _section_header("Feature Importance for Outcome Prediction")
        _show_image(fi_path, "Logistic regression coefficients for Engel class prediction")

    # Group data tables
    _section_header("Group Permutation Tests")
    group_perm = _load_tsv(RESULTS_DIR / "group_permutation_tests.tsv")
    if group_perm is not None:
        # Aggregate summary
        summary = group_perm.groupby(["roi", "metric", "comparison"]).agg(
            n_patients=("patient_id", "nunique"),
            n_significant=("significant", "sum"),
            mean_p=("p_value", "mean"),
            mean_diff=("observed_diff", "mean"),
        ).reset_index()
        summary["pct_significant"] = (summary["n_significant"] / summary["n_patients"] * 100).round(1)

        st.dataframe(
            summary.style.format({
                "mean_p": "{:.4f}",
                "mean_diff": "{:.4f}",
                "pct_significant": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Full per-patient permutation results"):
            st.dataframe(group_perm, use_container_width=True, hide_index=True)
    else:
        st.info("No group permutation results found.")

    # Group onset latencies
    _section_header("Group Onset Latency Data")
    group_onsets = _load_tsv(RESULTS_DIR / "group_gamma_onsets.tsv")
    if group_onsets is not None:
        sustained = group_onsets[group_onsets["sustained"] == True]  # noqa: E712
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Channels", len(group_onsets))
        col2.metric("Sustained Onsets", len(sustained))
        col3.metric("Patients", group_onsets["patient_id"].nunique())

        with st.expander("Full group onset data"):
            st.dataframe(group_onsets, use_container_width=True, hide_index=True)
    else:
        st.info("No group onset data found.")

    # Group network metrics
    _section_header("Group Network Metrics")
    group_net = _load_tsv(RESULTS_DIR / "group_network_metrics.tsv")
    if group_net is not None:
        # Per-patient summary of thalamic strength
        thal = group_net[
            (group_net["roi"].isin(["ANT", "PuM", "CM", "MD"]))
            & (group_net["metric"] == "node_strength")
        ]
        if not thal.empty:
            pivot = thal.groupby(["patient_id", "roi"])["value"].mean().reset_index()
            pivot_wide = pivot.pivot(index="patient_id", columns="roi", values="value")
            st.dataframe(
                pivot_wide.style.format("{:.4f}"),
                use_container_width=True,
            )

        with st.expander(f"Full group network metrics ({len(group_net)} rows)"):
            st.dataframe(group_net, use_container_width=True, hide_index=True)
    else:
        st.info("No group network metrics found.")

    # Feature importance table
    fi_tsv = _load_tsv(RESULTS_DIR / "group_feature_importance.tsv")
    if fi_tsv is not None:
        _section_header("Feature Importance Table")
        st.dataframe(fi_tsv, use_container_width=True, hide_index=True)

    # Feature matrix
    fm_tsv = _load_tsv(RESULTS_DIR / "group_feature_matrix.tsv")
    if fm_tsv is not None:
        _section_header("Feature Matrix (All Patients)")
        st.dataframe(fm_tsv, use_container_width=True)


# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------

if section == "Overview":
    render_overview(patient_id)
elif section == "Spectral Analysis":
    render_spectral(patient_id)
elif section == "Connectivity & Network":
    render_connectivity(patient_id)
elif section == "Recruitment & Propagation":
    render_recruitment(patient_id)
elif section == "PAC & Hub Dynamics":
    render_pac_hubs(patient_id)
elif section == "Thalamic Features & Outcome":
    render_thalamic_features(patient_id)
elif section == "Group Analysis":
    render_group()
