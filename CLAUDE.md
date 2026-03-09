# Singh Thalamus — SEEG Thalamo-Cortical Analysis Pipeline

## What This Is

An end-to-end pipeline for analyzing thalamo-cortical dynamics during seizures using stereo-EEG (SEEG) recordings. It processes iEEG data through time-frequency decomposition, gamma onset detection, functional connectivity, graph-theoretic network analysis, recruitment mapping, directional connectivity, phase-amplitude coupling, hub detection, HFO detection, artifact rejection, per-seizure reproducibility analysis, and outcome prediction to characterize how thalamic nuclei (ANT, PuM, CM, MD) participate in seizure dynamics.

Currently runs on **synthetic data** (no real patient data yet) with a BIDS-compatible format. An OpenNeuro ds003029 loader is included for real data. Includes a Streamlit dashboard for interactive exploration and clinical PDF report generation.

## Quick Start

```bash
# Single synthetic patient (generates data + all figures + stats)
python scripts/run_full_pipeline.py --patient P01

# Group analysis (5 synthetic patients + group-level figures + outcome model)
python scripts/run_group_analysis.py --n-patients 5

# Real patient from OpenNeuro ds003029
python scripts/run_real_data.py --bids-root data/openneuro/ds003029 --subject sub-jh101 --download

# Interactive dashboard
streamlit run dashboard.py
```

Output goes to `figures/` (PNGs + interactive HTMLs) and `results/` (TSV tables + clinical PDF reports).

## Project Structure

```
singh_thalamus/
├── config/base.yaml          # All pipeline parameters (Pydantic-validated)
├── dashboard.py              # Streamlit interactive explorer (7 sections)
├── scripts/
│   ├── run_full_pipeline.py   # Single patient: 16-stage pipeline
│   ├── run_group_analysis.py  # Multi-patient cohort + outcome model
│   └── run_real_data.py       # OpenNeuro ds003029 real SEEG loader
├── src/
│   ├── config.py              # PipelineConfig (Pydantic) + from_yaml()
│   ├── simulation/synthetic.py  # Synthetic SEEG generation with ground truth
│   ├── io/
│   │   ├── metadata.py        # TSV loaders: contacts, seizures, labels, outcome
│   │   ├── bids_io.py         # BIDS FIF read/write
│   │   └── openneuro.py       # ds003029 download + BIDS parsing
│   ├── preprocessing/
│   │   ├── bad_channels.py    # 4-criteria bad channel detection
│   │   ├── pipeline.py        # notch → bandpass → bipolar re-ref
│   │   └── artifacts.py       # Amplitude/gradient artifact detection + optional ICA
│   ├── spectral/
│   │   ├── tfr.py             # Morlet TFR (dense 1-120Hz + sparse 120-250Hz)
│   │   ├── gamma.py           # Band power extraction
│   │   ├── onset.py           # Sustained gamma onset detection
│   │   ├── recruitment.py     # Gamma recruitment timing, propagation velocity, interictal burden
│   │   ├── pac.py             # Phase-amplitude coupling (Tort et al. 2010 modulation index)
│   │   └── hfo.py             # HFO detection: ripples (80-250 Hz) + fast ripples (250-500 Hz)
│   ├── connectivity/
│   │   ├── core.py            # Sliding-window coh/PLI
│   │   ├── roi.py             # Channel→ROI aggregation
│   │   ├── cross_correlation.py  # Lagged gamma cross-correlation (cortex→thalamus)
│   │   └── directional.py     # Phase Slope Index (Nolte et al. 2008) directional connectivity
│   ├── network/
│   │   ├── build.py           # Adaptive-threshold graph construction
│   │   ├── metrics.py         # Strength, betweenness, participation, modularity
│   │   └── hubs.py            # Hub detection: provincial vs connector (Guimera-Amaral)
│   ├── viz/
│   │   ├── brain3d.py         # 3D electrode + brain surface (matplotlib + Plotly)
│   │   ├── spectrograms.py    # TFR heatmaps, gamma timecourses, onset raster
│   │   ├── connectivity_plots.py  # ROI matrices, stage progression, lag heatmaps, PSI flow
│   │   ├── graph_plots.py     # Circular/spring layouts, radar fingerprints, hub evolution, PAC matrix
│   │   ├── recruitment_plots.py   # Recruitment waterfall, 3D sequence, interictal gamma, spatial gradient
│   │   ├── atlas_overlay.py   # Morel thalamic atlas: 3D overlay, 2D slices, contact-nucleus distances
│   │   └── clinical_report.py # 4-page clinical PDF report per patient
│   └── stats/
│       ├── permutation.py     # Paired/unpaired permutation tests + FDR correction + Cohen's d
│       ├── bootstrap.py       # Bootstrap CIs for latencies and metrics
│       ├── validation.py      # Ground truth comparison (MAE, precision, recall)
│       ├── outcome.py         # Thalamic feature extraction + logistic regression + LOO-CV
│       └── per_seizure.py     # Per-seizure analysis + within-patient reproducibility (ICC)
├── tests/                     # 109 tests (pytest)
│   ├── test_config.py
│   ├── test_simulation.py
│   ├── test_preprocessing.py
│   ├── test_spectral.py
│   ├── test_connectivity.py
│   ├── test_stats.py
│   ├── test_recruitment.py
│   ├── test_cross_correlation.py
│   ├── test_directional.py
│   ├── test_pac.py
│   ├── test_hubs.py
│   ├── test_outcome.py
│   ├── test_fdr_effects.py    # FDR correction + Cohen's d (7 tests)
│   ├── test_hfo.py            # HFO detection (5 tests)
│   ├── test_artifacts.py      # Artifact rejection (4 tests)
│   ├── test_per_seizure.py    # Per-seizure reproducibility (4 tests)
│   └── test_atlas.py          # Atlas overlay + nucleus verification (4 tests)
├── data/                      # Generated at runtime
│   ├── raw/                   # BIDS-formatted raw FIF
│   ├── metadata/              # TSV tables (contacts, seizures, labels, etc.)
│   └── derivatives/           # Intermediate results
├── figures/                   # All generated figures
└── results/                   # TSV results + validation reports + clinical PDFs
```

## Pipeline Steps (16 stages)

1. **Synthetic data generation** — 42 channels (30 cortical + 12 thalamic), 300s recording, 3 seizures with ground truth onset times
2. **Preprocessing** — Bad channel detection (flatline/kurtosis/line-noise/variance) → notch 60/120/180Hz → bandpass 1-250Hz → bipolar re-referencing along shafts
3. **Artifact rejection** — Amplitude-based and gradient-based artifact detection, optional ICA cleaning, clean segment identification
4. **Time-frequency** — Morlet wavelets: 60 frequencies 1-120Hz (dense) + 10 frequencies 120-250Hz (sparse), z-score baseline normalization, n_cycles = freqs/2 clipped [3, 12]
5. **Gamma onset** — Sustained threshold crossing (k=2.0 x baseline sigma, >=300ms duration, SNR>=2.0, 200ms smoothing)
6. **HFO detection** — RMS-envelope thresholding for ripples (80-250 Hz) and fast ripples (250-500 Hz), co-occurrence analysis, SOZ enrichment testing
7. **Spectral figures** — Spectrograms, gamma timecourses, onset latency histograms, onset raster plots, 3D electrode visualizations with brain surface
8. **Connectivity** — Sliding-window coherence + PLI, 4s windows, 75% overlap, ROI-level aggregation
9. **Network** — Adaptive-threshold graph construction (75th percentile, 60% lower for thalamo-cortical edges, min 2 edges/node), dynamic metrics over time
10. **Statistics** — Permutation tests (pre-onset vs onset, onset vs propagation) with FDR correction (Benjamini-Hochberg) and Cohen's d effect sizes, bootstrap CIs for onset latencies and network metrics, ground truth validation
11. **Recruitment mapping** — Gamma recruitment order, propagation velocity, interictal gamma burden analysis
12. **Cortex-to-thalamus pathways** — Lagged gamma cross-correlation (cortical ranking), Phase Slope Index directional connectivity
13. **PAC + hub dynamics** — Theta-gamma phase-amplitude coupling (Tort MI), dynamic hub detection (provincial vs connector hubs)
14. **Per-seizure analysis** — Independent analysis of each seizure event, within-patient reproducibility metrics (ICC for onset times, Spearman for recruitment order, hub consistency)
15. **Outcome features** — Per-patient thalamic feature extraction (9 features), spatial thalamic gradient analysis, logistic regression with LOO cross-validation
16. **Atlas + clinical report** — Morel atlas overlay (3D + 2D slices), contact-nucleus distance verification, 4-page clinical PDF report per patient

## Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| High-pass | 1 Hz (not 0.5 Hz) | Spectral stability |
| Re-referencing | Bipolar along shafts | Reduces volume conduction |
| n_cycles | freqs/2 clipped [3, 12] | Balanced time-frequency resolution |
| Connectivity metric | `coh` (not `imcoh`) | `imcoh` not valid in mne-connectivity |
| Connectivity overlap | 0.75 (default) | Good temporal resolution with sufficient samples |
| Symmetrization | `np.maximum(mat, mat.T)` | mne-connectivity returns lower-triangle only |
| Thalamic thresholding | 60% of global threshold | Prevents thalamic node isolation |
| Min edges | 2 per node | Guarantees node participation in metrics |
| Stage assignment | Seizure-relative timing | pre-onset → onset (0-20%) → propagation (20-80%) → termination (80-100%) |
| PAC method | Tort et al. (2010) MI | KL divergence from uniform, normalized to [0,1] |
| Hub detection | Composite score (0.4xstrength + 0.3xbetweenness + 0.3xparticipation) | Guimera-Amaral framework |
| Directional connectivity | Phase Slope Index (Nolte 2008) | Robust to volume conduction, interpretable sign |
| Outcome model | Logistic regression (sklearn) with Mann-Whitney fallback | Works with small cohorts |
| Multiple comparisons | Benjamini-Hochberg FDR correction | Controls false discovery rate across many tests |
| Effect size | Cohen's d (pooled SD) | Standard measure for group comparisons |
| Cross-validation | LOO-CV with StratifiedKFold fallback | Honest AUC estimation for small cohorts |
| HFO detection | RMS-envelope thresholding | Simple, interpretable, validated in literature |
| Artifact rejection | Amplitude + gradient thresholding | Catches both large transients and sharp artifacts |
| Reproducibility | ICC (intraclass correlation) | Standard metric for within-patient consistency |
| Atlas boundaries | Parametric ellipsoid approximations | Morel atlas cannot be distributed; MNI centroids from literature |

## Config (`config/base.yaml`)

All parameters are centralized and Pydantic-validated. Key sections:
- `filters`: l_freq=1.0, h_freq=250.0, notch at 60/120/180Hz
- `gamma_onset`: threshold_k=2.0, min_duration_ms=300, band=[30,100]
- `connectivity`: metrics=[coh, pli], window_sec=4.0, overlap=0.75
- `network`: threshold_percentile=75, 6 metrics computed
- `artifacts`: amplitude_threshold_uv=1000.0, gradient_threshold_uv=200.0, use_ica=false
- `hfo`: ripple_band=[80,250], fast_ripple_band=[250,500], threshold_sd=3.0, min_cycles=4
- `recruitment`: soz_roi, min_onset_snr, velocity_min_distance_mm, interictal_buffer_sec
- `cross_correlation`: max_lag_ms=500, min_correlation=0.1
- `directional`: method=psi, n_fft=512, band=[30,100]
- `pac`: phase_band=[4,8], amp_band=[30,100], method=tort, n_bins=18
- `hub_detection`: threshold_percentile=75, weights (strength=0.4, betweenness=0.3, participation=0.3), connector_threshold=0.3
- `paths`: bids_root, derivatives, metadata, figures, results

## Key Data Types

| Type | Module | Fields |
|------|--------|--------|
| `PipelineConfig` | config.py | All sub-configs, `from_yaml()`, `get_path()` |
| `SyntheticResult` | synthetic.py | raw, contacts/seizures/labels/subjects/outcome DFs, ground_truth |
| `PreprocResult` | pipeline.py | raw, bad_channel_report, reference_type |
| `ArtifactResult` | artifacts.py | clean_raw, artifact_annotations, n_artifacts, artifact_ratio, clean_segments, ica_components_removed, report |
| `TFRResult` | tfr.py | power (ch x freq x time), freqs, times, ch_names, sfreq |
| `ConnectivityResult` | core.py | adjacency (win x ch x ch x band), times, bands, metric |
| `ROIConnectivityResult` | roi.py | adjacency (win x roi x roi x band), roi_names |
| `GraphMetrics` | metrics.py | node_strength, betweenness, eigenvector, clustering, participation_coef, modularity |
| `RecruitmentResult` | recruitment.py | onset_order DF, earliest_cortical/thalamic, soz_median_onset, recruitment_sequence |
| `LaggedCorrelationResult` | cross_correlation.py | correlations DF, cortical_ranking DF, thalamic_summary DF |
| `DirectionalConnectivityResult` | directional.py | psi_matrix (signed), roi_names, net_direction DF |
| `PACResult` | pac.py | mi_matrix (n_ch x n_ch), ch_names, phase/amp bands |
| `HubResult` | hubs.py | hub_scores, hub_classification, provincial_hubs, connector_hubs |
| `HFOEvent` | hfo.py | channel, start_time, end_time, duration_ms, peak_amplitude, peak_frequency, hfo_type |
| `HFOResult` | hfo.py | events, rates (per-channel DF), co_occurrence (pair DF), soz_enrichment |
| `SeizureResult` | per_seizure.py | seizure_idx, onset_time, end_time, onsets_df, recruitment_sequence, thalamic_onset_latencies, mean_connectivity, hub_nuclei |
| `ReproducibilityResult` | per_seizure.py | n_seizures, seizure_results, onset_consistency, recruitment_order_correlation, thalamic_latency_icc, hub_consistency, summary |
| `ThalamicFeatures` | outcome.py | patient_id, features dict (9 features), engel_class |
| `OutcomeModelResult` | outcome.py | feature_matrix, coefficients, odds_ratios, auc_roc, feature_importance, loo_auc, loo_predictions, cv_scores |
| `ClinicalReportData` | clinical_report.py | patient_id, n_seizures, n_channels, thalamic_latencies, recruitment_sequence, hub_nuclei, ripple_rate_soz, thalamic_features |
| `PermutationResult` | permutation.py | observed_stat, null_distribution, p_value, significant, effect_size, fdr_significant, p_value_corrected |
| `BootstrapCI` | bootstrap.py | estimate, ci_low, ci_high |
| `ValidationResult` | validation.py | mae, precision, recall, per_channel_errors |

## Known Issues & Gotchas

- **Bipolar cancellation in synthetic data**: Contacts need amplitude/phase variation (not identical signals)
- **`imcoh` crashes mne-connectivity**: Use `coh` instead. Valid: coh, plv, ciplv, pli, wpli
- **mne-connectivity lower-triangle**: Always symmetrize with `np.maximum(mat, mat.T)`
- **Bad channels before bipolar**: Must `raw.drop_channels(bads)` before `set_bipolar_reference`
- **plotly titlefont deprecated**: Use `title=dict(text=..., font=dict(...))`
- **matplotlib boxplot labels**: Use `tick_labels=` not `labels=` (deprecated 3.9)
- **pd.groupby observed**: Put `observed=False` on `.groupby()` not on `pd.cut()`
- **nibabel endianness**: FreeSurfer surfaces load as big-endian; convert with `np.ascontiguousarray(dtype=float64)` before passing to Plotly
- **HFO band exceeds Nyquist**: Fast ripple detection (250-500 Hz) silently returns no events when sfreq < 1000 Hz
- **ICA on few channels**: ICA requires n_components < n_channels; skipped automatically when too few channels

## Testing

```bash
pytest tests/ -v     # 109 tests across config, simulation, preprocessing, spectral, connectivity, stats, recruitment, cross-correlation, directional, PAC, hubs, outcome, FDR, HFO, artifacts, per-seizure, atlas
```

## Dependencies

Core: `mne`, `mne-connectivity`, `numpy`, `scipy`, `pandas`, `networkx`, `pydantic`, `pyyaml`
Viz: `matplotlib`, `plotly`, `seaborn`, `nibabel`
ML: `scikit-learn` (optional, for logistic regression outcome model; falls back to scipy Mann-Whitney)
Dashboard: `streamlit`
Optional: `openneuro-py` (for real data download)
