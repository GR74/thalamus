# Singh Thalamus — Architecture Reference

## Overview

SEEG thalamo-cortical analysis pipeline for focal epilepsy. Generates synthetic SEEG recordings with realistic seizure dynamics, processes them through spectral analysis, connectivity estimation, graph-theoretic network analysis, recruitment mapping, directional connectivity, phase-amplitude coupling, hub detection, and outcome prediction. Validates results with permutation tests and bootstrap confidence intervals.

```
Synthetic Spec (or Real BIDS)
  |
  v
Raw SEEG (1000 Hz, 42 channels)
  |
  v
Preprocess (bad ch detection, 1-250 Hz bandpass, notch 60/120/180, bipolar re-ref)
  |
  v
Artifact Rejection (amplitude/gradient thresholds, optional ICA)
  |
  v
TFR (Morlet wavelets, 69 frequencies: dense 1-120 Hz + sparse 120-250 Hz)
  |
  v
Gamma Onset Detection (sustained threshold crossing >= 300ms, SNR >= 2.0)
  |
  v
HFO Detection (ripples 80-250 Hz, fast ripples 250-500 Hz, SOZ enrichment)
  |
  v
Connectivity (coherence + PLI, 4s windows, 75% overlap, 7 frequency bands)
  |
  v
ROI Aggregation (cortical regions + thalamic nuclei: ANT, PuM, CM, MD)
  |
  v
Network Graphs (adaptive thresholding, 60% lower threshold for thalamo-cortical edges)
  |
  v
Graph Metrics (strength, betweenness, eigenvector, clustering, participation, modularity)
  |
  v
Statistical Tests (5000-iteration permutation tests + FDR correction + Cohen's d, bootstrap CIs)
  |
  v
Recruitment Mapping (onset rank ordering, propagation velocity, interictal gamma burden)
  |
  v
Cortex-to-Thalamus Pathways (lagged cross-correlation, Phase Slope Index)
  |
  v
PAC + Hub Dynamics (theta-gamma coupling, provincial/connector hub classification)
  |
  v
Outcome Features (9 thalamic features, spatial gradient, logistic regression + LOO-CV)
  |
  v
Per-Seizure Analysis (independent seizure processing, ICC reproducibility)
  |
  v
Atlas Overlay (Morel thalamic atlas, 3D/2D nucleus visualization, contact verification)
  |
  v
Clinical PDF Report (4-page per-patient summary)
  |
  v
Figures (30+ per patient) + Results TSVs + Clinical PDFs
  |
  v
[Optional] Streamlit Dashboard (interactive exploration of all results)
```

---

## Project Structure

```
singh_thalamus/
  config/
    base.yaml                    # All pipeline parameters (Pydantic-validated)
  dashboard.py                   # Streamlit interactive explorer (7 sections)
  scripts/
    run_full_pipeline.py         # Single synthetic patient (16 stages)
    run_real_data.py             # Real BIDS data (OpenNeuro ds003029)
    run_group_analysis.py        # Multi-patient cohort (5 patients) + outcome model
  src/
    config.py                    # PipelineConfig + 15 nested Pydantic models
    simulation/
      synthetic.py               # Synthetic SEEG generator with ground truth
    preprocessing/
      pipeline.py                # Bad ch -> notch -> bandpass -> bipolar re-ref
      bad_channels.py            # 4-criteria detection (flatline, kurtosis, line noise, variance)
      artifacts.py               # Amplitude/gradient artifact detection + optional ICA
    spectral/
      tfr.py                     # Morlet wavelet time-frequency decomposition
      gamma.py                   # Band power extraction (gamma 30-100 Hz)
      onset.py                   # Sustained gamma onset detection with SNR
      recruitment.py             # Gamma recruitment timing, propagation velocity, interictal burden
      pac.py                     # Phase-amplitude coupling (Tort et al. 2010 modulation index)
      hfo.py                     # HFO detection: ripples (80-250 Hz) + fast ripples (250-500 Hz)
    connectivity/
      core.py                    # Sliding-window coherence + PLI via mne-connectivity
      roi.py                     # Channel-to-ROI aggregation
      cross_correlation.py       # Lagged gamma cross-correlation (cortex→thalamus pathways)
      directional.py             # Phase Slope Index (Nolte 2008) directional connectivity
    network/
      build.py                   # Adaptive-threshold graph construction
      metrics.py                 # Graph metrics + participation coefficient
      hubs.py                    # Hub detection: provincial vs connector (Guimera-Amaral)
    viz/
      spectrograms.py            # TFR heatmaps, gamma timecourses, onset raster
      connectivity_plots.py      # Connectivity matrices, stage progression, lag heatmaps, PSI flow
      graph_plots.py             # Circular/spring layouts, hub comparison, fingerprint, hub evolution, PAC matrix
      brain3d.py                 # 3D electrode + brain mesh (matplotlib + Plotly)
      recruitment_plots.py       # Recruitment waterfall, 3D sequence, interictal gamma, spatial gradient
      atlas_overlay.py           # Morel thalamic atlas: 3D overlay, 2D slices, contact-nucleus distances
      clinical_report.py         # 4-page clinical PDF report per patient
    stats/
      permutation.py             # Paired/unpaired permutation tests + FDR correction + Cohen's d
      bootstrap.py               # Bootstrap confidence intervals
      validation.py              # Ground truth comparison (MAE, precision, recall)
      outcome.py                 # Thalamic feature extraction + logistic regression + LOO-CV
      per_seizure.py             # Per-seizure analysis + within-patient reproducibility (ICC)
    io/
      metadata.py                # TSV table loaders (subjects, contacts, seizures, labels, outcome)
      bids_io.py                 # BIDS FIF read/write
      openneuro.py               # OpenNeuro download + BIDS parsing
  tests/                         # 109 tests (pytest)
    conftest.py                  # Shared fixtures (config, synthetic_result)
    test_config.py
    test_simulation.py
    test_preprocessing.py
    test_spectral.py
    test_connectivity.py
    test_stats.py
    test_recruitment.py
    test_cross_correlation.py
    test_directional.py
    test_pac.py
    test_hubs.py
    test_outcome.py
    test_fdr_effects.py          # FDR correction + Cohen's d (7 tests)
    test_hfo.py                  # HFO detection (5 tests)
    test_artifacts.py            # Artifact rejection (4 tests)
    test_per_seizure.py          # Per-seizure reproducibility (4 tests)
    test_atlas.py                # Atlas overlay + nucleus verification (4 tests)
  data/
    raw/                         # BIDS raw recordings (FIF)
    derivatives/                 # Processed outputs
    metadata/                    # TSV tables (subjects, contacts, seizures, labels, outcome)
    openneuro/                   # Downloaded OpenNeuro datasets
  figures/                       # All generated figures (PNG + HTML)
  results/                       # All result TSVs + clinical PDFs
```

---

## Configuration System

**`config/base.yaml`** is the single source of truth. Validated at load time by Pydantic models in `src/config.py`.

### PipelineConfig (top-level)

| Field | Type | Default | Description |
|---|---|---|---|
| `sampling_rate` | float | 1000 | Hz |
| `reference` | str | "bipolar" | "bipolar" or "car" |
| `filters.l_freq` | float | 1.0 | High-pass cutoff (Hz) |
| `filters.h_freq` | float | 250.0 | Low-pass cutoff (Hz) |
| `filters.notch_harmonics` | list | [60, 120, 180] | Line noise harmonics |
| `tfr.n_freqs_dense` | int | 60 | Frequencies in 1-120 Hz |
| `tfr.n_freqs_sparse` | int | 10 | Frequencies in 120-250 Hz |
| `gamma_onset.threshold_k` | float | 2.0 | Z-score threshold |
| `gamma_onset.min_duration_ms` | float | 300 | Sustained crossing duration |
| `gamma_onset.band` | list | [30, 100] | Gamma band (Hz) |
| `connectivity.metrics` | list | [coh, pli] | Connectivity measures |
| `connectivity.window_sec` | float | 4.0 | Sliding window duration |
| `connectivity.overlap` | float | 0.75 | Window overlap fraction |
| `network.threshold_percentile` | float | 75 | Graph edge threshold |
| `bad_channel_detection.kurtosis_threshold` | float | 5.0 | Kurtosis bad ch threshold |
| `bad_channel_detection.variance_zscore_threshold` | float | 3.0 | Variance z-score threshold |
| `recruitment.soz_roi` | str | "left_hippocampus" | SOZ region for latency reference |
| `recruitment.velocity_min_distance_mm` | float | 5.0 | Min distance for velocity calc |
| `cross_correlation.max_lag_ms` | float | 500 | Max lag for cross-correlation |
| `directional.n_fft` | int | 512 | FFT length for PSI |
| `directional.band` | list | [30, 100] | Frequency band for PSI |
| `pac.phase_band` | list | [4, 8] | Phase extraction band (theta) |
| `pac.amp_band` | list | [30, 100] | Amplitude extraction band (gamma) |
| `pac.n_bins` | int | 18 | Phase bins for Tort method |
| `hub_detection.threshold_percentile` | float | 75 | Hub score threshold |
| `hub_detection.weight_strength` | float | 0.4 | Strength weight in composite score |
| `hub_detection.connector_threshold` | float | 0.3 | Participation coef threshold for connector vs provincial |
| `artifacts.amplitude_threshold_uv` | float | 1000.0 | Reject segments > this amplitude (uV) |
| `artifacts.gradient_threshold_uv` | float | 200.0 | Reject segments with gradient > this |
| `artifacts.use_ica` | bool | false | Optional ICA-based artifact removal |
| `hfo.ripple_band` | list | [80, 250] | Ripple detection band (Hz) |
| `hfo.fast_ripple_band` | list | [250, 500] | Fast ripple detection band (Hz) |
| `hfo.threshold_sd` | float | 3.0 | RMS amplitude threshold (SDs above mean) |
| `hfo.min_duration_ms` | float | 20.0 | Minimum HFO event duration |
| `hfo.min_cycles` | int | 4 | Minimum oscillation cycles |

### Nested Models

```
PipelineConfig
  +-- FilterConfig (l_freq, h_freq, line_freq, notch_harmonics)
  +-- TimeWindows (baseline, preictal, onset, propagation, termination_before_end)
  +-- FrequencyBands (delta, theta, alpha, beta, low_gamma, high_gamma, ripple)
  +-- TFRConfig (freqs_dense_range, freqs_sparse_range, n_freqs_dense, n_freqs_sparse, method)
  +-- GammaOnsetConfig (threshold_k, min_duration_ms, band)
  +-- ConnectivityConfig (metrics, window_sec, overlap)
  +-- NetworkConfig (threshold_percentile, metrics)
  +-- BadChannelConfig (flatline_threshold, kurtosis_threshold, line_noise_ratio_threshold, variance_zscore_threshold)
  +-- RecruitmentConfig (soz_roi, min_onset_snr, velocity_min_distance_mm, interictal_buffer_sec)
  +-- CrossCorrelationConfig (max_lag_ms, min_correlation)
  +-- DirectionalConfig (method, n_fft, band)
  +-- PACConfig (phase_band, amp_band, method, n_bins)
  +-- HubConfig (threshold_percentile, weight_strength, weight_betweenness, weight_participation, connector_threshold)
  +-- ArtifactConfig (amplitude_threshold_uv, gradient_threshold_uv, window_sec, overlap, min_clean_duration_sec, use_ica, ica_n_components, ica_max_iter)
  +-- HFOConfig (ripple_band, fast_ripple_band, min_duration_ms, max_duration_ms, min_cycles, threshold_sd, merge_gap_ms, min_peak_amplitude_sd)
  +-- PathsConfig (bids_root, derivatives, metadata, figures, results)
```

---

## Module Reference

### 1. Simulation — `src/simulation/synthetic.py`

Generates realistic multi-electrode SEEG with seizure dynamics.

**Key Types:**

```python
@dataclass
class SyntheticPatientSpec:
    patient_id: str
    sfreq: float = 1000.0
    n_seizures: int = 3
    recording_duration: float = 300.0
    soz_region: str = "left_hippocampus"
    engel_class: str = "II"
    # ... age, sex, epilepsy_type, lesion_type, etc.

@dataclass
class GroundTruth:
    seizure_onsets: dict[str, float]           # seizure_id -> onset_time
    seizure_durations: dict[str, float]        # seizure_id -> duration
    channel_onset_times: dict[str, dict[str, float]]  # seizure_id -> {ch: time}
    soz_channels: list[str]
    thalamic_delays: dict[str, float]          # nucleus -> delay_ms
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
```

**Key Functions:**

| Function | Purpose |
|---|---|
| `generate_synthetic_patient(spec, rng_seed) -> SyntheticResult` | Main generator. Creates raw SEEG + all metadata |
| `write_metadata(result, metadata_dir)` | Write 5 TSV tables |
| `_generate_seizure_pattern(t, onset, dur, sfreq, rng, pattern)` | 3-phase seizure: LVFA -> evolving discharge -> termination |
| `_generate_thalamic_seizure(cortical, t, onset, dur, sfreq, rng, nucleus, delay)` | Nucleus-specific thalamic coupling |
| `_generate_theta_gamma_coupling(t, onset, dur, ...)` | Phase-amplitude coupling |
| `_generate_pink_noise(n_samples, rng)` | 1/f background noise |

**Electrode Layout:**
- 6 cortical shafts: LA (amygdala), LH (hippocampus), LT (temporal), LF (frontal), LI (insula), LP (parietal) — 5 contacts each
- 4 thalamic shafts: ANT, PuM, CM, MD — 3 contacts each
- Total: 42 channels -> 31 bipolar pairs after re-referencing

**Seizure Generation:**
- Phase 1 (0-20%): Low-voltage fast activity (40/70/90 Hz gamma)
- Phase 2 (20-80%): Evolving rhythmic discharge (8->28 Hz chirp + gamma riding)
- Phase 3 (80-100%): Termination burst (2 Hz slow wave + decay)

**Thalamic Nucleus Profiles:**

| Nucleus | Onset Pattern | Peak Coupling | Termination |
|---|---|---|---|
| ANT | Strong theta + theta-gamma nesting | 0.9x -> 1.4x | 0.2x |
| PuM | Gamma onset | 0.9x -> 1.4x | Strong delta |
| CM | Early gamma | 0.9x -> 1.4x | Prominent delta |
| MD | Moderate coupling + theta-gamma | 0.9x -> 1.4x | Moderate |

---

### 2. Preprocessing — `src/preprocessing/`

**`pipeline.py`**

```python
@dataclass
class PreprocResult:
    raw: mne.io.Raw
    bad_channel_report: BadChannelReport
    reference_type: str
    filters_applied: dict
    channels_dropped: list[str]
```

| Function | Signature |
|---|---|
| `preprocess(raw, contacts, config) -> PreprocResult` | Full pipeline: bad ch -> notch -> bandpass -> bipolar |
| `_get_bipolar_pairs(contacts, ch_names) -> (anodes, cathodes, names)` | Build adjacent-contact bipolar montage |

**Pipeline Steps:**
1. Mark bad channels from `contacts.tsv` `is_bad` column
2. Auto-detect bad channels (skipped if BIDS bads already exist)
3. Notch filter at 60/120/180 Hz (skips harmonics above Nyquist)
4. Bandpass 1-249 Hz (capped at Nyquist - 1)
5. Drop all bad channels
6. Bipolar re-reference (adjacent contacts per shaft)

**`bad_channels.py`** — 4-criteria detection:

| Criterion | Threshold | Catches |
|---|---|---|
| Flatline | std < 1e-7 | Dead channels |
| Kurtosis | \|kurt\| > 5.0 | Spiky/artifact channels |
| Line noise ratio | 60Hz power / broadband > 4.0 | Excessive line noise |
| Variance z-score | \|z\| > 3.0 | Statistical outliers |

---

### 3. Spectral Analysis — `src/spectral/`

**`tfr.py`**

```python
@dataclass
class TFRResult:
    power: np.ndarray      # (n_channels, n_freqs, n_times)
    freqs: np.ndarray      # (n_freqs,) — 69 frequencies
    times: np.ndarray      # (n_times,)
    ch_names: list[str]
    sfreq: float
    baseline_applied: bool
```

| Function | Purpose |
|---|---|
| `compute_tfr(raw, tmin, tmax, config, baseline_window) -> TFRResult` | Morlet wavelet TFR with optional z-score baseline |

**Frequency Sampling:** 60 frequencies log-spaced in 1-120 Hz + 10 in 120-250 Hz = 69 total.

**`gamma.py`**

| Function | Returns |
|---|---|
| `extract_band_power(tfr, band) -> ndarray` | Mean power in band, shape (n_ch, n_times) |
| `compute_gamma_timecourse(tfr, config) -> ndarray` | Gamma (30-100 Hz) power, shape (n_ch, n_times) |
| `compute_all_band_timecourses(tfr, config) -> dict` | All bands: name -> (n_ch, n_times) |

**`onset.py`**

```python
@dataclass
class OnsetResult:
    channel: str
    onset_time: float | None
    onset_confidence: float
    snr: float
    peak_gamma: float
    sustained: bool
```

| Function | Purpose |
|---|---|
| `detect_gamma_onset(gamma, times, ch, baseline_window, config) -> OnsetResult` | Single-channel onset detection |
| `detect_all_onsets(tfr, baseline_window, config) -> pd.DataFrame` | All channels, returns DataFrame |

**Algorithm:**
1. Compute baseline mean (mu) and std (sigma)
2. Threshold = mu + k * sigma (k=2.0)
3. Smooth gamma power with 200ms Hanning window
4. Find first sustained crossing >= 300ms
5. Require SNR >= 2.0 (peak_gamma / baseline_mean)
6. Record onset_time, onset_confidence, snr, peak_gamma

**`recruitment.py`** — Gamma recruitment timing maps

```python
@dataclass
class RecruitmentResult:
    onset_order: pd.DataFrame          # channel, roi, tissue_type, onset_time, rank, latency_from_soz
    earliest_cortical: str | None
    earliest_thalamic: str | None
    soz_median_onset: float
    thalamic_onset_by_nucleus: dict[str, float]
    cortical_onset_by_region: dict[str, float]
    recruitment_sequence: list[str]     # ordered ROI names
```

| Function | Purpose |
|---|---|
| `compute_recruitment_map(onsets_df, roi_mapping, contacts, seizure_onset, config)` | Rank channels by onset time, compute SOZ-relative latencies |
| `compute_propagation_velocity(recruitment, contacts)` | Euclidean distance / time difference between channel pairs |
| `compute_interictal_gamma_burden(gamma, times, ch_names, seizure_windows, roi_mapping, config)` | Mean/max gamma + burst rate during interictal segments |

**`pac.py`** — Phase-amplitude coupling (Tort et al. 2010)

```python
@dataclass
class PACResult:
    mi_matrix: np.ndarray       # (n_channels, n_channels) modulation index
    ch_names: list[str]
    phase_band: tuple[float, float]
    amp_band: tuple[float, float]
    method: str
```

| Function | Purpose |
|---|---|
| `compute_pac(raw, tmin, tmax, phase_band, amp_band, method, n_bins, config)` | Channel-pair PAC via Hilbert + phase binning + KL divergence |
| `compute_pac_dynamic(raw, tmin, tmax, ...)` | Sliding-window PAC |
| `aggregate_pac_to_roi(pac, roi_mapping)` | Average MI across channel pairs within ROI pairs |

**PAC Algorithm:**
1. Bandpass filter each channel for phase_band (theta) and amp_band (gamma)
2. Hilbert transform to extract instantaneous phase and amplitude
3. Bin amplitude by phase (18 bins, 20° each)
4. Compute KL divergence from uniform distribution
5. Normalize by log(n_bins) to get MI in [0, 1]

---

### 4. Connectivity — `src/connectivity/`

**`core.py`**

```python
@dataclass
class ConnectivityResult:
    adjacency: np.ndarray   # (n_windows, n_channels, n_channels, n_bands)
    times: np.ndarray       # (n_windows,) window centers
    bands: list[str]        # 7 frequency bands
    ch_names: list[str]
    metric: str             # "coh" or "pli"
```

| Function | Purpose |
|---|---|
| `compute_connectivity(raw, tmin, tmax, config, metric) -> ConnectivityResult` | Sliding-window connectivity |
| `_compute_single_window(data, sfreq, bands, metric) -> ndarray` | One window via mne-connectivity |

**Implementation Details:**
- Uses `mne_connectivity.spectral_connectivity_time`
- Valid metrics: `coh`, `plv`, `ciplv`, `pli`, `wpli` (NOT `imcoh`)
- Returns lower-triangle only from mne-connectivity; symmetrized with `np.maximum(mat, mat.T)`
- 4s windows, 75% overlap -> ~54 windows for 300s recording

**`roi.py`**

```python
@dataclass
class ROIConnectivityResult:
    adjacency: np.ndarray   # (n_windows, n_rois, n_rois, n_bands)
    roi_names: list[str]    # ~10 ROIs
    times: np.ndarray
    bands: list[str]
    metric: str
```

| Function | Purpose |
|---|---|
| `aggregate_to_roi(conn, roi_mapping) -> ROIConnectivityResult` | Average channel-pairs -> ROI-pairs |

**`cross_correlation.py`** — Lagged gamma cross-correlation

```python
@dataclass
class LaggedCorrelationResult:
    correlations: pd.DataFrame       # cortical_ch, thalamic_ch, thalamic_nucleus, max_corr, optimal_lag_ms, lag_direction
    cortical_ranking: pd.DataFrame   # cortical_ch, cortical_region, mean_corr_to_thalamus, mean_lag_ms, rank
    thalamic_summary: pd.DataFrame   # nucleus, best_cortical_ch, best_cortical_region, max_corr, lag_ms
```

| Function | Purpose |
|---|---|
| `compute_lagged_cross_correlation(gamma_power, times, ch_names, roi_mapping, max_lag_ms, sfreq)` | Normalized cross-correlation for each (cortical, thalamic) pair, find peak and optimal lag |

**Convention:** Positive lag = cortex leads thalamus; negative = thalamus leads.

**`directional.py`** — Phase Slope Index (Nolte et al. 2008)

```python
@dataclass
class DirectionalConnectivityResult:
    psi_matrix: np.ndarray      # (n_rois, n_rois) — signed PSI values
    roi_names: list[str]
    band: tuple[float, float]
    net_direction: pd.DataFrame  # source_roi, target_roi, psi_value, abs_psi, direction
```

| Function | Purpose |
|---|---|
| `compute_psi(raw, tmin, tmax, roi_mapping, band, n_fft)` | Welch CSD → phase slope → ROI-level PSI |
| `compute_psi_dynamic(raw, tmin, tmax, roi_mapping, ...)` | Sliding-window PSI for stage-wise direction changes |

**PSI Properties:** Antisymmetric (PSI[i,j] ≈ -PSI[j,i]), positive = i leads j, zero diagonal.

---

### 5. Network — `src/network/`

**`build.py`**

| Function | Purpose |
|---|---|
| `build_graph(roi_conn, window_idx, band, config, roi_metadata) -> nx.Graph` | Single time-window graph |
| `build_dynamic_graphs(roi_conn, band, config, roi_metadata) -> list[nx.Graph]` | All windows |

**Adaptive Thresholding:**
1. Compute global threshold at configured percentile (75th)
2. For each node, if fewer than 2 edges -> lower threshold to 60% of global for thalamo-cortical edges
3. Guarantee minimum connectivity for thalamic nodes (prevents isolation)

**`metrics.py`**

```python
@dataclass
class GraphMetrics:
    node_strength: dict[str, float]
    betweenness: dict[str, float]
    eigenvector: dict[str, float]
    clustering: dict[str, float]
    participation_coef: dict[str, float]
    modularity: float
    communities: list[set[str]]
```

| Function | Purpose |
|---|---|
| `compute_metrics(G) -> GraphMetrics` | All metrics for one graph |
| `compute_dynamic_metrics(graphs, times) -> pd.DataFrame` | Long-form DataFrame over time |
| `_participation_coefficient(G, communities) -> dict` | P_i = 1 - sum(k_im/k_i)^2 |

**Participation Coefficient:** Measures how evenly a node's connections are distributed across communities. High P = hub connecting multiple communities. Computed manually (no bctpy dependency).

**`hubs.py`** — Hub detection and classification (Guimera-Amaral framework)

```python
@dataclass
class HubResult:
    hub_scores: dict[str, float]
    hub_classification: dict[str, str]   # "connector_hub", "provincial_hub", or "non_hub"
    provincial_hubs: list[str]
    connector_hubs: list[str]
    global_hub_score: dict[str, float]   # normalized to [0, 1]
```

| Function | Purpose |
|---|---|
| `detect_hubs(G, metrics, config)` | Composite score (0.4×strength + 0.3×betweenness + 0.3×participation), classify above 75th percentile |
| `compute_dynamic_hubs(graphs, times, config)` | Per-window hub detection → DataFrame (time, roi, hub_score, classification, is_hub) |
| `compare_interictal_ictal_hubs(interictal_df, ictal_df)` | Identify emergent hubs (non-hub interictally → hub ictally) |

**Hub Classification:**
- **Connector hub**: High composite score + participation coefficient > 0.3 (bridges communities)
- **Provincial hub**: High composite score + participation coefficient ≤ 0.3 (dominant within community)

---

### 6. Statistics — `src/stats/`

**`permutation.py`**

```python
@dataclass
class PermutationResult:
    observed_stat: float
    null_distribution: np.ndarray
    p_value: float
    n_permutations: int
    significant: bool           # p < 0.05
    effect_size: float | None   # Cohen's d
    fdr_significant: bool | None
    p_value_corrected: float | None
```

| Function | Purpose |
|---|---|
| `permutation_test_paired(a, b, n_perms, stat_func, seed)` | Paired test (sign-flipping) + Cohen's d |
| `permutation_test_stages(df, roi, metric, stage_a, stage_b, n_perms, onset, end)` | Stage comparison (unpaired) + Cohen's d |
| `cohens_d(group1, group2) -> float` | Pooled-SD effect size |
| `apply_fdr_correction(p_values, alpha) -> (rejected, corrected)` | Benjamini-Hochberg FDR |
| `apply_fdr_to_results(results, alpha) -> list[PermutationResult]` | Batch FDR on result list |

**Stage Assignment:** Seizure-relative timing:
- **pre-onset**: before seizure onset
- **onset**: 0-20% of seizure duration
- **propagation**: 20-80%
- **termination**: 80-100%

**`bootstrap.py`**

```python
@dataclass
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_bootstrap: int
    bootstrap_distribution: np.ndarray
```

| Function | Purpose |
|---|---|
| `bootstrap_ci(data, stat_func, n_bootstrap, confidence, seed)` | Generic bootstrap CI |
| `bootstrap_onset_latency(onsets_df, roi_mapping, soz_roi, n_bootstrap) -> dict` | Per-nucleus onset latency CIs |
| `bootstrap_metric_by_stage(df, roi, metric, n_stages, n_bootstrap) -> list[BootstrapCI]` | Metric CI at each stage |

**`validation.py`**

```python
@dataclass
class ValidationResult:
    mae: float
    median_ae: float
    precision: float
    recall: float
    n_detected: int
    n_true: int
    per_channel_errors: dict[str, float]
```

| Function | Purpose |
|---|---|
| `validate_onsets(detected_df, ground_truth, seizure_id, tolerance_sec)` | Compare detected vs true onsets |

**`outcome.py`** — Thalamic feature extraction + outcome prediction

```python
@dataclass
class ThalamicFeatures:
    patient_id: str
    features: dict[str, float]    # 9 features
    engel_class: str
    ilae_class: str

@dataclass
class OutcomeModelResult:
    feature_matrix: pd.DataFrame        # patients × features
    outcome_vector: pd.Series           # Engel class per patient
    coefficients: dict[str, float] | None
    odds_ratios: dict[str, float] | None
    auc_roc: float | None
    feature_importance: pd.DataFrame    # feature, importance, p_value
    loo_auc: float | None               # Leave-one-out cross-validated AUC
    loo_predictions: np.ndarray | None  # LOO predicted probabilities
    cv_scores: list[float] | None       # Per-fold AUC scores
```

| Function | Purpose |
|---|---|
| `extract_thalamic_features(patient_id, onsets_df, metrics_df, roi_conn, recruitment, roi_mapping, seizure_onset, seizure_end, engel_class, ilae_class)` | 9 features: onset latencies, stage-specific network metrics, thalamo-cortical connectivity, detection count, recruitment span |
| `build_outcome_model(features_list, outcome_binary)` | Logistic regression (sklearn) with LOO-CV, or Mann-Whitney fallback (scipy) |
| `compute_spatial_thalamic_gradient(contacts_df, onsets_df, gamma_power, times, ch_names)` | Per-nucleus Spearman: shaft_position vs onset_latency / peak_gamma |

**9 Thalamic Features:**
1. `mean_thal_onset_latency` — Mean thalamic onset latency relative to SOZ
2. `earliest_thal_onset_latency` — Earliest thalamic onset relative to SOZ
3. `mean_thal_strength_onset` — Mean thalamic node strength during onset stage
4. `mean_thal_strength_prop` — Mean thalamic node strength during propagation
5. `max_thal_betweenness` — Max thalamic betweenness during propagation
6. `mean_thal_participation` — Mean thalamic participation coefficient during propagation
7. `thal_cortex_conn_onset` — Mean thalamo-cortical connectivity at onset
8. `n_thal_detected` — Number of thalamic nuclei with sustained gamma onset
9. `thal_recruitment_span` — Time span between earliest and latest thalamic onset

**`per_seizure.py`** — Per-seizure analysis + within-patient reproducibility

```python
@dataclass
class SeizureResult:
    seizure_idx: int
    onset_time: float
    end_time: float
    onsets_df: pd.DataFrame
    recruitment_sequence: list[str]
    thalamic_onset_latencies: dict[str, float]
    mean_connectivity: dict[str, float]
    hub_nuclei: list[str]

@dataclass
class ReproducibilityResult:
    n_seizures: int
    seizure_results: list[SeizureResult]
    onset_consistency: dict[str, float]       # per-channel onset time CV
    recruitment_order_correlation: float       # mean pairwise Spearman
    thalamic_latency_icc: float              # ICC(1,1)
    hub_consistency: float                    # fraction of seizures with same hub nuclei
    summary: dict[str, float]
```

| Function | Purpose |
|---|---|
| `analyze_single_seizure(raw, seizure, config, roi_mapping)` | Full analysis of one seizure event |
| `compute_reproducibility(seizure_results)` | Cross-seizure ICC, Spearman correlations, hub consistency |
| `_compute_icc(ratings)` | ICC(1,1) one-way random effects ANOVA |

---

### 6b. Preprocessing — `src/preprocessing/artifacts.py`

```python
@dataclass
class ArtifactResult:
    clean_raw: mne.io.Raw
    artifact_annotations: mne.Annotations
    n_artifacts: int
    artifact_ratio: float
    clean_segments: list[tuple[float, float]]
    ica_components_removed: list[int]
    report: dict
```

| Function | Purpose |
|---|---|
| `detect_artifacts(raw, config) -> ArtifactResult` | Amplitude + gradient thresholding, optional ICA |
| `get_clean_epochs(raw, artifact_annotations, min_duration)` | Returns clean (tmin, tmax) segments |

### 6c. HFO Detection — `src/spectral/hfo.py`

```python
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
    rates: pd.DataFrame          # per-channel events/minute with ROI
    co_occurrence: pd.DataFrame  # temporal co-occurrence between channel pairs
    soz_enrichment: dict         # Mann-Whitney SOZ vs non-SOZ comparison
```

| Function | Purpose |
|---|---|
| `detect_hfos(raw, config, roi_mapping) -> HFOResult` | RMS-based detection: bandpass → RMS envelope → threshold → filter |
| `compute_hfo_rates(events, raw, roi_mapping)` | Events per minute per channel |
| `compute_hfo_cooccurrence(events, max_delay_ms)` | Temporal co-occurrence within delay window |
| `compute_soz_enrichment(rates, soz_channels)` | Mann-Whitney U test SOZ vs non-SOZ |

---

### 7. Visualization — `src/viz/`

**30+ figures per patient run:**

| Figure | Module | Format | Description |
|---|---|---|---|
| `P01_spectrogram_SOZ.png` | spectrograms | PNG | SOZ channel time-frequency heatmap |
| `P01_multi_spectrogram.html` | spectrograms | HTML | Interactive multi-channel TFR |
| `P01_gamma_timecourses.png` | spectrograms | PNG | Gamma power vs time per ROI (mean +/- SEM) |
| `P01_onset_latencies.png` | spectrograms | PNG | Strip plot of thalamic onset timing |
| `P01_onset_raster.png` | spectrograms | PNG | All channels onset raster with stage shading |
| `P01_connectivity_all_bands.png` | connectivity_plots | PNG | 7-band connectivity matrix grid |
| `P01_connectivity_low_gamma.png` | connectivity_plots | PNG | Low-gamma matrix |
| `P01_connectivity_high_gamma.png` | connectivity_plots | PNG | High-gamma matrix |
| `P01_connectivity_progression.png` | connectivity_plots | PNG | 4-stage + difference matrices |
| `P01_connectivity_evolution_ANT.html` | connectivity_plots | HTML | ANT connectivity over time |
| `P01_cortical_thalamic_ranking.png` | connectivity_plots | PNG | Horizontal bars ranked by mean corr to thalamus |
| `P01_lag_heatmap.png` | connectivity_plots | PNG | Cortical channels × thalamic nuclei, color=corr, annotated lags |
| `P01_psi_flow.png` | connectivity_plots | PNG | Circular directed graph with arrow thickness ∝ \|PSI\| |
| `P01_network_circular.png` | graph_plots | PNG | Circular network layout |
| `P01_network_spring.png` | graph_plots | PNG | Force-directed network layout |
| `P01_strength_evolution.html` | graph_plots | HTML | Node strength over time |
| `P01_participation_evolution.html` | graph_plots | HTML | Participation coef over time |
| `P01_hub_comparison.png` | graph_plots | PNG | Thalamic nuclei bar chart by stage |
| `P01_thalamic_fingerprint.png` | graph_plots | PNG | Radar chart (5-axis fingerprint per nucleus) |
| `P01_hub_evolution.html` | graph_plots | HTML | Hub scores over time for thalamic nuclei |
| `P01_pac_matrix.png` | graph_plots | PNG | ROI-level PAC heatmap |
| `P01_electrodes_3d.png` | brain3d | PNG | Static 3D electrode plot |
| `P01_electrodes_interactive.html` | brain3d | HTML | Interactive 3D with brain mesh + hover |
| `P01_propagation_3d.html` | brain3d | HTML | 3D colored by onset latency |
| `P01_recruitment_waterfall.png` | recruitment_plots | PNG | Horizontal bars sorted by onset rank, color by tissue type |
| `P01_recruitment_3d.html` | recruitment_plots | HTML | 3D electrodes colored by onset rank (inferno) |
| `P01_interictal_gamma_3d.html` | recruitment_plots | HTML | 3D electrodes colored by interictal gamma burden |
| `P01_thalamic_gradient.png` | recruitment_plots | PNG | 4-panel scatter: shaft position vs onset/gamma per nucleus |

**Atlas & Clinical Report Figures:**

| Figure | Module | Format | Description |
|---|---|---|---|
| `P01_atlas_3d.html` | atlas_overlay | HTML | 3D Morel atlas overlay with semi-transparent nucleus ellipsoids |
| `P01_atlas_slices.png` | atlas_overlay | PNG | 3-panel (axial, coronal, sagittal) 2D atlas slices |
| `P01_clinical_report.pdf` | clinical_report | PDF | 4-page clinical summary: demographics, connectivity matrices, network metrics, thalamic features |

**3D Brain Visualization (brain3d.py):**
- fsaverage BEM inner_skull surface (10,242 vertices, 20,480 faces)
- Translucent brain mesh (opacity=0.12, color=#8899aa)
- Thalamus ellipsoid approximation (center=(-5,-16,7), radii=(8,14,5), opacity=0.15)
- Rich hover text: contact name, region, tissue type, nucleus, shaft, MNI coords, metric value
- Electrode markers sized 9-10, white edge lines

**Atlas Overlay (`atlas_overlay.py`):**

| Function | Purpose |
|---|---|
| `plot_atlas_overlay(contacts, onsets_df, roi_mapping)` | 3D Plotly with semi-transparent ellipsoid nucleus meshes (ANT, MD, PuM, CM) |
| `plot_atlas_2d_slices(contacts, onsets_df)` | 3-panel matplotlib (axial, coronal, sagittal) with nucleus boundaries |
| `compute_contact_nucleus_distances(contacts)` | Euclidean distance from each contact to all nucleus centroids |
| `verify_nucleus_assignment(contacts)` | Compare labeled nucleus vs closest nucleus by distance |

Uses approximate MNI centroids for thalamic nuclei (Morel atlas cannot be redistributed).

**Clinical Report (`clinical_report.py`):**

| Function | Purpose |
|---|---|
| `generate_clinical_report(data, output_path, figure_dir)` | 4-page PDF: demographics table, connectivity matrices, network metrics timeline, thalamic features summary |

**Streamlit Dashboard (`dashboard.py`):**

7-section interactive explorer: Overview, Spectral Analysis, Connectivity, Recruitment, PAC/Hubs, Thalamic Features, Group Analysis. Auto-discovers patients from `results/` directory, embeds PNGs and interactive Plotly HTMLs.

---

### 8. I/O — `src/io/`

**`metadata.py`** — TSV table loaders:

| Function | Returns |
|---|---|
| `load_subjects(config)` | subjects.tsv DataFrame |
| `load_contacts(config, patient_id)` | contacts.tsv (with optional filter) |
| `load_seizures(config, patient_id)` | seizures.tsv |
| `load_labels(config, patient_id, seizure_id)` | labels.tsv |
| `load_outcome(config, patient_id)` | outcome.tsv |
| `get_soz_channels(patient_id, seizure_id, config)` | SOZ channel list |
| `get_thalamic_channels(patient_id, config, nucleus)` | Thalamic contact list |
| `get_roi_mapping(patient_id, config)` | ROI -> channel list dict |

**`openneuro.py`** — OpenNeuro BIDS loader:

| Function | Purpose |
|---|---|
| `download_dataset(output_dir, dataset_id, subjects)` | Download via openneuro-py |
| `list_subjects(bids_root)` | List sub-* directories |
| `list_runs(bids_root, subject, session)` | List .edf/.vhdr/.fif run files |
| `load_channels_tsv(bids_root, subject, session, run)` | BIDS channels metadata |
| `load_electrodes_tsv(bids_root, subject, session)` | BIDS electrode coordinates |
| `load_raw(ieeg_path, channels_tsv, preload)` | Load raw iEEG (EDF/BrainVision/FIF) |
| `build_contacts_from_bids(electrodes_tsv, channels_tsv, patient_id, roi_map)` | Build pipeline contacts table |

---

## Metadata Tables

All analysis is driven by 5 TSV tables in `data/metadata/`:

### subjects.tsv

| Column | Type | Example |
|---|---|---|
| patient_id | str | P01 |
| age | int | 32 |
| sex | str | F |
| epilepsy_type | str | left_mesial_temporal |
| implant_side | str | L |

### contacts.tsv

| Column | Type | Example |
|---|---|---|
| patient_id | str | P01 |
| contact | str | ANT1 |
| shaft_id | str | ANT |
| hemisphere | str | L |
| x, y, z | float | -4.2, -14.8, 8.1 |
| anatomical_region | str | thalamus_ANT |
| thalamic_nucleus | str | ANT |
| tissue_type | str | thalamus |
| is_bad | bool | False |

### seizures.tsv

| Column | Type | Example |
|---|---|---|
| patient_id | str | P01 |
| seizure_id | str | sz_001 |
| onset_time | float | 45.2 |
| duration | float | 28.5 |
| raw_path | str | data/raw/P01_seizure_raw.fif |

### labels.tsv

| Column | Type | Example |
|---|---|---|
| patient_id | str | P01 |
| seizure_id | str | sz_001 |
| contact | str | LH1 |
| SOZ_flag | bool | True |
| label | str | SOZ_onset |

### outcome.tsv

| Column | Type | Example |
|---|---|---|
| patient_id | str | P01 |
| engel_class | str | II |
| dbs_target | str | ANT |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| 1 Hz high-pass (not 0.5 Hz) | Spectral stability in short windows |
| Bipolar re-referencing | Removes global noise, emphasizes local activity |
| Dense + sparse TFR frequencies | Full gamma resolution without wasting compute on ripple band |
| Sustained 300ms onset criterion | Prevents false positives from transient bursts |
| SNR >= 2.0 onset gate | Requires meaningful signal above baseline |
| Coherence (not imcoh) | `imcoh` not valid in mne-connectivity; `coh` captures magnitude |
| Symmetrize connectivity | mne-connectivity returns lower-triangle only |
| Adaptive graph thresholding | Prevents thalamic node isolation (weaker coupling) |
| Min 2 edges per node | Guarantees all ROIs participate in network |
| 60% threshold for thalamo-cortical | Compensates for inherently weaker subcortical connectivity |
| Skip auto bad-ch when BIDS bads exist | Clinician curation is more reliable for real data |
| Contact-specific amplitude variation | Required for bipolar re-referencing to not cancel signals |
| Phase offset (not time delay) for coupling | Time delay causes frequency-dependent cancellation in coherence |
| Tort MI for PAC | Robust KL-divergence method, normalized to [0,1], widely used |
| Composite hub score (0.4/0.3/0.3) | Balances local importance (strength) with global bridging (betweenness + participation) |
| PSI for directional connectivity | Robust to volume conduction, antisymmetric, interpretable sign |
| Logistic regression with fallback | sklearn for full model; scipy Mann-Whitney for small cohorts without sklearn |

---

## Running the Pipeline

### Synthetic Data (Single Patient)
```bash
python scripts/run_full_pipeline.py --patient P01
```

### Real Data (OpenNeuro ds004100)
```bash
python scripts/run_real_data.py \
  --bids-root data/openneuro/ds004100 \
  --subject sub-HUP116 \
  --session ses-presurgery
```
Seizure timing auto-extracted from BIDS events.tsv (`sz onset`/`sz offset`).

### Group Analysis (5 Synthetic Patients)
```bash
python scripts/run_group_analysis.py
```

### Tests
```bash
pytest tests/ -v   # 109/109 passing
```

---

## Dependencies

**Core:** mne, mne-connectivity, numpy, scipy, pandas, pydantic, PyYAML, networkx
**Viz:** matplotlib, seaborn, plotly, nibabel (FreeSurfer surfaces)
**ML:** scikit-learn (optional, for logistic regression + LOO-CV; falls back to scipy Mann-Whitney)
**Dashboard:** streamlit
**Real Data:** openneuro-py
**Dev:** pytest, pytest-cov

---

## Pipeline Results (Synthetic P01)

- 31 bipolar channels from 42 contacts (11 dropped: 1 bad + bipolar pairing)
- TFR: 31 ch x 69 freq x 57,870 time points
- 31/31 channels with sustained gamma onset
- 54 connectivity windows, 7 bands, coherence metric
- 10 ROI network nodes
- **12/16 permutation tests significant** (all node_strength p<0.002, all pre-onset participation p<0.001) with FDR correction + Cohen's d effect sizes
- **109/109 tests passing**
- 30+ figures generated including recruitment waterfall, cortical-thalamic ranking, lag heatmap, PSI flow, PAC matrix, hub evolution, thalamic gradient, atlas overlay, clinical PDF
