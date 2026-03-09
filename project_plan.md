0. Tech stack at a glance
Core: Python, MNE‑Python (iEEG support), numpy/scipy, pandas.

BIDS‑iEEG: mne-bids + BIDS spec for intracranial EEG.

Graphs: networkx, optionally bctpy later.

3D & viz: MNE 3D (mne.viz with PyVista), Plotly for interactive spectrograms / connectivity, Matplotlib/Seaborn for static paper figures.
​

Simulation:

Level 1: custom SEEG‑like synthetic signals.

Level 2: neural‑mass simulators like neurolib (thalamocortical models) and/or The Virtual Brain (Epileptor / Virtual Epileptic Patient).

1. Data layout and BIDS‑iEEG
1.1 Folder structure (BIDS + analysis)
text
thalamus_epilepsy_project/
  data/
    raw/                # BIDS-iEEG dataset
      sub-*/ses-*/ieeg/ # EDF/BrainVision, channels.tsv, electrodes.tsv, events.tsv
    derivatives/
      preproc/
      spectral/
      connectivity/
      networks/
      sim/
    metadata/
      contacts.tsv
      seizures.tsv
      labels.tsv
      outcome.tsv
  src/
    io/
    preprocessing/
    spectral/
    connectivity/
    network/
    viz/
    simulation/
    utils/
  config/
    base.yaml
    local.yaml
  notebooks/
    exploration/
  figures/
  results/
  scripts/
  tests/
Raw data strictly BIDS‑iEEG: sub-XX_ses-preop_task-rest_run-01_ieeg.edf + channels.tsv, electrodes.tsv, events.tsv.

Derivatives store preprocessed FIF, TFR results, adjacency matrices, graphs, and simulated data with BIDS‑derivatives‑style naming.
​

2. Metadata model (drives everything)
Use small TSV/CSV tables that augment BIDS:

2.1 contacts.tsv (per subject or global)
patient_id

contact (e.g. ANT1, PuM4, LA1)

shaft_id (e.g. ANT, PuM, LA)

hemisphere (L/R)

x, y, z (coords from BIDS electrodes.tsv)

anatomical_region (hippocampus, temporal_pole, insula, etc.)

thalamic_nucleus (ANT, PuM, CM, MD, n/a)

tissue_type (cortex, white_matter, thalamus, hippocampus, etc.)

is_bad (bool)

2.2 seizures.tsv
patient_id

seizure_id

bids_path (relative path to the BIDS iEEG file)

onset_time, end_time (sec from recording start)

clinical_type (focal_aware, FIAS, FBTCS, etc.)

SOZ_region (e.g. right_mesial_temporal)

sleep_state (wake, N2, N3, REM, unknown)

2.3 labels.tsv (contact × seizure)
patient_id

seizure_id

contact

role ∈ {SOZ_onset, early_propagation, late_propagation, thalamus, other}

SOZ_flag (true/false)

include_in_analysis (true/false)

2.4 outcome.tsv (optional but powerful)
patient_id

surgery_type (resection, LITT, no_surgery)

Engel_class / ILAE_class

DBS_target (ANT, CM, PuM, none)

DBS_response (responder/nonresponder)

All analysis code should query these tables, never hard‑code channel names or times.

3. IO and configuration layer
3.1 Config (YAML)
config/base.yaml:

Sampling, filters: l_freq, h_freq, line_freq, notch_harmonics.

Time windows: baseline, preictal, onset, propagation, termination.

Frequencies: band edges for delta, theta, alpha, beta, low‑gamma, high‑gamma, ripple.

Threshold params for gamma onset.

Connectivity settings: window length, overlap, metrics.

Paths: BIDS root, derivatives root, figures root.

3.2 IO utilities
io/bids_io.py:

get_recording_spec(patient_id, seizure_id) → returns dataclass with:

BIDS path, onset/end times, sampling, etc., resolved from BIDS + seizures.tsv.

Uses mne_bids to load raw (mne_bids.read_raw_bids).

io/metadata.py:

Functions to pull per‑seizure contact lists, SOZ channels, thalamic ROIs, etc., from contacts.tsv + labels.tsv.

4. Preprocessing pipeline
4.1 Steps (config‑driven)
In preprocessing/pipeline.py:

Load raw with mne-bids.

Set bad channels from contacts.tsv and BIDS channels.tsv.

Apply notch filter at line_freq * [1,2,3].

Band‑pass l_freq–h_freq (e.g. 0.5–250 Hz).

Re‑reference:

Default: bipolar along each shaft using shaft → contact order from contacts.tsv.

Optionally also CAR for comparisons.

Basic automated bad‑channel check (extreme variance / flatline), logging any changes back to a derivative contacts_preproc.tsv.

Optionally integrate autoreject/ICA for non‑SEEG noise if present.
​

Return:

raw_proc (MNE Raw)

A small PreprocReport (channels dropped, filters used, reference type).

4.2 Epoching into windows
From seizures.tsv and config, cut raw_proc into:

Baseline: e.g. −120 to −60 s.

Preictal: −10 to 0 s.

Onset: 0–10 s.

Propagation: 10–60 s (or until mid‑seizure).

Termination: last 10–20 s before end.

Use MNE Epochs or manual slicing; store indices/timestamps so they align with TFR and connectivity windows.

5. Spectral engine & “spectacular” spectrograms
5.1 Core TFR engine
In spectral/tfr.py:

Use mne.time_frequency.tfr_morlet or tfr_array_morlet with:

log‑spaced freqs (1–250 Hz, denser sampling in gamma/ripple).

frequency‑dependent n_cycles (e.g. 3–7 for lower bands, ≥7–10 for gamma/high‑gamma).

Output a structured TFRResult (xarray or dataclass) with:

power: ch × f × t

freqs, times, ch_names

Baseline‑normalize inside this function (z‑score or percent change vs baseline epoch).

5.2 Advanced visuals
Use MNE’s interactive TFR plots for dev (tfr.plot with PyVista backends).

For “spectacular” figures:

Build a viz/spectrograms.py that uses Plotly:

Interactive log‑frequency spectrogram (log y‑axis).

Tooltips showing exact power/frequency/time.

Buttons to toggle between SOZ channels, different thalamic nuclei, etc.

Use perceptually uniform colormaps (e.g. viridis, magma) and consistent scaling across channels/subjects.

For papers: Matplotlib static snapshots with overlaid seizure onset and key events (e.g. arrows where gamma ramps).

5.3 Dynamic TFR videos
Add a function that:

Animates the spectrogram or gamma time‑course over time and saves as MP4 (Matplotlib or Plotly animation).

Optionally show stacked spectrograms: SOZ vs ANT vs PuM vs CM, synced in time.

6. Gamma power & latency dynamics
6.1 Gamma extraction
In spectral/gamma.py:

extract_band_power(TFRResult, band) generic; gamma defined in config.

Produce:

gamma_power[ch, t] time‑series.

Optionally smoothed with short moving average to reduce noise.

6.2 Robust latency detection
In spectral/onset.py:

For each channel:

Compute baseline stats over baseline window: mean µ, std σ.

Define threshold = µ + k·σ with k from config (e.g. 2–3).

Require crossing to be sustained for ≥T ms (e.g. 100–200 ms) to count as real onset.

Compute:

t_onset(ch) relative to electrographic onset.

Return quality metrics (e.g. SNR at onset).

6.3 Dynamic gamma analytics
Per seizure:

Plot gamma power vs time for:

All SOZ contacts (mean ± SEM).

Each thalamic nucleus (ANT, PuM, CM, MD).

Plot distributions of t_onset_thalamus - t_onset_SOZ.

Across seizures:

Compare gamma dynamics in seizures that stay focal vs generalize, and with vs without impaired consciousness (from seizures.tsv).

7. Connectivity “engine”
7.1 Channel‑level metrics
In connectivity/core.py:

Functions to compute, in sliding windows:

Magnitude‑squared coherence (SciPy coherence).

Imaginary coherence or PLI/PLV (MNE or custom) to reduce volume‑conduction bias.
​

Inputs:

2D array (channels × time), sampling rate, window length, step.

Outputs:

3D array: adj[ch_i, ch_j, band] per window, plus list of bands and times.

7.2 ROI aggregation
Using ROIs from contacts.tsv:

Map each channel to ROI:

e.g. ROI = {right_hippocampus, right_amygdala, temporal_pole, ANT, PuM, CM}.

Aggregation function:

For each ROI pair, average coherence/PLI across all channel pairs that map to those ROIs.

Output:

adj[roi_i, roi_j, band] per time window – this is what graph layer consumes.

7.3 Engine API
Define a high‑level function:

python
def compute_connectivity_engine(
    raw_proc, 
    roi_mapping, 
    windows, 
    metrics=("imag_coh", "pli"),
    bands=("theta", "beta", "low_gamma", "high_gamma")
) -> ConnectivityResult:
    ...
Returns a structured result with:

adjacency matrices per window, band, and metric.

ROI names, time centers, band names.

Later, you plug in more advanced metrics (Granger, DTF, PAC) without changing callers.

8. 3D brain mapping & propagation visualization
8.1 Electrode localization
Use MNE’s intracranial pipeline to localize contacts in subject MRI / standard space:

Coregister CT (post‑implant) with MRI, create electrodes.tsv in BIDS; MNE can read and show 3D positions.
​

8.2 Static 3D brain maps
In viz/brain3d.py:

Use mne.viz.plot_alignment + PyVista backend to show:

Cortical surface.

Thalamus surfaces (ANT, PuM, CM, MD) from an atlas (e.g. Morel) as separate colored regions.

Contact spheres sized/colored by a metric (gamma power, EI‑like index, node strength).

8.3 Dynamic propagation movies
For each seizure and band/stage:

At each time point or window center:

Color each ROI (or individual contact) by gamma power or node strength.

Optionally update edge thickness between ROIs based on connectivity.

Use PyVista or Plotly 3D scatter + frame animation:

Frames = time points;

Save as MP4 or HTML interactive movie showing seizure propagation through cortex and thalamus.

You can mimic TVB / Virtual Epileptic Patient visualizations where seizure spread is seen across cortical and subcortical surfaces.

9. Network graph analysis & sexy graph viz
9.1 Graph construction
In network/build.py:

Given ROI adjacency matrices for a given band and time‑window:

Create networkx.Graph with nodes = ROIs, weighted edges = connectivity.

Optionally threshold edges (e.g. keep top X% or above statistical significance).

9.2 Metrics
In network/metrics.py:

Compute for each graph:

Node strength, degree, betweenness, eigenvector centrality, clustering, modularity/participation.

Save as long table: row = patient, seizure, time_window, band, ROI, metric, value.

9.3 Visuals
In viz/graph.py:

2D layouts:

Circular layout grouped by lobe/nucleus.

Spring layout with node size = centrality, color = tissue (thalamus vs cortex).

3D layouts:

Use real 3D coordinates from contacts.tsv / MRI; show nodes in brain space with edges as tubes (PyVista or Plotly 3D).

Dynamic graphs:

Animate graphs across seizure stages – essentially movie of how hubs and communities shift during onset and termination.

10. Simulation framework (make it “hella realistic”)
Two layers:

10.1 Level 1 – SEEG‑style synthetic data
In simulation/simple.py:

Build generative models that mimic your analysis targets:

One or more cortical SOZ channels with LVFA/gamma onset.

Thalamic channels with slightly delayed/advanced gamma and theta changes.

Add band‑limited noise and realistic artifacts (line noise, slow drifts).

Simulate:

Focal seizures vs secondary generalization by modulating number of recruited ROIs and connectivity patterns.

Interictal spikes propagating cortex → thalamus and/or thalamus → cortex.

Use the same sampling rate, durations, and metadata tables (fake BIDS + fake contacts/seizures/labels) so you can run your full pipeline on purely synthetic “patients.”

10.2 Level 2 – Neural mass / virtual brain simulations
To get properly biophysical:

The Virtual Brain (TVB) with Epileptor:

Use TVB epilepsy tutorials to build virtual epileptic patients; simulate seizures and interictal spikes at region level and map to virtual SEEG electrodes.

Virtual Epileptic Patient: there is an open virtual cohort of 30 patients with simulated SEEG (spontaneous, stimulated, interictal) and known “ground‑truth” epileptogenic zones, ideal for validating your pipeline.
​

neurolib thalamocortical models:

Use neurolib’s MultiModel framework to couple cortical and thalamic neural masses into a thalamocortical network that can produce sleep‑like and awake‑like oscillations and potentially seizure‑like events.

Tune parameters so ANT/CM/MD nodes show gamma changes and synchrony resembling real SEEG.

You can:

Export simulated time‑series as BIDS‑iEEG style files;

Run your full pipeline on them;

Quantify whether your gamma/latency/connectivity metrics recover the known ground truth (EZ nodes, direction of propagation, etc.).
​

11. CLI + orchestration
Even if we don’t implement now, design the interface:

Under scripts/:

run_preproc.py --patient P01 --seizure S01

run_spectral.py --patient P01 --seizure S01

run_connectivity.py --patient P01 --seizure S01

run_network.py --patient P01 --seizure S01

run_full_pipeline.py --patient P01 --seizure S01 --config config/base.yaml

Each script:

Loads YAML config + metadata.

Calls the right src.* modules.

Writes outputs to data/derivatives/ and logs to results/ (e.g. small JSON summary per run).

12. Development roadmap
Phase 1 – Skeleton & BIDS (1–2 weeks)

Lock in folder structure + config.

Implement BIDS loader functions and metadata helpers.

Write minimal preprocessing and simple TFR + gamma extraction.

Add “toy” simulated data and ensure full path from raw → gamma time‑courses works.

Phase 2 – Spectral & onset dynamics (2–3 weeks)

Finalize TFR engine, baseline normalization, gamma/high‑gamma/ripple support.

Implement robust gamma onset detection & latency metrics.

Start generating polished spectrogram & gamma plots.

Phase 3 – Connectivity engine (3–4 weeks)

Implement coherence / imaginary coherence / PLV pipelines with sliding windows.

Build ROI aggregator and first adjacency matrices.

Create base 2D connectivity maps.

Phase 4 – 3D brain + dynamic propagation (3–4 weeks)

Integrate MNE intracranial localization for 3D electrode positions.
​

Implement brain surface + thalamus nuclei visualization.

Build animation functions to show time‑resolved propagation and node strength.

Phase 5 – Network graphs & advanced simulation (4+ weeks)

Build network construction, metrics, and visualizations.

Integrate neurolib and/or TVB/Virtual Epileptic Patient for realistic whole‑brain simulation and pipeline validation.

From there you can start systematic experiments (per‑patient analysis, across‑cohort stats, outcome prediction, etc.).