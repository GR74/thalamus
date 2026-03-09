# Thalamic Involvement in Focal Epilepsy and a Stereo-EEG Network Analysis Plan

## Executive summary

Recent stereo-EEG (SEEG) work has firmly established the thalamus as an active node in focal epileptic networks, with early and frequently high‑frequency involvement of anterior, mediodorsal, centromedian, and pulvinar nuclei during seizures. Thalamic epileptogenicity and thalamo‑cortical connectivity metrics correlate with seizure semiology, loss of consciousness, and postsurgical or neuromodulation outcomes, making them promising quantitative biomarkers. Interictal thalamic oscillations and spikes/ripples are also abnormal in many patients and show band‑specific connectivity changes with cortical networks, particularly in beta–gamma and ripple ranges.[1][2][3][4]

Building on this literature, a SEEG‑based project can: (1) quantify the timing and spectral content (with emphasis on 30–100 Hz gamma) of thalamic versus cortical activation around seizure onset; (2) characterize interictal thalamic oscillations and their coupling to cortical activity; and (3) construct dynamic thalamo‑cortical functional networks across ictal stages to identify hub regions and propagation pathways. The plan below outlines a concrete, implementable analysis pipeline aligned with current methods and tailored to presurgical SEEG data.

## Current evidence on thalamic SEEG in focal epilepsy

### Thalamic nuclei sampled and general role

Review of 562 patients with SEEG including thalamic contacts shows that associative relay nuclei—anterior (ANT), mediodorsal (MD), medial pulvinar (PuM)—and intralaminar centromedian (CM) are the most common SEEG targets, based on their dense limbic and associative cortical connectivity. These nuclei participate in limbic circuits such as the Papez and Yakovlev loops and are anatomically positioned to synchronize widespread cortical regions and support seizure generation and propagation.[5][1]


### Ictal thalamic involvement and patterns

Across studies, visual SEEG analysis finds thalamic implication within the first 15 s of focal seizures in ~80–90% of patients, often very close to cortical onset. Thalamic seizure‑onset patterns resemble cortical ones and include low‑voltage fast activity (LVFA), rhythmic spikes, and rhythmic theta activity, with high‑frequency activity particularly prominent in ANT and MD at seizure onset and in CM toward termination.[1]

In temporal lobe epilepsy, the pulvinar is frequently recruited, with medial temporal lobe epilepsy showing more rhythmic spikes/slow waves and lateral temporal epilepsy showing more LVFA at pulvinar contacts. Early medial pulvinar involvement correlates with early loss of consciousness, and both global and thalamo‑cortical synchronization at the end of seizures correlate inversely with seizure duration, suggesting a role for thalamic synchronization in termination.[6][1]

### Thalamic epileptogenicity and prognosis

Quantification with the Epileptogenicity Index (EI) reveals that thalamic nuclei can reach EI values comparable to the cortical epileptogenic zone in roughly 20% of cases, indicating high ictal epileptogenicity. Higher thalamic EI and stronger thalamo‑cortical coupling at seizure onset are associated with more extensive epileptogenic networks and poorer postsurgical outcome, pointing to thalamic metrics as negative prognostic markers for resective surgery.[7][1]


## Gamma‑band and high‑frequency thalamic activity around seizure onset

### Gamma and high‑frequency activity in limbic thalamus

SEEG studies targeting limbic thalamic nuclei (ANT, MD, CM) report ictal high‑frequency activity (HFA; often 30–250 Hz) whose timing and amplitude depend on the cortical seizure‑onset pattern. In some temporal seizures, thalamic HFA appears nearly synchronously with cortical LVFA; in others, thalamic recruitment is slightly delayed, suggesting both relay‑like and follower dynamics.[8][1]

Recordings from ANT during temporal lobe seizures show differential spectral signatures depending on whether seizures remain focal or secondarily generalize: focal seizures with preserved awareness display stronger low‑frequency (2–6 Hz) components, whereas seizures that secondarily generalize exhibit multi‑band increases including 4, 8, 16 Hz and 100–200 Hz power in ANT. This supports a model in which thalamic gamma/HFA participates in seizure generalization and may encode seizure severity.[9][1]

### Pre‑onset thalamo‑cortical synchronization

Simultaneous limbic and ANT SEEG reveals that thalamo‑cortical phase synchronization increases already in the pre‑onset period, particularly in theta, beta, and low‑gamma bands between ANT and mesial temporal structures. Pre‑onset broadband (including high‑gamma) phase coupling between ANT and the seizure onset zone (SOZ) exceeds interictal baseline and further strengthens at electrographic onset, implying that early network organization involves ANT integration before clear cortical changes.[10]

These findings suggest that analyzing gamma‑band power alone is insufficient; combining time–frequency power with directed phase‑based connectivity measures is essential to classify thalamus as driver, relay, or follower on a per‑seizure basis.


## Interictal thalamic oscillations and network behavior

### Interictal spikes, ripples, and connectivity

Interictal SEEG analyses show that high rates of thalamic spikes and ripples, along with elevated thalamo‑cortical beta–gamma connectivity during sleep, are associated with poor postsurgical seizure outcomes (Engel III/IV) in focal epilepsy. Patients with high thalamic interictal burden tend to have more diffuse epileptogenic networks and are more likely to require neuromodulation.[3]

MEG work in mesial temporal lobe epilepsy demonstrates that, even outside of seizures, functional connectivity between ANT/MD thalamic nuclei, hippocampus, and default‑mode‑network regions is altered in a band‑specific manner: gamma–ripple connectivity between ANT/MD and hippocampus–medial prefrontal cortex is increased, while delta–beta connectivity between ANT/intralaminar nuclei and DMN regions is decreased. These interictal patterns likely reflect persistent abnormal thalamic participation in epileptic and cognitive networks.[4]

### Thalamic interictal discharges in DBS patients

In patients with implanted thalamic deep brain stimulation (DBS) leads for epilepsy, interictal thalamic spikes and pathological oscillations can be recorded chronically and often show nucleus‑specific relationships to scalp and cortical discharges. For example, discharges in ANT are more often associated with bilateral scalp abnormalities, whereas dorsomedial discharges tend to accompany unilateral patterns, implying different network roles for each nucleus.[11][1]

These data support including interictal epochs—not only ictal segments—in any comprehensive thalamo‑cortical network analysis and motivate studying how cortical interictal discharges modulate thalamic oscillations across frequency bands.


## Functional connectivity and network‑level findings

### Ictal thalamo‑cortical connectivity dynamics

Nonlinear correlation and phase‑synchronization metrics applied to SEEG show that thalamo‑cortical connectivity increases at seizure onset compared with interictal baseline, with a second increase near termination. Higher thalamic and global brain synchronization at seizure end is associated with shorter seizures, suggesting that synchronized thalamic activity can contribute to generalized inhibitory mechanisms or network "shut‑down."[6][1]

The coherence between SOZ and thalamus increases most robustly in delta, theta, and alpha bands, with nucleus‑specific patterns (e.g., delta dominance in CM for frontal seizures vs. in ANT for limbic seizures). Dynamic functional connectivity analyses indicate that pulvinar and ANT receive strong afferent input from temporal structures throughout seizures, and pulvinar engagement appears to play a role in seizure cessation and loss of consciousness.[1]

### Hodology‑informed stimulation and hubs

Structural and functional connectivity mapping from thalamic nuclei to cortex supports a "hodological matching" approach: therapeutic stimulation should target the thalamic subnucleus whose connectivity profile best matches the patient’s SOZ and epileptic network. Network‑based analyses integrating diffusion imaging, SEEG connectivity, and DBS outcomes show that stronger pre‑existing functional connectivity between stimulated thalamic nuclei and seizure sites predicts better seizure reduction after ANT‑DBS.[2][12][13]

Graph‑theoretic analyses of seizure networks consistently identify the thalamus as a high‑centrality hub node, with increased node strength and betweenness centrality during seizures relative to interictal periods. These observations justify a thalamo‑cortical network modeling approach in which hubness and edge dynamics are explicitly quantified.[10][6]


## Implications for a SEEG‑based thalamo‑cortical project

### Key conceptual takeaways to leverage

- Thalamic nuclei are often recruited within seconds of cortical onset, sometimes with pre‑onset synchronization changes, so analysis windows must extend before and after the clinically annotated onset time.[10][1]
- Gamma‑band and broader high‑frequency activity in thalamus encode seizure type and severity and relate to generalization; combining power and phase measures in gamma/HFA bands is more informative than either alone.[8][9]
- Interictal thalamic spikes/oscillations and connectivity carry prognostic information and should be quantified as separate but related phenomena.[3][4]
- Graph‑theoretic metrics of thalamo‑cortical networks (node strength, hubness, modularity) relate to seizure termination and neuromodulation outcome, making them attractive endpoints for both mechanistic and translational aims.[2][6]

These guide the design of hypotheses, data segmentation, and analysis choices in the proposed project.


## Proposed project aims and hypotheses

### Aim 1 – Temporal ordering and spectral content of thalamic versus cortical activation

**Hypotheses.**

1. In most focal seizures, thalamic gamma‑band power increases lag or coincide with SOZ gamma increases, consistent with a relay/amplifier role; in a minority of seizures, thalamic gamma precedes SOZ activation, suggesting driver‑like behavior.
2. The relative timing and magnitude of thalamic gamma/HFA activation will differ between seizures that remain focal and those that secondarily generalize, with earlier and stronger thalamic involvement in generalizing seizures.[9][8]

### Aim 2 – Interictal thalamic oscillations and cortical modulation

**Hypotheses.**

1. Cortical interictal spikes and pathological gamma/HFO events will be followed by stereotyped thalamic oscillatory responses whose frequency content and latency differ by nucleus (ANT vs. PuM vs. CM).
2. Patients with higher interictal thalamo‑cortical beta–gamma connectivity and higher thalamic spike/ripple rates will have more extensive ictal networks and, when outcome data are available, worse surgical outcomes.[3]

### Aim 3 – Dynamic thalamo‑cortical network modeling across seizure stages

**Hypotheses.**

1. Thalamic nuclei will show increased node strength and betweenness centrality at seizure onset and especially at termination compared with interictal baseline.[6][10]
2. The identity of network hubs (e.g., ANT vs. PuM vs. CM vs. cortical hubs) and their evolution across pre‑onset, onset, propagation, and termination will differ by SOZ location and seizure type, highlighting potential individualized neuromodulation targets.[12][1]


## Data and cohort definition

### Inclusion criteria and metadata

- Patients with focal epilepsy undergoing presurgical SEEG at the epilepsy center, with at least one thalamic depth lead targeting ANT, PuM, CM, MD, or related nuclei.
- Availability of:
  - Clear clinical annotations of seizure onset and semiology.
  - Sufficient number of seizures per patient (e.g., ≥3 analyzable seizures with good signal quality).
  - Interictal recording segments (wake and sleep) of adequate duration.

For each patient, build a standardized metadata table including:

- Demographics, epilepsy duration, seizure types, MRI/lesion status.
- SOZ localization based on clinical SEEG interpretation.
- Exact thalamic nucleus labels for each contact (using an atlas‑based segmentation such as Morel or high‑resolution thalamic MRI protocols where available).[1]
- Outcome class (Engel, ILAE) and neuromodulation status, when available, to enable exploratory prognostic analyses.


## Signal preprocessing and event segmentation

### Preprocessing pipeline

- Import SEEG data into a reproducible environment (e.g., Python with MNE‑Python, BIDS‑iEEG format when possible).
- Apply:
  - Appropriate referencing (bipolar along each depth shaft is often preferred to reduce volume conduction; common‑average reference can be compared as sensitivity analysis).
  - Notch filtering at line frequency and harmonics.
  - Band‑pass filtering (e.g., 0.5–250 Hz for main analyses; extend to HFO range if sampling rate supports it).
  - Artifact rejection (movement, amplifier saturation, stimulation artifacts) using a combination of automated thresholds and visual inspection.

### Event alignment

- For each seizure, define multiple time windows relative to clinically defined onset:
  - Pre‑onset baseline (e.g., −120 to −60 s and −30 to −10 s).
  - Pre‑onset "preictal" (e.g., −10 to 0 s).
  - Early onset (0 to +10 s).
  - Propagation (10 to 60 s or until mid‑seizure plateau).
  - Termination (last 10–20 s) and immediate postictal period.

- Optionally refine electrographic onset using automated change‑point detection in SOZ channels (e.g., sudden broadband power or LVFA onset), ensuring consistent alignment across seizures.

For interictal analysis, identify:

- Interictal spikes and sharp waves in cortical SOZ and propagation zones via standard automated detectors with expert validation.
- Interictal high‑frequency events (gamma/HFO) in cortex and thalamus where data quality allows, using established ripple detection thresholds.


## Time–frequency analysis strategy

### Spectrograms and band‑limited power

- Compute time–frequency decompositions for each SEEG contact using Morlet wavelets or multitaper methods, covering delta through high‑gamma/HFO bands (e.g., 1–250 Hz log‑spaced).[8][10]
- Normalize power within each frequency band by a pre‑onset baseline period (e.g., z‑score or percentage change relative to −120 to −60 s) to enable cross‑contact comparisons.
- Extract features:
  - Onset latency of significant power increase in each band for each contact (first time point where power exceeds baseline by a statistical threshold for a sustained window).
  - Peak power and temporal profile of gamma (30–100 Hz) and, if available, ripple (100–250 Hz) activity in thalamic and cortical contacts.

### Statistical comparisons

- Within‑patient, within‑seizure analyses:
  - Compare thalamic versus SOZ band‑limited power trajectories using paired statistics and cluster‑based permutation tests across time–frequency space.
- Across seizures and patients:
  - Aggregate latency distributions (e.g., thalamic gamma onset relative to SOZ gamma) and test whether thalamus tends to lead, lag, or coincide with SOZ.
  - Compare thalamic spectral patterns between seizures with and without secondary generalization or impaired consciousness.

Visual outputs should include per‑seizure spectrograms for key thalamic and SOZ contacts, as well as averaged spectrograms and latency histograms stratified by nucleus and seizure type.


## Connectivity and directionality analyses

### Functional connectivity metrics

Compute frequency‑resolved thalamo‑cortical connectivity over sliding windows for each seizure stage, using measures such as:

- Magnitude‑squared coherence and imaginary coherence (to reduce volume‑conduction confounds) in canonical bands (delta, theta, alpha, beta, low/high gamma).[6][1]
- Phase‑locking value (PLV) or phase‑lag index (PLI) between thalamic contacts and SOZ/propagation contacts.

These should be computed for pre‑onset, onset, propagation, and termination windows, providing time‑resolved connectivity trajectories.

### Directed connectivity and causal inference

To infer directionality (driver vs. follower), apply directed measures such as:

- Spectral Granger causality or directed transfer function (DTF) between thalamic and cortical nodes.
- Non‑parametric spectral causality measures robust to non‑stationarity.
- Phase–amplitude coupling (PAC) between low‑frequency phase in one region and high‑frequency amplitude in another (e.g., theta/beta phase in SOZ modulating gamma amplitude in ANT and vice versa), following published thalamo‑cortical PAC approaches.[10]

These analyses can be simplified by aggregating contacts into anatomical regions (ROIs) for computational efficiency and interpretability.


## Network construction and graph‑theoretic analysis

### Node and edge definitions

- Define network nodes at the level of anatomical ROIs: SOZ region(s), propagation regions (e.g., ipsilateral neocortex), and each sampled thalamic nucleus (ANT, PuM, CM, MD, etc.).
- Define edge weights as band‑specific connectivity measures (e.g., imaginary coherence, PLV) averaged across connections between ROIs within each time window.

### Dynamic network analysis

For each seizure and frequency band:

- Construct adjacency matrices for pre‑onset, onset, propagation, and termination.
- Compute graph metrics:
  - Node strength and weighted degree.
  - Betweenness centrality and eigenvector centrality.
  - Modularity and community structure (e.g., changes in participation of thalamus between modules across stages).

Compare:

- Thalamic hubness across stages and nuclei.
- Network compactness vs. segregation across seizure types (focal vs. secondarily generalized, preserved vs. impaired consciousness).
- Associations between thalamic hubness metrics and clinical variables (epilepsy duration, seizure frequency, outcome class, neuromodulation response).


## Interictal analyses

### Event‑locked thalamic responses

- Time‑lock thalamic SEEG to cortical interictal spikes and ripples.
- Compute peri‑event spectrograms and band‑limited power changes for thalamic ROIs.
- Quantify latency and amplitude of thalamic responses per nucleus and per cortical source region.

### Background connectivity and prognostic markers

- In artifact‑free interictal wake and sleep segments, compute thalamo‑cortical connectivity in standard bands using the same metrics as ictal analyses.[4][3]
- Derive summary measures such as thalamic node strength in beta–gamma bands and spike/ripple rates per nucleus and assess correlations with:
  - Extent of ictal network (e.g., number of regions with high EI).
  - Surgical outcome class.
  - Need for or response to DBS/RNS when data exist.


## Clinical integration and translational angle

### Informing surgical and neuromodulation decisions

- Use thalamic EI, gamma/HFA burden, and thalamo‑cortical connectivity metrics as additional markers of network extent when deciding between resective surgery alone versus combined or alternative neuromodulation (ANT/CM/PuM DBS, RNS).
- If strong thalamic hubness and high interictal thalamic burden are present, consider that such patients may be at higher risk of surgical failure and might benefit from thalamic neuromodulation, consistent with published outcome data.[2][3][1]

### Hodology‑guided target selection

- Map the thalamo‑cortical connectivity pattern in each patient to identify which thalamic nucleus is most strongly coupled (structurally and functionally) to the SOZ (e.g., ANT for mesial temporal SOZ, PuM for posterior temporal/parietal networks, CM for widespread frontal networks).[12][1]
- Use these maps to propose individualized DBS targets and stimulation parameters, aligned with hodological‑matching principles.


## Practical implementation steps and milestones

### Phase 1 (2–3 months): Data curation and preprocessing

- Assemble SEEG datasets and metadata for all patients meeting inclusion criteria.
- Implement and validate the preprocessing pipeline (filtering, referencing, artifact rejection) on a small subset, then batch‑process full cohort.
- Standardize event annotations (seizure onset/offset, interictal events) in a single database.

### Phase 2 (3–4 months): Time–frequency and latency analyses

- Implement time–frequency decomposition and band‑limited power normalization.
- Derive thalamic and cortical power trajectories, onset latencies, and summary statistics per seizure and per patient.
- Begin drafting preliminary results on temporal ordering (Aim 1) and produce visualizations for internal review.

### Phase 3 (3–4 months): Connectivity and network modeling

- Implement functional and directed connectivity analyses, including PAC, in predefined time windows.
- Build dynamic network models and compute graph metrics.
- Relate network measures to seizure type and thalamic nuclei.

### Phase 4 (3–4 months): Interictal analyses and clinical correlation

- Perform interictal spike/oscillation‑locked thalamic analyses and background connectivity estimation.
- Correlate interictal and ictal thalamic metrics with outcome and neuromodulation data when available.
- Synthesize results into manuscripts and presentations focused on: (1) timing/spectral thalamic involvement, (2) interictal thalamic network pathology, and (3) hodology‑informed thalamic hub mapping for clinical decision support.


## Limitations and considerations

- Thalamic sampling is often incomplete and nucleus‑specific; results may be biased toward commonly implanted nuclei and particular SOZ locations.[1]
- SEEG spatial sampling is sparse and may miss key cortical or subcortical nodes, requiring careful interpretation of "absence" of effects.
- Volume conduction and reference choices can contaminate connectivity estimates; using imaginary coherence/PLI and bipolar referencing mitigates but does not eliminate this issue.[6]
- Cohort heterogeneity (etiology, medication state, vigilance) must be explicitly modeled or controlled where possible.

Despite these limitations, a carefully designed SEEG project following this plan can meaningfully advance understanding of thalamic roles in focal epilepsy and provide clinically actionable network biomarkers for centers performing combined cortical–thalamic monitoring and neuromodulation.1. Clarify scope and cohort
Focus on focal epilepsy patients with at least one SEEG depth electrode in thalamus (ANT, medial pulvinar, CM, MD) and clearly identified cortical SOZ.
​

Collect for each patient: demographics, epilepsy duration, lesion status, seizure types, MRI, surgical outcome (Engel/ILAE), and any neuromodulation (ANT DBS, CM DBS, RNS).
​
​

For every contact, label anatomy using coregistered MRI and a thalamic atlas (e.g., Morel or high‑res STIR/GATIR/QSM‑based segmentation), so you can group contacts by nucleus.
​

2. Build a clean SEEG preprocessing pipeline
Implement in Python (e.g., MNE): bipolar re‑referencing along each depth shaft, notch filters, band‑pass (≈0.5–250 Hz or up to HFO range if sampling allows), artifact rejection (movement, saturation, stimulation).
​

Standardize seizure annotations: pre‑onset, onset, propagation, termination, postictal. Define windows like: baseline (−120 to −60 s), preictal (−10 to 0 s), early onset (0–10 s), mid‑seizure, and last 10–20 s before termination, since thalamus is often recruited within the first 15 s and strongly at termination.
​
​

3. Time–frequency analysis of thalamus vs cortex (Aim 1)
Use Morlet wavelets or multitaper to compute spectrograms from 1–250 Hz on thalamic and cortical contacts. Normalize band power (delta–high‑gamma/HFO) to a pre‑onset baseline.

Extract for each contact and seizure:

Latency of significant gamma (30–100 Hz) and, if possible, ripple (100–250 Hz) power increases relative to baseline.

Peak power and temporal profile in SOZ vs each thalamic nucleus.

Test whether thalamic gamma onset tends to lag, coincide with, or precede SOZ gamma, stratified by nucleus (ANT vs pulvinar vs CM) and seizure type (focal vs secondarily generalized, preserved vs impaired awareness).
​

Specifically examine ANT/pulvinar spectral signatures in seizures that generalize vs remain focal, given reports of stronger multi‑band and 100–200 Hz power in ANT during secondarily generalized events.
​

4. Connectivity and directionality (driver vs relay vs follower)
Compute thalamo‑cortical functional connectivity over sliding windows for baseline, pre‑onset, onset, propagation, and termination:

Imaginary coherence and/or PLI between thalamic nuclei and SOZ/propagation regions in delta, theta, alpha, beta, low/high gamma.
​
​

PLV/PLI between specific nucleus (e.g., ANT, PuM) and mesial temporal SOZ, building on work showing pre‑onset theta–beta–low‑gamma synchronization that rises before onset.
​

Add directed measures:

Spectral Granger/DTF to assess direction of information flow thalamus↔SOZ over time.

Phase–amplitude coupling (PAC) where low‑frequency phase in SOZ modulates thalamic gamma amplitude and vice versa, as done in ANT gating studies.
​

Classify each seizure’s thalamic role:

“Driver” if directed influence and pre‑onset connectivity/gamma clearly lead SOZ.

“Relay/amplifier” if thalamic activation closely follows SOZ with strong bidirectional connectivity.

“Follower” if thalamic changes are consistently delayed and weak.

5. Graph‑theoretic thalamo‑cortical network modeling (Aim 3)
Aggregate contacts into ROIs: SOZ, propagation zones (mesial temporal, lateral temporal, frontal, parietal, etc.), and each sampled thalamic nucleus.
​

For each time window and band, build ROI‑level adjacency matrices using connectivity measures above, then compute:

Node strength and degree, betweenness and eigenvector centrality for each thalamic nucleus vs cortical ROIs.

Modularity/community structure to see how thalamus moves between modules across stages.

Compare:

How thalamic hubness evolves from pre‑onset → onset → termination. Prior work shows increased thalamic/global synchronization at termination linked to shorter seizures; you can test this explicitly.
​
​

Whether different nuclei (ANT vs PuM vs CM) dominate in different SOZ locations and seizure types, which is directly relevant for DBS target selection.
​
​

6. Interictal thalamic oscillations and cortical influence (Aim 2)
Detect cortical interictal spikes and pathological gamma/HFOs in SOZ and propagation cortex using automated detectors with manual verification.

Time‑lock thalamic signals to these cortical events:

Compute peri‑event spectrograms in each nucleus and quantify latency and band‑specific changes (beta, gamma, ripple) after cortical spikes/HFOs.
​
​

In long interictal segments (wake and sleep), estimate:

Thalamo‑cortical connectivity (beta–gamma, ripple) and thalamic spike/ripple rates per nucleus.

Associations with extent of ictal network (e.g., number of high‑EI regions) and surgical outcome, building on findings that high thalamic interictal burdens and elevated beta–gamma connectivity predict poorer outcomes.
​

7. Clinical and translational integration at OSU
Use your metrics as additional features in presurgical conferences:

High thalamic EI/connectivity and dense interictal thalamic spikes/ripples may flag patients more likely to fail pure resection and thus be candidates for ANT/CM/pulvinar DBS or RNS.
​
​

For those already receiving or considered for DBS, compare their stimulation target (ANT vs CM vs PuM) to your hodology: does the chosen nucleus optimally match the SEEG‑defined network? This ties into the “hodological matching” concept being proposed for thalamic neuromodulation.
​

Long‑term, your connectivity maps could feed into virtual‑brain style models (e.g., Jirsa’s work) to simulate how stimulating different thalamic hubs would reshape seizure networks.
​

8. Practical timeline and milestones (realistic for a student lab)
Phase 1 (2–3 months): Curation + preprocessing

Finalize cohort, anatomical labeling, and robust preprocessing.

Phase 2 (3–4 months): Time–frequency + latency

Gamma/HFA timing analyses, initial figures and stats for Aim 1.

Phase 3 (3–4 months): Connectivity + networks

Thalamo‑cortical FC, PAC, dynamic graphs, hub analysis (Aim 3).

Phase 4 (3–4 months): Interictal + clinical correlation

Interictal thalamic responses, background connectivity, link to outcomes/DBS where available (Aim 2), write‑up and conference abstract.