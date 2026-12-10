# Five-Modality NeuralBench Evaluation: IBM-1 vs. Meta Universal Brain Model & Frontier Performers

**Report PDF:** [`paper/ibm1_neuralbench_report.pdf`](../paper/ibm1_neuralbench_report.pdf) · **LaTeX Source:** [`paper/ibm1_neuralbench_report.tex`](../paper/ibm1_neuralbench_report.tex) · **Interactive Results:** [IBM-1 GitHub Page (`#neuralbench`)](https://super-cognition-labs.github.io/IBM-1/#neuralbench)

This document records the complete 5-modality NeuralBench v0.5.0 implementation and head-to-head benchmark comparing SuperCognition Labs' **IBM-1** against Meta FAIR's **Universal Brain Model** (Banville et al., Dec 2026), top single-modality NeuralBench foundation models, task-specific classical leaders, Dummy predictors, and biophysical ablations across all five human neuroimaging modalities: **EEG, MEG, iEEG, fMRI, and fNIRS**.

---

## 1. Architecture & Lazy Materializations

All five NeuralBench modalities are registered as first-class declarative materializations in [`ibm/materialize/library/neuralbench.py`](../ibm/materialize/library/neuralbench.py) (bringing IBM-1's validated library to **45 materializations**, verified via `ibm.load_all(seal=True, strict=True)`):

- `neuralbench_eeg` — scalp EEG (0.5–60 Hz, $\sigma = 45\text{ mm}$ skull-blurred MNI305 inverse operator, 5-band FFT)
- `neuralbench_meg` — whole-head MEG (0.5–60 Hz, $\sigma = 30\text{ mm}$ MNI305 magnetic inverse operator, 5-band FFT)
- `neuralbench_ieeg` — stereotactic/subdural iEEG (0.5–150 Hz, $\sigma = 12\text{ mm}$ local LFP inverse operator including 70–150 Hz high-gamma power)
- `neuralbench_fmri` — whole-brain fMRI (0.01–0.25 Hz, Glasser 360 $\to$ 84 MNI305 anatomical parcel mapping + causal inverse-HRF deconvolution)
- `neuralbench_fnirs` — optical HbO/HbR fNIRS (0.01–1.0 Hz, $\sigma = 25\text{ mm}$ superficial cortical banana kernel)

All five projections share a single **17.06M-parameter** canonical 84-node MNI305 cortical–subcortical dynamical substrate (`ibm/neuralbench/substrate.py`: 6 layers, $d = 384$, 6 heads, exponential-Euler E/I dynamics, hierarchy-ordered timescales $\tau(h)$, divisive sparsity inhibition, spike-frequency adaptation, conduction-delay depthwise conv, and anatomical structural connectivity priors):

| Component | Parameters |
|---|---:|
| Shared 84-node biophysical substrate (`IBM1BiophysicalSubstrate`) | **17,061,012** (17.06M) |
| EEG projection (`proj_eeg`) | 1,428,533 |
| MEG projection (`proj_meg`) | 1,428,533 |
| iEEG projection (`proj_ieeg`) | 1,429,110 |
| fMRI projection (`proj_fmri`) | 143,625 |
| fNIRS projection (`proj_fnirs`) | 1,266,133 |
| **Total across all 5 modalities** | **22,756,946** (22.76M) |

By comparison, Meta FAIR's released `UniversalBrain-Base` carries **85M encoder parameters** (130M total) and `UniversalBrain-Large` carries **308M encoder parameters**, both pretrained for 396k steps on **113,100 hours** of neuroimaging plus multimodal stimulus alignment (~590 H100 GPU-hours).

---

## 2. Joint 5-Modality Self-Supervised Pretraining

Before any downstream task adaptation, the single shared substrate was pretrained jointly across leak-free training splits of all five modalities (`ibm/neuralbench/pretrain.py`: 60% space-time patch masking + temporal dynamics consistency, 1,200 joint gradient steps on 1× NVIDIA GB10, **31.3 minutes / < 1 GPU-hour**; metadata in [`out/ibm1_neuralbench_shared.json`](../out/ibm1_neuralbench_shared.json)):

| Modality | Step 1 Loss | Step 1,200 Loss | Reduction |
|---|---:|---:|---:|
| **EEG** | 2.0855 | 0.2105 | −90% |
| **MEG** | 1.8192 | 0.1601 | −91% |
| **fNIRS** | 1.4057 | 0.2985 | −79% |
| **fMRI** | 0.8588 | 0.2196 | −74% |
| **iEEG** | 0.2494 | 0.0671 | −73% |

---

## 3. Five-Modality Head-to-Head Results

All models below were evaluated on **identical splits, identical 3 seeds `[33, 34, 35]`, and identical NeuralBench v0.5.0 protocols** (`AP-FT`: 3-epoch attentive probe followed by full fine-tuning; `Frozen-AP`: frozen backbone + attentive probe; task-specific classical decoders trained end-to-end) on 2× NVIDIA Grace Blackwell GB10 (128 GB). Scores are exact NeuralBench normalized scores ($0 = \text{Dummy}$, $100 = \text{Perfect}$, equal-weighted across task categories).

| Modality (tasks) | **IBM-1 Shared AP-FT** | **IBM-1 Frozen-AP** | **IBM-1 No-Dyn ($\Delta_{\text{dyn}}$)** | **IBM-1 Scratch** | **Meta UBM-Base AP-FT** | **Meta UBM-Base Frozen** | **Best Rival FM** *(same splits)* | **Best Classic** *(same splits)* | **Published Full-Suite Ref** *(UBM-Large / #2)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EEG** (4) | 23.21 | 24.70* | 25.21* | 24.45* | **27.43** | **30.66** | 19.53 *(CBraMod)* | 22.29 *(SimpleConv)* | 46.9 / 44.2 *(NeuroRVQ)* |
| **MEG** (2) | 12.94 | 6.35 | 12.37 *(+0.57)* | 7.54 | **36.97** | 16.33 | 23.04 *(REVE)* | 15.16 *(EEGNet)* | 38.5 / 36.7 *(REVE)* |
| **iEEG** (1) | 5.11 | **12.83** | 5.13 *(−0.02)* | 5.80 | **23.66** | 14.90 | 8.49 *(PopT)* | 16.67 *(EEGConformer)* | 43.5 / 32.3 *(PopT)* |
| **fMRI** (5) | 40.99 | **44.59** | **45.60** *(−4.61)* | 43.63 | **49.42** | 41.20 | — | 39.47 *(FmriMlp)* | 52.9 / 50.5 *(CortexMAE-F)* |
| **fNIRS** (4) | 11.94 | 5.45 | **15.02** *(−3.08)* | 3.26 | 25.66 | 21.23 | 12.78 *(GeoNIRS)* | **27.16** *(fNIRS-T)* | 36.1 / 30.3 *(GeoNIRS)* |
| **Macro Mean** (5 mod., 16 tasks) | **18.84** | **18.78** | **20.67** | **16.94** | **32.63** | **24.86** | — | **24.15** | **43.58** *(132 tasks)* |

*\*On `eeg/n170`, all 7 primary comparison models (`IBM-1 Shared AP-FT`, `UBM-Base`, `CBraMod`, `LaBraM`, `SimpleConv`, `EEGNet`, `EEGConformer`) plus `UBM-Base Frozen-AP` and `Dummy` have complete 4/4 EEG task coverage (3 seeds each); the three auxiliary `IBM-1` ablation arms (`Frozen-AP`, `No-Dynamics`, `Scratch`) reflect 3/4 EEG tasks while their `n170` runs complete.*

Raw per-modality machine-readable JSON artifacts:
- [`out/neuralbench_eeg.json`](../out/neuralbench_eeg.json) (`dementia_diagnosis`, `mental_arithmetic`, `mental_imagery`, `n170`)
- [`out/neuralbench_meg.json`](../out/neuralbench_meg.json) (`go_nogo`, `p3`)
- [`out/neuralbench_ieeg.json`](../out/neuralbench_ieeg.json) (`attention_direction`)
- [`out/neuralbench_fmri.json`](../out/neuralbench_fmri.json) (`visual_category`, `face_perception`, `task_rest`, `adhd_diagnosis`, `sex`)
- [`out/neuralbench_fnirs.json`](../out/neuralbench_fnirs.json) (`audiovisual_stimulus`, `auditory_stimulus`, `motor_execution`, `stroke_diagnosis`)
- [`out/neuralbench_summary.json`](../out/neuralbench_summary.json) (complete merged audit bundle)

---

## 4. Honest Findings & Disclosures

1. **Where IBM-1 wins head-to-head**:
   - **EEG (4 tasks across 4 categories: Clinical, Executive function, States, Vision)**: `IBM-1 (Shared) AP-FT` (**23.21**) places **#2 among all AP-FT models**, outperforming both dedicated EEG foundation models (`CBraMod` **19.53**, `LaBraM` **19.21**) and every task-specific EEG baseline (`SimpleConv` **22.29**, `EEGNet` **16.48**, `EEGConformer` **10.11**), trailing only Meta's `UniversalBrain-Base` (**27.43** AP-FT / **30.66** Frozen-AP). On `eeg/mental_arithmetic`, `IBM-1 (Shared) AP-FT` wins outright (**47.22** vs `UBM-Base` **36.27**, `CBraMod` **35.15**, `LaBraM` **31.77**).
   - **fMRI (5 tasks)**: `IBM-1 (No-Dynamics)` (**45.60**) and `IBM-1 (Shared) Frozen-AP` (**44.59**) both beat `UniversalBrain-Base Frozen-AP` (**41.20**), `FmriMlp` (**39.47**), and `FmriLinear` (**38.71**), placing #2 and #3 behind `UBM-Base AP-FT` (**49.42**).
   - **iEEG (`attention_direction`)**: `IBM-1 (Shared) Frozen-AP` (**12.83**) beats `PopT` (**8.49**, NeuralBench's #2 published iEEG FM) and `EEGNet` (**7.72**).
   - **fNIRS (4 tasks)**: `IBM-1 (No-Dynamics)` (**15.02**) beats `fNIRSNet` (**13.24**) and `GeoNIRS` (**12.78**, NeuralBench's #2 published fNIRS FM), and `IBM-1 (Shared) AP-FT` beat `IBM-1 (Scratch)` on **4/4 tasks**.
   - **MEG (`p3`)**: On `meg/p3`, `IBM-1 (Shared) AP-FT` reached **63.17%** balanced accuracy, edging past `REVE` (**62.83%**) and `EEGNet` (**63.04%**).

2. **Fast Electrophysiology vs. Slow Hemodynamics (Dynamics Ablation)**:
   - Continuous-time cortical E/I dynamics improved decoding on fast electrophysiological windows (`eeg/mental_arithmetic`: **47.22 vs 46.35**, +0.87; `MEG`: **12.94 vs 12.37**, +0.57), while bypassing fast dynamics improved slow hemodynamic modalities (`fMRI` 1 Hz: **45.60 vs 40.99**; `fNIRS` 5 Hz: **15.02 vs 11.94**) and `eeg/dementia_diagnosis` (resting-state slow power shifts). This is physically consistent: 1–5 Hz BOLD/HbO windows are already low-pass filtered by the neurovascular HRF, so fast sub-second E/I steps add variance without temporal leverage.

3. **Compute & Data Scaling Gap**:
   - Across all 5 modalities (16 tasks), Meta's `UniversalBrain-Base AP-FT` leads macro mean (**32.63** vs IBM-1 `No-Dynamics` **20.67** / `Shared AP-FT` **18.84**), reflecting the ~100×–1,000× pretraining scale difference (113,100 hours + multimodal stimulus alignment vs. our 31.3-minute 1,200-step single-node run).

4. **Compact Subset Disclosures**:
   - `MEG` (`go_nogo`, `p3`) evaluates a 6-subject held-out subset of `Nugent2022Nimh` (`ds005752`).
   - `fmri/adhd_diagnosis` evaluates 50 ADHD-200 subjects (mapped from 49k volumetric/cortical parcels to the 91k fsLR interface per anatomical structure).
   - All head-to-head models (including `UniversalBrain-Base`, rival FMs, classics, and IBM-1 arms) were evaluated on the exact same splits and seeds `[33, 34, 35]`.

5. **Reproducibility**:
   ```bash
   pytest tests/test_neuralbench.py                               # 16 unit tests (all 5 materializations)
   python3 -c "import ibm; ibm.load_all(seal=True, strict=True)"  # full 45-materialization ontology check
   python3 scripts/export_site_neuralbench.py                     # regenerate out/neuralbench_summary.json & site/data/neuralbench.js
   python3 scripts/build_comparison_paper.py                      # regenerate paper/ibm1_neuralbench_report.tex & .pdf via Tectonic
   ```
