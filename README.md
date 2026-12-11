# IBM-1 — an implicit brain model

A brain declared **once**, as four primitives, from which task-specific models are
materialised on demand.

An EEG forward model, a hemodynamic model and an audio-visual predictor are
different *projections* of one parameter set — not separate codebases. The bet is
that most of the model is shared across materialisations, so every corpus
constrains every task.

```
ibm = (fields, anatomy, topologies, processes)
```

**That bet is testable, and it holds in one direction only.** Bypassing the shared
cortical dynamics in a trained model costs **+324%** loss; resetting the learned
cortico-cortical weights costs **+180%**; on visual retrieval, bypassing costs 37
of 63 points. The substrate is load-bearing rather than decorative — the failure
mode that would have made every other number here meaningless.

It does **not** follow that the substrate is the best tool for these tasks: a
dynamics-free encoder matches it on the THINGS-EEG2 test set. Being load-bearing
inside the model and beating a purpose-built baseline are different claims, and
only the first is established.

---

## What exists

| | count |
|---|---|
| fields / state components | 13 / 113 |
| anatomical systems | 20 |
| interaction topologies | 17 |
| processes / implementations | 30 / 114 |
| observations / interventions | 27 / 21 |
| catalogued sources / held | 601 / 38 |

The registry **validates on every load**. It refuses a process that reads a
variable nothing writes, an anatomical system with no recorded source, a band a
component cannot carry, and a dangling selector. Several design errors were
caught by that check before they reached a result.

```bash
python -c "import ibm; ibm.load_all(seal=True, strict=True)"   # the whole ontology
python -m ibm.curriculum                                       # the training DAG and its frontier
```

## What has been measured

- **The slow oscillation, fitted to real sleep.** The SO peak across eight scored
  overnight recordings is **1.000 ± 0.296 Hz**; one declared parameter — the
  adaptation time constant — reproduces exactly 1.000 Hz at 0.12 s, with a 43.5 mV
  swing.
- **The cortex is load-bearing inside the model — but it does not beat a
  dynamics-free encoder.** Image → cortical dynamics → embedding, contrastively
  aligned with measured 64-channel EEG (THINGS-EEG2). On the corpus's **designated
  test set** (200 concepts, 80 repetitions each, so the pool is the whole set and
  chance is 1/200 exactly) the model reaches **63.5% top-1, 127× chance**. A
  separately trained dynamics-free control, selected the same way, reaches
  **66.5%** — the two are indistinguishable (0.89 sd; six images out of 200), and
  the directional claim this line used to make has been withdrawn. On the
  training-split holdout the ordering reverses (30.1% vs 26.8%), which is why the
  set has to be named whenever the number is.

  What survives, and was always the stronger evidence, is what happens when the
  model is damaged. Severing it four ways on the designated set:

  | arm | top-1 | retained |
  |---|---|---|
  | full | 63.5% | 100% |
  | association reset to init | 28.0% | 44% |
  | association zeroed | 28.0% | 44% |
  | dynamics bypassed | 26.0% | 41% |

  Read down the column: learning the association is worth **35 points** here.
  Measured across training stages and scales, though, that figure is a property
  of *how long the model trained*, not of the architecture — at step 1,800 the
  learned association is worth nothing measurable, and it grows to 15, then 25,
  then 35 points.

  The stable quantity is different. What the dynamics add over their own bypass
  is **34–37.5 points in every checkpoint measured**, across a 3× range of
  training and a 5× range of substrate size. What grows is the *bypass* — the
  encoder learns a shortcut around the dynamics (6.5% → 10.5% → 26.0%), which is
  why the substrate's apparent "share" falls with training even though its
  contribution does not.
- **A body to inhabit.** 96 named muscles with nerve and root levels, 58 nerve
  trunks with fibre-class-resolved conduction (group Ia at 6 ms against
  unmyelinated C at 550 ms down the same sciatic nerve), four spinal reflex arcs,
  and a **498-port** interface a body simulator connects to — 483 somatic, and
  15 **visceral** ports carrying gut, metabolic and cardiorespiratory afference
  from IHM-1's physiology engine at fibre-class-resolved delays spanning 9.2 ms
  (vagal A-beta, gastric volume) to 507.8 ms (vagal C, the same meal's nutrient
  content).
- **Five-modality NeuralBench stack-up vs. Meta FAIR's Universal Brain Model** ([`docs/NEURALBENCH.md`](docs/NEURALBENCH.md) · [LaTeX PDF report](paper/ibm1_neuralbench_report.pdf)). One shared 84-node MNI305 biophysical substrate (**17.06M** shared params; **22.76M** total across all 5 projections, pretrained jointly for 1,200 steps / 31.3 min on 1× GB10) materialized into all five NeuralBench v0.5.0 modalities (`neuralbench_{eeg,meg,ieeg,fmri,fnirs}`, 45 validated materializations) and evaluated head-to-head across 19 tasks (3 seeds `[33, 34, 35]`) on identical splits against Meta's released `UniversalBrain-Base` (85M encoder, 113.1k pretraining hours), rival single-modality FMs (`CBraMod`, `LaBraM`, `REVE`, `PopT`, `GeoNIRS`), and task-specific classics:

  | Task | **IBM-1** | UBM-Base | CBraMod | LaBraM | REVE | PopT | GeoNIRS | SimpleConv | EEGNet | EEGConf. | CTNet | FmriMlp | FmriLin. | fNIRS-T | fNIRS-CNN | fNIRSNet |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | EEG / `mismatch_negativity` | 7.9 | **16.3** | 14.0 | 14.7 | — | — | — | 12.3 | 13.9 | 0.6 | — | — | — | — | — | — |
  | EEG / `dementia_diagnosis` | 19.8 | 28.0 | 10.3 | 8.1 | — | — | — | **41.4** | 25.9 | 7.1 | — | — | — | — | — | — |
  | EEG / `mental_arithmetic` | **47.2** | 36.3 | 35.1 | 31.8 | — | — | — | 12.7 | 0.2 | 18.3 | — | — | — | — | — | — |
  | EEG / `p3` | 24.5 | **31.1** | 26.9 | 30.4 | — | — | — | 23.0 | 22.9 | 13.4 | — | — | — | — | — | — |
  | EEG / `lrp` | 36.6 | 49.7 | 46.9 | **50.4** | — | — | — | 46.0 | 41.8 | 6.5 | — | — | — | — | — | — |
  | EEG / `mental_imagery` | 2.8 | **11.0** | 0.7 | 1.4 | — | — | — | 3.9 | 9.0 | 8.4 | — | — | — | — | — | — |
  | EEG / `n170` | 23.0 | 34.4 | 32.0 | **35.6** | — | — | — | 31.3 | 30.9 | 6.7 | — | — | — | — | — | — |
  | *EEG Mean (6 categories)* | 21.0 | **28.9** | 22.5 | 23.5 | — | — | — | 25.4 | 22.2 | 7.5 | — | — | — | — | — | — |
  | MEG / `go_nogo` | -0.5 | **25.4** | — | — | 20.4 | — | — | — | 4.2 | 1.8 | — | — | — | — | — | — |
  | MEG / `p3` | 26.4 | **48.5** | — | — | 25.7 | — | — | — | 26.1 | 14.7 | — | — | — | — | — | — |
  | *MEG Mean* | 12.9 | **37.0** | — | — | 23.0 | — | — | — | 15.2 | 8.2 | — | — | — | — | — | — |
  | iEEG / `attention_direction` | 5.1 | **23.7** | — | — | — | 8.5 | — | — | 7.7 | 16.7 | 13.4 | — | — | — | — | — |
  | fMRI / `adhd_diagnosis` | -6.7 | **6.7** | — | — | — | — | — | — | — | — | — | -6.7 | -13.3 | — | — | — |
  | fMRI / `sex` | 0.0 | **4.2** | — | — | — | — | — | — | — | — | — | -16.7 | -4.2 | — | — | — |
  | fMRI / `task_rest` | 96.3 | **97.6** | — | — | — | — | — | — | — | — | — | 96.0 | 95.7 | — | — | — |
  | fMRI / `face_perception` | 84.4 | **92.8** | — | — | — | — | — | — | — | — | — | 90.2 | 87.2 | — | — | — |
  | fMRI / `visual_category` | 78.5 | **88.6** | — | — | — | — | — | — | — | — | — | 80.6 | 80.1 | — | — | — |
  | *fMRI Mean* | 41.0 | **49.4** | — | — | — | — | — | — | — | — | — | 39.5 | 38.7 | — | — | — |
  | fNIRS / `audiovisual_stimulus` | 23.6 | **26.0** | — | — | — | — | 13.6 | — | — | — | — | — | — | 25.7 | 10.5 | 4.7 |
  | fNIRS / `auditory_stimulus` | 10.2 | 18.5 | — | — | — | — | 0.0 | — | — | — | — | — | — | 12.9 | 5.8 | **19.8** |
  | fNIRS / `stroke_diagnosis` | 16.1 | 34.3 | — | — | — | — | 28.5 | — | — | — | — | — | — | **37.3** | 15.0 | -1.0 |
  | fNIRS / `motor_execution` | 2.8 | 20.4 | — | — | — | — | 3.0 | — | — | — | — | — | — | 24.8 | 24.6 | **28.5** |
  | *fNIRS Mean* | 11.9 | 25.7 | — | — | — | — | 12.8 | — | — | — | — | — | — | **27.2** | 15.9 | 13.2 |
  | **5-Modality Mean (19 tasks)** | 18.4 | **32.9** | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

  Normalized NeuralBench scores (`0 = Dummy`, `100 = Perfect`, 3 seeds `[33, 34, 35]`, highest per row bolded; interactive table & charts live at [super-cognition-labs.github.io/IBM-1/#neuralbench](https://super-cognition-labs.github.io/IBM-1/#neuralbench)). Expanding EEG from 2 to 7 tasks across 6 of 7 NeuralBench categories (`Audition & language`, `Clinical`, `Executive function`, `Motor`, `States`, `Vision`) overturned the initial 2-task EEG lead over `UBM-Base AP-FT`: `IBM-1 AP-FT` (**21.0**) still wins `Executive function` (**35.9** vs **33.7**, including #1 on `mental_arithmetic` at **47.2**), while `IBM-1 (Scratch)` (**23.9**) edges past `LaBraM` (**23.5**), `CBraMod` (**22.5**), and `EEGNet` (**22.2**) — showing that 31 min of 5-modality pretraining is not yet enough to beat from-scratch initialization on short-latency ERPs (`n170`, `lrp`, `mmn`, `p3`). Across all 5 modalities (19 tasks), Meta's 113k-hour pretraining holds a clear macro lead (**32.9** vs **19.9** `No-Dynamics` / **18.4** `Shared AP-FT`).
- **Two claims we could not reproduce.** A shared-parameter fit across four EEG
  corpora was *falsified* under controlled placebos, and the obvious explanation —
  differing electrode montages — was eliminated: a deliberately scrambled montage
  assignment absorbed as much disagreement as the correct one.

## What this is *not* claiming

Stated plainly, because the next report has to be consistent with this one:

- **retrieval, not reconstruction** — the visual result above is discrimination.
  Waveform regression on the same data peaks at skill **+0.011**; speech→MEG peaks
  at **+0.036**. Those are the ceilings, and no head here beats them.
- **no video generation** — predictions reproduce frame statistics, not content
- **single-seed** — nothing here is replicated across seeds
- **11 minutes of video** — data, not compute, binds the self-supervised milestone

**Ten** confident internal results have been overturned by measurement so far, and
[`docs/LOG.md`](docs/LOG.md) keeps the ledger with the check that caught each one.
They share a shape: a quantity computed correctly and then compared against the
wrong thing — the wrong population, the wrong units, the wrong split, or no
baseline. Not one was a modelling error. The worst was a loss computed in the
wrong units that flattered itself by 280× while never beating a zero baseline; the
largest was an image-EEG pairing that was 99.94% wrong and produced three hours of
confident negative results about a corpus that was fine.

**`ibm/evaluate.py` reports every metric as skill against explicit baselines,
including trivial ones, because a trivial baseline is what caught the worst of
them.**

## Layout

```
ibm/            the declaration: fields, anatomy, topologies, processes, registry
  evaluate.py   baselines, contiguous splits, materialisation profiles
  curriculum.py the training DAG, with gates as predicates
scripts/        materialisation, fitting, training, acquisition, evaluation
docs/           ARCHITECTURE · DYNAMICS · ONTOLOGY · EMBODIMENT · CURRICULUM ·
                TRAINING · PROGRAMME · LOG · EVIDENCE · STATE · RELEASE · NEURALBENCH
paper/          ibm1_neuralbench_report.tex & compiled LaTeX PDF report
data/sources/   601 source cards; payloads under raw/ (gitignored)
```

Start with [`docs/PROGRAMME.md`](docs/PROGRAMME.md) — state, compute and
trajectory — then [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the four
primitives.

## Weights

Checkpoints publish to **[jacob-valdez/ibm-1](https://huggingface.co/jacob-valdez/ibm-1)**
with a naming schema that records substrate size, dynamics revision and the exact
commit of the ontology they were trained against, so any result is reproducible
against the declaration that produced it:

```
ibm1.m-av.s250k.e128.k48.dyn-r4.obj-av.vw1.step012000.git-6ed3d27
```

## Data

Corpora are catalogued as cards naming the origin the data actually came from — an
OpenNeuro accession, a DOI, an OSF node. Payloads live under `data/sources/*/raw`
and are never committed. Cards that describe a *class* of resource rather than a
dataset say so; artefacts synthesised by the programme are credited as authored;
entries named in a specification and never obtained are marked aspirational.

Datasets carrying attribution requirements record them in their card —
including [THINGS](https://osf.io/jum2f/) (Hebart et al., PLoS ONE 2019;
Stoinski et al., Behav Res 2024), whose images are used for research under a
non-commercial licence and are neither redistributed nor altered.
