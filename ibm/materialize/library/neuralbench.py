"""materializations for all five modalities of NeuralBench.

    M = materialize(R, r, B, F, A, T, P)

NeuralBench (Banville et al., 2026) evaluates brain models across five recording
devices — scalp EEG, MEG, intracranial EEG (iEEG: sEEG, ECoG, DBS), functional
MRI (fMRI BOLD), and functional near-infrared spectroscopy (fNIRS) — spanning
74 cognitive, physiological, and clinical tasks across seven categories (Vision,
Audition & language, Motor, Executive function, States, Clinical, Traits).

Meta's Universal Brain Model unifies these five devices inside one masked
autoencoder transformer with per-device tokenizers and MNI position embeddings.
IBM-1 makes a different structural bet: every modality is a *projection* of one
shared biophysical implicit brain substrate (cortical hierarchy + subcortical
nuclei + declared conduction delays and divisive E/I dynamics), differing only
in the observation operator, spatial resolution r(q), and temporal band B(q)
that the instrument physics justifies.

Every entry here is a lazy materialization of the one registry — none declares
a new field, topology, or process.  The executable PyTorch materializers that
bind these five requests to the shared `ImplicitBrainSubstrate` live in
`ibm.neuralbench`.
"""

from __future__ import annotations

from ibm.materialize.library import NamedModel, register, res, rule, subcortex
from ibm.materialize.request import (
    Budget,
    DeviceSpec,
    MaterializationRequest,
    SubjectSpec,
    Window,
)
from ibm.vocabulary import (
    Band,
    Near,
    OnSupport,
    sel,
)

# bands matching NeuralBench's device preprocessing and tissue physics
#: scalp EEG on NeuralBench: 0.1-75 Hz band-pass, 50/60 Hz notch, 200 Hz.
NB_EEG_BAND = Band(0.1, 75.0)
#: MEG on NeuralBench: 0.1-75 Hz (magnetometers + gradiometers), 200 Hz.
NB_MEG_BAND = Band(0.1, 75.0)
#: intracranial EEG on NeuralBench: 0.1-200 Hz (captures high-gamma 70-150 Hz), 500 Hz.
NB_IEEG_BAND = Band(0.1, 200.0)
#: fMRI BOLD on NeuralBench: 1 Hz grayordinates / surface, hemodynamic low-pass <= 0.25 Hz.
NB_FMRI_BAND = Band(0.0, 0.25)
#: neural envelope driving hemodynamic coupling in fMRI / fNIRS.
NB_HEMO_DRIVE = Band(0.0, 0.5)
#: fNIRS on NeuralBench: 0.01-0.5 Hz optical hemoglobin (HbO/HbR) at 5 Hz.
NB_FNIRS_BAND = Band(0.01, 0.5)


NEURALBENCH_EEG = register(NamedModel(
    id="neuralbench_eeg",
    doc="""whole-brain scalp EEG decoding materialization for NeuralBench-EEG.

    projects arbitrary scalp montages (3 to 256 channels, keyed by 3D MNI305
    coordinates) through a skull-smoothed volume-conduction inverse kernel onto
    the shared implicit cortical-subcortical substrate (`ImplicitBrainSubstrate`),
    evolving E/I population dynamics and cortico-cortical / thalamo-cortical
    coupling across 0.1-75 Hz.

    **why r(q) is spatially broad.**  skull conductivity is ~1/80 of cortex and
    CSF, smearing potentials over centimetres; a 6 mm cortical sheet and 8 mm
    subcortical partition capture every spatial mode a scalp array can resolve
    while the shared substrate carries the full hierarchy of timescales.

    **how it differs from Universal Brain Model.**  rather than attending
    directly across independent electrode patches, sensor patches are projected
    into canonical MNI brain parcels with a broad radial volume-conduction
    kernel, evolved through shared continuous-time E/I dynamics with divisive
    sparsity inhibition and anatomical tract coupling, and read back into
    spatio-temporal tokens for NeuralBench's attentive probe / AP-FT head.""",
    request=MaterializationRequest(
        name="neuralbench-eeg",
        targets=(
            sel("neural.exc.activity", band=NB_EEG_BAND),
            sel("device.contact_potential", band=NB_EEG_BAND),
            sel("electromagnetic.potential", band=NB_EEG_BAND),
        ),
        regions=(
            ("cortex", OnSupport("cortical_surface")),
            ("subcortex", subcortex()),
            ("conductor", OnSupport("head_volume")),
        ),
        resolution=res(
            rule(Near("eeg", 20.0), 2.0, NB_EEG_BAND),
            rule(OnSupport("head_volume"), 3.0, NB_EEG_BAND),
            rule(OnSupport("cortical_surface"), 6.0, NB_EEG_BAND),
            default_mm=8.0,
            default_band=NB_EEG_BAND,
        ),
        fields=("neural", "electromagnetic", "material", "device"),
        anatomy=("cortical_areas", "thalamic_nuclei"),
        topologies=(
            "cortical_surface",
            "cortical_association",
            "tractometric",
            "electromagnetic",
            "device_coupling",
        ),
        processes=(
            "local_excitation",
            "local_inhibition",
            "lateral_cortical_propagation",
            "cortical_association_propagation",
            "thalamocortical_coupling",
            "em_generation",
            "em_coupling",
            "device_coupling",
        ),
        observations=("eeg",),
        devices=(
            DeviceSpec(
                "eeg",
                "sensor_array",
                "eeg_cap",
                "observe",
                n_elements=64,
                note="arbitrary scalp EEG montage (3-256 ch) in MNI305 coordinates",
            ),
        ),
        subject=SubjectSpec(
            id="template",
            note="MNI305 fsaverage projection across heterogeneous cohorts",
        ),
        window=Window(n=1600, dt=5e-3),  # 8 s at 200 Hz (0.5 s patches)
        bands=(
            ("neural", NB_EEG_BAND),
            ("electromagnetic", NB_EEG_BAND),
            ("device", NB_EEG_BAND),
        ),
        budget=Budget(max_state_variables=350_000),
    ),
    fit_sources=("erp-core", "sleep-edfx", "eegmmidb", "mne-sample"),
    eval_sources=("things-eeg2", "bci-competition-datasets", "erp-core"),
    teachers=("eegpt", "labram"),
    negative_controls=("bwin-000-synthetic-scaffold", "example-published-study"),
    constrained=(
        "large-scale cortical evoked topographies (P300, N170, N400, MMN, ERN, LRP) "
        "and macroscopic oscillatory power (delta through low gamma)",
        "vigilance and sleep-stage state trajectories via thalamo-cortical coupling",
        "cross-subject cortical-parcel representations aligned through MNI305 positions",
    ),
    prior_dominated=(
        "deep subcortical and sulcal-depth localization, where scalp lead fields "
        "are nearly degenerate",
        "individual skull conductivity and CSF thickness when no subject T1 exists",
        "high-gamma (>75 Hz) activity, excluded by scalp EMG and anti-aliasing",
    ),
))


NEURALBENCH_MEG = register(NamedModel(
    id="neuralbench_meg",
    doc="""whole-brain MEG decoding materialization for NeuralBench-MEG.

    projects magnetometer and gradiometer arrays (CTF, Elekta/MEGIN, KIT —
    keyed by 3D MNI305 sensor position, orientation, and coil type) onto the
    same shared `ImplicitBrainSubstrate` as `neuralbench_eeg`.

    **why r(q) sharpens on cortex relative to EEG.**  bone is magnetically
    transparent (uniform permeability), so the spatial point-spread kernel is
    tighter (~30 mm vs ~45 mm for EEG) and cortical sulcal walls resolve at
    4 mm rather than 6 mm, while the extracerebral head volume needs less
    refinement because the magnetic lead field barely depends on skull
    conductivity.""",
    request=MaterializationRequest(
        name="neuralbench-meg",
        targets=(
            sel("neural.exc.activity", band=NB_MEG_BAND),
            sel("electromagnetic.bfield", band=NB_MEG_BAND),
            sel("device.contact_potential", band=NB_MEG_BAND),
        ),
        regions=(
            ("cortex", OnSupport("cortical_surface")),
            ("subcortex", subcortex()),
        ),
        resolution=res(
            rule(OnSupport("cortical_surface"), 4.0, NB_MEG_BAND),
            rule(OnSupport("head_volume"), 6.0, NB_MEG_BAND),
            default_mm=8.0,
            default_band=NB_MEG_BAND,
        ),
        fields=("neural", "electromagnetic", "device"),
        anatomy=("cortical_areas", "thalamic_nuclei"),
        topologies=(
            "cortical_surface",
            "cortical_association",
            "tractometric",
            "electromagnetic",
            "device_coupling",
        ),
        processes=(
            "local_excitation",
            "local_inhibition",
            "lateral_cortical_propagation",
            "cortical_association_propagation",
            "thalamocortical_coupling",
            "em_generation",
            "em_coupling",
            "device_coupling",
        ),
        observations=("meg",),
        devices=(
            DeviceSpec(
                "meg",
                "sensor_array",
                "meg_head",
                "observe",
                n_elements=306,
                note="magnetometers and planar/axial gradiometers in MNI305 with orientation",
            ),
        ),
        subject=SubjectSpec(
            id="template",
            note="head-to-fsaverage MNI305 sensor coordinates across MEG scanners",
        ),
        window=Window(n=1600, dt=5e-3),  # 8 s at 200 Hz
        bands=(
            ("neural", NB_MEG_BAND),
            ("electromagnetic", NB_MEG_BAND),
            ("device", NB_MEG_BAND),
        ),
        budget=Budget(max_state_variables=400_000),
    ),
    fit_sources=("mne-sample", "meg-masc", "libribrain", "omega"),
    eval_sources=("wand-cubric", "armeni-audiobook-meg", "sarvas-closed-forms"),
    teachers=("meg-gpt",),
    negative_controls=("bwin-000-synthetic-scaffold", "example-published-study"),
    constrained=(
        "tangential sulcal-wall currents in auditory, visual, and sensorimotor cortex "
        "with millisecond latency precision",
        "speech, tone-mismatch (MMN), visual-evoked, and motor-preparation dynamics "
        "sharing the same cortical substrate constrained by EEG",
    ),
    prior_dominated=(
        "strictly radial gyral-crown dipoles, which sit near the magnetic null space",
        "deep subcortical nuclei (SNR falls rapidly with sensor distance)",
    ),
))


NEURALBENCH_IEEG = register(NamedModel(
    id="neuralbench_ieeg",
    doc="""intracranial EEG (sEEG, ECoG, DBS) decoding materialization for NeuralBench-iEEG.

    projects sparse, patient-specific intracranial contact layouts (3D MNI
    coordinates + anatomical region and contact type where available) into the
    shared `ImplicitBrainSubstrate` via a sharp millimetre-scale local inverse
    kernel (~12 mm) and a broadband 0.1-200 Hz temporal encoder that explicitly
    resolves high-gamma (70-150 Hz) power alongside lower-frequency LFP phases.

    **why r(q) is graded around the implanted contacts.**  intracranial contacts
    bypass the skull and sample local field potentials whose amplitude decays
    over millimetres; fine 1 mm resolution near each contact and 8 mm global
    coupling across the rest of the shared brain substrate matches the physics
    of sparse invasive coverage.""",
    request=MaterializationRequest(
        name="neuralbench-ieeg",
        targets=(
            sel("neural.exc.activity", band=NB_IEEG_BAND),
            sel("electromagnetic.potential", band=NB_IEEG_BAND),
            sel("device.contact_potential", band=NB_IEEG_BAND),
        ),
        regions=(
            ("cortex", OnSupport("cortical_surface")),
            ("subcortex", subcortex()),
        ),
        resolution=res(
            rule(Near("ieeg", 10.0), 1.0, NB_IEEG_BAND),
            rule(OnSupport("cortical_surface"), 5.0, NB_IEEG_BAND),
            default_mm=8.0,
            default_band=NB_IEEG_BAND,
        ),
        fields=("neural", "electromagnetic", "device"),
        anatomy=(
            "cortical_areas",
            "thalamic_nuclei",
            "hippocampal_subfields",
            "bg_territories",
        ),
        topologies=(
            "cortical_surface",
            "cortical_association",
            "tractometric",
            "local",
            "electromagnetic",
            "device_coupling",
        ),
        processes=(
            "local_excitation",
            "local_inhibition",
            "lateral_cortical_propagation",
            "cortical_association_propagation",
            "thalamocortical_coupling",
            "em_generation",
            "em_coupling",
            "device_coupling",
        ),
        observations=("ieeg", "ecog"),
        devices=(
            DeviceSpec(
                "ieeg",
                "implanted_array",
                "subject_t1",
                "observe",
                n_elements=128,
                note="patient-specific sEEG shafts, subdural ECoG grids, or DBS leads in MNI",
            ),
        ),
        subject=SubjectSpec(
            id="template",
            note="MNI-registered contact coordinates across surgical patients",
        ),
        window=Window(n=4000, dt=2e-3),  # 8 s at 500 Hz
        bands=(
            ("neural", NB_IEEG_BAND),
            ("electromagnetic", NB_IEEG_BAND),
            ("device", NB_IEEG_BAND),
        ),
        budget=Budget(max_state_variables=400_000),
    ),
    fit_sources=(
        "mni-open-ieeg-atlas",
        "kai-miller-ecog-library",
        "chang-lab-ecog-cv-syllables",
    ),
    eval_sources=("clinical-ieeg-archives", "task-ieeg-propagation-fields"),
    negative_controls=("bwin-000-synthetic-scaffold", "example-published-study"),
    constrained=(
        "local broadband LFP and high-gamma (70-150 Hz) envelopes within ~1 cm of "
        "implanted contacts (motor pose/force, speech syllables, visual N170, HFO/ictal events)",
        "cross-patient anatomical alignment in MNI space via the shared parcel substrate",
    ),
    prior_dominated=(
        "unimplanted lobes and hemispheres, which are inferred only through the "
        "shared substrate's structural and learned cortico-cortical coupling",
        "single-unit spiking phase beyond 200 Hz",
    ),
))


NEURALBENCH_FMRI = register(NamedModel(
    id="neuralbench_fmri",
    doc="""whole-brain fMRI BOLD decoding materialization for NeuralBench-fMRI.

    maps 1 Hz BOLD time series on fsaverage5 / fsLR 91k grayordinates (or MNI
    parcellations) through an explicit inverse hemodynamic deconvolution
    operator (reversing the slow Balloon-Windkessel neurovascular filter) into
    the exact same 84-node canonical cortical + subcortical `ImplicitBrainSubstrate`
    shared with EEG, MEG, iEEG, and fNIRS.

    **spatially fine, temporally narrow.**  fMRI resolves whole-brain cortical
    and subcortical parcels at ~2 mm while blood dynamics cut off above 0.25 Hz;
    deconvolving BOLD into the shared slow neural envelope lets fMRI constrain
    the same macro-anatomical cortical hierarchy that fast electrophysiology
    probes at millisecond resolution.""",
    request=MaterializationRequest(
        name="neuralbench-fmri",
        targets=(
            sel("blood.bold", band=NB_FMRI_BAND),
            sel("neural.exc.activity", band=NB_HEMO_DRIVE),
        ),
        regions=(
            ("cortex", OnSupport("cortical_surface")),
            ("subcortex", subcortex()),
        ),
        resolution=res(
            rule(OnSupport("cortical_surface"), 2.0, NB_FMRI_BAND),
            rule(OnSupport("tissue"), 3.0, NB_FMRI_BAND),
            default_mm=4.0,
            default_band=NB_FMRI_BAND,
        ),
        fields=("neural", "blood", "metabolic", "device"),
        anatomy=(
            "cortical_areas",
            "thalamic_nuclei",
            "hippocampal_subfields",
            "bg_territories",
            "cerebellar_lobules",
            "vascular_territories",
        ),
        topologies=(
            "cortical_surface",
            "cortical_association",
            "tractometric",
            "vascular",
            "metabolic_exchange",
            "device_coupling",
        ),
        processes=(
            "local_excitation",
            "local_inhibition",
            "lateral_cortical_propagation",
            "cortical_association_propagation",
            "neurovascular_coupling",
            "vascular_flow",
            "bold_formation",
            "device_coupling",
        ),
        observations=("bold",),
        devices=(
            DeviceSpec(
                "scanner",
                "scanner_element",
                "mni152",
                "observe",
                n_elements=407,
                note="fsLR 91k grayordinates / fsaverage5 surface / 407 Glasser+subcortical parcels at 1 Hz",
            ),
        ),
        subject=SubjectSpec(
            id="template",
            note="fMRIPrep fsaverage5 / fsLR 32k surface-aligned cohorts",
        ),
        window=Window(n=16, dt=1.0),  # 16 s at 1 Hz
        bands=(
            ("blood", NB_FMRI_BAND),
            ("neural", NB_HEMO_DRIVE),
            ("device", NB_FMRI_BAND),
        ),
        budget=Budget(max_state_variables=500_000),
    ),
    fit_sources=("hcp-young-adult", "hcp-movie-7t", "ibc-ds000244"),
    eval_sources=("abide", "adhd-200", "adni", "cneuromod-things"),
    teachers=("haemodynamic-model-families",),
    negative_controls=("bwin-000-synthetic-scaffold", "example-published-study"),
    constrained=(
        "whole-brain cortical and subcortical spatial activity patterns across visual, "
        "language, motor, executive, affective, and functional-connectivity tasks",
        "slow (<=0.25 Hz) regional co-fluctuations and resting-state network topology",
    ),
    prior_dominated=(
        "sub-second neural timing and oscillatory phase (low-passed by the HRF)",
        "vessel-level venous draining biases beyond the 2-3 mm parcel scale",
    ),
))


NEURALBENCH_FNIRS = register(NamedModel(
    id="neuralbench_fnirs",
    doc="""optical fNIRS decoding materialization for NeuralBench-fNIRS.

    projects paired HbO and HbR hemoglobin concentration time series (5 Hz,
    0.01-0.5 Hz, source-detector pairs > 15 mm in MNI305 space) through a
    diffuse optical banana-kernel sensitivity operator onto superficial gyral
    crowns of the shared `ImplicitBrainSubstrate`, with explicit optical-to-neural
    hemodynamic deconvolution matching `neuralbench_fmri`.

    **why extracerebral head layers matter.**  near-infrared photons traverse
    scalp and skull twice before reaching superficial cortex (~15 mm banana
    depth, 10-20 mm lateral spread), so resolution prioritizes the extracerebral
    path (1 mm) and gyral crowns (5 mm) while deep sulci and subcortex remain
    prior-dominated through the shared substrate.""",
    request=MaterializationRequest(
        name="neuralbench-fnirs",
        targets=(
            sel("blood.oxygenation", "blood.deoxyhemoglobin", band=NB_FNIRS_BAND),
            sel("neural.exc.activity", band=NB_HEMO_DRIVE),
        ),
        regions=(
            ("scalp_layers", OnSupport("head_volume")),
            ("gyral_crowns", OnSupport("cortical_surface")),
        ),
        resolution=res(
            rule(Near("optodes", 25.0), 1.0, NB_FNIRS_BAND),
            rule(OnSupport("head_volume"), 2.0, NB_FNIRS_BAND),
            rule(OnSupport("cortical_surface"), 5.0, NB_FNIRS_BAND),
            default_mm=10.0,
            default_band=NB_FNIRS_BAND,
        ),
        fields=("neural", "blood", "metabolic", "material", "device"),
        anatomy=("cortical_areas", "vascular_territories"),
        topologies=(
            "cortical_surface",
            "cortical_association",
            "vascular",
            "metabolic_exchange",
            "device_coupling",
        ),
        processes=(
            "local_excitation",
            "local_inhibition",
            "lateral_cortical_propagation",
            "cortical_association_propagation",
            "neurovascular_coupling",
            "vascular_flow",
            "bold_formation",
            "device_coupling",
        ),
        observations=("fnirs",),
        devices=(
            DeviceSpec(
                "optodes",
                "sensor_array",
                "eeg_cap",
                "observe",
                n_elements=64,
                note="HbO/HbR source-detector pairs (>=15 mm separation) at MNI305 midpoints",
            ),
        ),
        subject=SubjectSpec(
            id="template",
            note="MNI305 optode midpoint projection across heterogeneous fNIRS caps",
        ),
        window=Window(n=80, dt=0.2),  # 16 s at 5 Hz
        bands=(
            ("blood", NB_FNIRS_BAND),
            ("neural", NB_HEMO_DRIVE),
            ("device", NB_FNIRS_BAND),
        ),
        budget=Budget(max_state_variables=350_000),
    ),
    fit_sources=(
        "ds004514",
        "ds007554",
        "ds007738",
        "duncan1995-forehead-dpf",
        "prahl-haemoglobin-extinction",
        "scatterbrains",
    ),
    eval_sources=("ds000116",),
    teachers=("haemodynamic-model-families",),
    negative_controls=("bwin-000-synthetic-scaffold", "example-published-study"),
    constrained=(
        "superficial gyral-crown HbO/HbR hemodynamic responses (motor, workload, "
        "arithmetic, attention, pain, breath-hold, speech/auditory, stroke/migraine)",
        "hemodynamic onset latency, slope, and HbO/HbR anti-correlation in 0.01-0.5 Hz",
    ),
    prior_dominated=(
        "sulcal depths and subcortical structures beyond ~20 mm optical penetration",
        "unmeasured systemic scalp blood-flow fluctuations when short channels are absent",
        "fast neural oscillations above 0.5 Hz",
    ),
))


#: lookup from NeuralBench device name to its declared IBM-1 materialization.
NEURALBENCH_MODALITIES: dict[str, NamedModel] = {
    "eeg": NEURALBENCH_EEG,
    "meg": NEURALBENCH_MEG,
    "ieeg": NEURALBENCH_IEEG,
    "fmri": NEURALBENCH_FMRI,
    "fnirs": NEURALBENCH_FNIRS,
}
