# Fetal heart-rate analysis: pipeline and reporting guide

This guide describes the comparison workflow implemented in **fhr-yongyi-demodulation**, as inspected on 2026-11-29. It documents the active `analyze.main` workflow, not every experimental function in the repository. Model choices, patient selections, and windows remain configurable; the settings saved with a run take precedence over examples here.

## 1. Research objective and scope

The experiment compares nine ways to estimate fetal heart rate from abdominal fiber recordings against a reference derived from the recorded NST microphone audio. They comprise **six conventional DSP configurations and three deep-learning pipelines**. Calling these “six linear and three nonlinear methods” would be inaccurate: envelope magnitude extraction and beat detection are nonlinear operations too.

All nine use shared HR plotting and reporting code. They do **not** all use identical input channels, filtering, model preprocessing, or beat detectors. Results compare complete pipelines, rather than isolating neural-network architecture alone.

The reference is an automatically detected microphone beat sequence, not necessarily independently adjudicated ground truth. In these standard runners, hand-marked `mic_beats.npy` files are not selected: that option requires passing `data_dir` to `sot_beats`, which these runners do not do.

## 2. Running and configuring an experiment

From this checkout, after installing its Poetry environment:

```sh
poetry run main
```

Edit [src/analyze/main.py](src/analyze/main.py):

| Setting | Meaning |
|---|---|
| `batch_all_patients` | `True`: iterate through `list_of_patients`; `False`: use `PATIENT`. |
| `list_of_patients = list(PATIENT_DEMOD)` | Include every active dictionary entry; commented-out entries are excluded. |
| `PATIENT_DEMOD` | Maps a patient ID to a specialized fiber, bandpass bounds, and optional analysis window. |
| `WINDOW` | Fallback interval when a dictionary entry has no window. |
| `DATA_ROOT`, `DATA_DIR` | Batch recordings are under `DATA_ROOT / patient`; single mode uses `DATA_DIR`. |
| `FUNET_MODEL` | One version per run, currently `funet-v74`; `funet-v29` is also available locally. |
| `FUNET_FIBERS` | Ordered FUNet input channels; currently `1B`, `2A`, `2B`. |
| `RUN_FUNET`, `RUN_NEOSSNET`, `RUN_TSLNET` | Independently enable the three model pipelines. |
| `RUN_DEMODULATION` | Enable both DSP configurations, each producing three methods: six rows total. |
| `DEMOD_LOWPASS_HZ` | Complex-baseband low-pass cutoff, currently 25 Hz. |
| `TABLE_REFERENCE` | `raw` or `corrected`, applied consistently to all three summary tables. |

An entry has either of these forms:

```python
"PT17": ("1B", (210, 230), (0, 1200)),  # explicit window in seconds
"PT18_2": ("2D", (195, 215)),           # global WINDOW
```

A patient's resolved window is used by **all enabled methods**, including the fixed control and ML models, in either run mode. Finite bounds satisfying `0 <= start < end` are required. Requested bounds do not manufacture missing samples. Table headers show requested intervals; actual sampled spans can be shorter.

Flags must be Python booleans, not strings such as `"False"`. Settings are loaded when the process starts: editing the file during a running batch does not reconfigure that process.

## 3. Inputs and reference preparation

The standard fiber loader reads timestamped NumPy arrays:

| File/channel | Role |
|---|---|
| `ps4000.npy`, column 0 | First bundle timestamps |
| `ps4000.npy`, column 1 | Chest channel |
| `ps4000.npy`, column 2 | Abdominal fiber `1B` |
| `ps3000a.npy`, column 0 | Second bundle timestamps |
| `ps3000a.npy`, columns 1–4 | Abdominal fibers `2A`, `2B`, `2C`, `2D` |
| `microphone.wav` | Recorded fetal NST acoustic reference |
| `pvs.npy` | PPG input used by the standard reference loader for maternal reference processing |
| `nst_dropouts.csv` | Optional reference timestamp correction log |

Sampling rates come from the data; the fiber recordings are typically around 5 kHz. Loading the fibers itself does not apply a universal denoising filter.

The standard reference chain is:

1. `load_sot()` loads PPG and microphone data. PPG is bandpassed at 0.7–4 Hz; microphone audio is bandpassed at 190–220 Hz using the loader's Chebyshev-I filter.
2. Select the patient's window.
3. `sot_beats(v7_beat_detector, ...)` applies its additional 190–220 Hz microphone bandpass and runs v7 for fetal beats. Maternal PPG detection is separate.
4. Reporting creates original and dropout-corrected copies of the fetal reference timestamps.

The loader contains an older microphone transient-suppression expression that is commented out. Active transient suppression for the fetal reference occurs inside v7; comments alone should not be interpreted as active processing.

### Dropout correction

[src/analyze/drift.py](src/analyze/drift.py) reads `time_s` and `seconds_lost`. For each detected reference beat, it adds the cumulative seconds lost at or before its nominal timestamp:

```text
corrected reference time = nominal reference time + cumulative recorded loss
```

Missing or empty logs leave timestamps unchanged. Malformed logs can fail a run. Log presence is not a guarantee that its entries are valid.

Correction happens **after reference detection and before HR computation**. It does not re-detect beats, fill lost audio, change fiber predictions, or shift them to maximize correlation. Reference beat counts are unchanged by the timestamp shift. Reference waveform timestamps themselves are not rewritten. Cropping precedes correction, so corrected beats can move beyond the nominal requested window; HR comparison uses the overlapping HR span.

## 4. The nine comparison rows

There are two single-fiber DSP configurations:

- **Control:** always fiber `1B`, bandpass **200–230 Hz**.
- **Specialized:** the selected fiber and band from that patient's `PATIENT_DEMOD` entry.

Each produces three outputs. The selected specialized pair does **not** change the ML input channels.

| # | Pipeline | Input and processing after window selection | Fetal detector |
|---|---|---|---|
| 1 | Bandpass, control | `1B` → 200–230 Hz bandpass | Standard v7 |
| 2 | Bandpass, specialized | Selected fiber → selected bandpass | Standard v7 |
| 3 | Envelope-aware, control | Control bandpass → carrier demodulation → amplitude | Envelope-aware v7 |
| 4 | Envelope-aware, specialized | Specialized bandpass → carrier demodulation → amplitude | Envelope-aware v7 |
| 5 | Non-aware, control | Control bandpass → carrier demodulation → amplitude | Standard v7 |
| 6 | Non-aware, specialized | Specialized bandpass → carrier demodulation → amplitude | Standard v7 |
| 7 | FUNet | Ordered three-fiber input → checkpoint-specific preprocessing → beat activity | v2 |
| 8 | NeoSSNet v12 | `1B`, pre-bandpass → waveform separation → post-bandpass | Standard v7 |
| 9 | TSLNet v9 | Ordered three-fiber input → model preprocessing → beat activity | Standard v7 |

The printed order groups the DSP rows by detector type, then lists the three ML methods. Disabling a method group removes its rows from the R/MAE tables.

### 4.1 Bandpass and demodulation: step by step

[src/analyze/demodulation_runner.py](src/analyze/demodulation_runner.py) executes this sequence separately for control and specialized settings:

1. Prepare reference beats and load/window the fiber data.
2. Select the configured abdominal fiber; reject missing fibers, nonfinite samples, very short input, or invalid frequency bounds.
3. Apply the fourth-order Butterworth bandpass.
4. Keep that waveform for the bandpass-only branch.
5. Form its complex analytic signal using the Hilbert transform.
6. Estimate a carrier from the slope of unwrapped phase. The phase fit excludes edge regions and low-amplitude samples (defaults: 0.5-second edges and the lowest amplitude quartile, subject to implementation fallback for short data).
7. Mix down by the estimated carrier and apply the same fourth-order, zero-phase low-pass to the real and imaginary components.
8. Estimate residual phase slope, adjust the carrier, and perform the second mix-down/filter pass.
9. Compute amplitude `A(t) = abs(baseband)`, retaining the input's time axis.
10. Detect beats in the bandpassed waveform with standard v7, and in the amplitude with both standard and envelope-aware v7.
11. Send each result to the same `report_hr()` stage used by the models.

“Envelope-aware” means the detector knows its input is already an amplitude envelope. It does not mean reference-aware or dropout-aware. “Non-aware” deliberately passes the demodulated amplitude through the ordinary waveform-oriented feature extraction for comparison.

The runner constructs the envelope even when producing the bandpass result, but the bandpass detector consumes the retained bandpassed waveform, not the envelope. All three branches form one job; a failure can stop later branches of that configuration.

### 4.2 FUNet: step by step

1. Load/window fibers and stack the configured channels in order, trimming to their common sample count.
2. Resolve the selected checkpoint and matching config. v29 uses `fetal-config.yaml`; v74 uses `config.yaml`.
3. In the model inference code, resample to the shared model rate, normalize in training-crop-sized blocks, and apply the config's deterministic preprocessing.
4. Compute a log-power spectrogram, including any configured frequency crop.
5. Run inference in training-sized windows, assemble the beat-activity output, and map it to the native time axis.
6. Apply **v2** to the predicted activity.
7. Run shared HR reporting.

There is no active additional bandpass before `use_funet` in the standard runner, and no post-model acoustic bandpass. This does not mean the model has no preprocessing: its inference routine and checkpoint configuration govern that processing. Only one FUNet version runs per invocation of `main()`.

### 4.3 NeoSSNet: step by step

1. Load/window fibers and apply a 190–220 Hz abdominal Butterworth bandpass.
2. Select fiber `1B`.
3. Run `tuned-model-v12` waveform separation. Long signals are processed in contiguous chunks of at most 30 seconds; the model helper handles resampling to its model rate and back.
4. Keep the separated heart waveform (internal output key `"1"`), discarding the lung output for this comparison.
5. Apply a 190–210 Hz post-model abdominal bandpass.
6. Run standard v7 on the resulting waveform.
7. Run shared HR reporting.

This is waveform separation followed by detection, unlike the direct beat-activity outputs from FUNet and TSLNet. The separated “heart” signal is not automatically proof of fetal specificity.

### 4.4 TSLNet: step by step

1. Load/window the ordered three-fiber input, currently the runner defaults `1B`, `2A`, `2B`.
2. Load the v9 head and configured TimesFM backbone; the backbone must be available in the model cache or downloadable.
3. Apply inference resampling, block normalization, and configured preprocessing; run windowed model inference.
4. Map the activity output back to the native fiber time axis.
5. Run **standard v7**, including its Shannon-energy feature stage, on that activity.
6. Run shared HR reporting.

TSLNet currently does **not** use the envelope-aware wrapper. Also, changing `FUNET_FIBERS` does not change TSLNet's independently defined defaults.

## 5. Beat detection and cleanup

### Standard v7

[src/analyze/hr/detect_v7.py](src/analyze/hr/detect_v7.py) implements a duration-dependent hidden semi-Markov model:

1. Suppress transients using the detector's local envelope procedure.
2. Derive a Shannon-energy envelope from the input waveform.
3. Smooth features over approximately 20 ms and interpolate to a 100 Hz feature grid.
4. Scale using the 10th and 95th percentiles and clip to `[0, 1]`.
5. Estimate cardiac period and systolic interval from autocorrelation within physiological constraints.
6. Decode the cycle `S1 → systole → S2 → diastole` using explicit duration priors and Viterbi decoding.
7. Return the decoded S1 onset times as beats.

Envelope-aware v7 keeps the same structure but replaces Shannon-energy extraction with the magnitude of the already-computed envelope. Both variants retain transient suppression, smoothing, normalization, and duration modeling.

### v2 in the FUNet runner

[src/analyze/hr/detect_v2.py](src/analyze/hr/detect_v2.py) applies Shannon energy, a 100-sample moving average, and Hilbert-envelope magnitude. It finds peaks with a physiological minimum spacing, then adjusts each peak toward the center of its half-energy lobe, constrained by neighboring peaks. Returned indices are deduplicated. The optional prominence-floor rejection is **disabled by default** in this runner.

These detectors and physiological HR gates are noise-mitigation mechanisms, not guarantees that all artifacts are removed. There is no universal automated recording-quality exclusion stage or reference-driven outlier optimization in the comparison workflow.

## 6. From beats to the R and MAE shown in plots and tables

All standard branches call [src/analyze/report_hr.py](src/analyze/report_hr.py). It generates both reference variants regardless of `TABLE_REFERENCE`.

The plot HR transform in [src/analyze/plot_hr.py](src/analyze/plot_hr.py) is:

1. Sort beat times.
2. Compute `IBI = diff(beat_times)` and `HR = 60 / IBI`; associate each value with the second beat of the interval.
3. Remove HR values outside the current fetal range, **90–280 bpm**.
4. Smooth the retained HR values using a centered moving average of up to **20 retained samples**. The implementation divides by available sample counts near edges and clamps the window for short traces.

For comparison, interpolate both smoothed traces onto a shared **4 Hz** grid over their overlapping HR span. Then compute:

```text
error(t) = fiber_HR(t) - NST_HR(t)
R        = Pearson correlation of the paired HR values
MAE      = mean(abs(error(t)))                  [bpm]
bias     = mean(error(t))                       [bpm]
SD_diff  = sample standard deviation(error(t))  [bpm; ddof=1]
```

No best-lag search is used for table R or MAE. Dropout correction and best-lag alignment are different operations.

Important current behaviors:

- The interpolation does not impose the 3-second gap rule from the separate `patient_summary.py` supplied elsewhere. It can bridge gaps between retained HR samples.
- The `_pairwise_r` helper currently emits both R and MAE only when both interpolated traces have nonzero variance. Consequently a constant trace can give `N/A` for **both**, even though MAE would be mathematically definable. This is an implementation limitation, not evidence of zero error.
- Fewer than two usable HR samples or no overlap can also make comparison statistics unavailable.
- Smoothed/interpolated points are temporally dependent; a 4 Hz grid does not provide four independent observations per second.

### Separate lag-based evaluation

`evaluation_v3.png` is an additional diagnostic. It searches HR cross-correlation lags up to ±5 seconds, using its own 50 Hz comparison grid and lighter correlation smoothing (five beats). It also performs beat matching and reports timing-based precision, recall, and F1; correct matches use a ±50 ms tolerance, with a broader ±250 ms acceptance diagnostic.

The shared runner requests 20-beat smoothing for the evaluation figure's displayed HR. Its `best_corr` and `lag_s` are saved alongside plot statistics, but **`best_corr` is not the Pearson R shown in `correlation_table.txt`**. Do not interchange these two scores.

## 7. The three summary tables

All three print at the end of the invocation and are saved in `.out/`. They summarize this invocation only. `TABLE_REFERENCE` selects the same reference variant for all three.

### Table 1: `correlation_table.txt`

Rows are enabled pipelines; columns are patients. Cells contain shared-plot Pearson R. Headers identify each patient's specialized pair and requested window; those settings do not imply that fixed-control or ML rows use the specialized pair.

### Table 2: `mae_table.txt`

The same rows and columns, with shared-plot MAE in bpm. Lower means smaller average absolute HR error on evaluated grid points. This is not an amplitude error or beat-timing error.

### Table 3: `patient_statistics.txt`

Rows are statistics; columns are patients. It describes **only the specialized bandpass branch**, not an average across the nine pipelines.

| Row | Definition |
|---|---|
| Selected fiber | Configured fiber from `PATIENT_DEMOD`; not newly optimized by reporting. |
| Selected bandpass | Configured lower/upper frequencies in Hz. |
| Analyzed sensor-overlap duration | Overlap of the available fiber-source and reference-microphone sample timestamps. It is not valid-HR coverage and does not shift waveform time with dropout correction. |
| Detected fiber/NST beats | Lengths of detector beat arrays before HR gating; these differ conceptually from post-matching evaluation counts. |
| Mean/median fiber HR | Summary of the fiber's own gated, smoothed plot HR samples. |
| Mean/median NST HR | Summary of the selected reference's own gated, smoothed plot HR samples. |
| Mean HR difference | Mean signed fiber-minus-reference difference on the common 4 Hz grid. |
| SD of HR differences | Sample SD of those paired differences, not the difference between two SDs. |
| MAE | The same stored plot MAE used for that specialized-bandpass cell in Table 2. |

The means/medians use each trace's own samples, so they are not time-weighted means over the shared grid. In particular, subtracting the two reported means need not equal the paired-grid bias.

Configured fiber/band remain visible even when specialized processing is disabled or fails; unavailable measurements are `N/A`. Older runs lacking newly added fields must be rerun to generate those fields. The table does not derive HR-level statistics from R/MAE alone or compare raw acoustic amplitudes.

## 8. Files, failures, and storage

```text
.out/
  run_settings.json
  batch_summary.json
  correlation_table.txt
  mae_table.txt
  patient_statistics.txt
  <patient>/
    funet-v74/                 # or the selected FUNet version
    neossnet/
    tslnet/
    demodulation/
      control_1B_200_230/
        run.json
        demodulation_activity.png
        reference/
        bandpass_control/
        envelope_aware/
        non_aware/
      custom/
        run.json
        demodulation_activity.png
        reference/
        bandpass_control/
        envelope_aware/
        non_aware/
```

Each successful method directory contains `hr_comparison.png` (raw), `hr_comparison_corrected.png`, `hr_metrics.json`, `evaluation_v3.png` (raw), and `corrected/evaluation_v3.png`, plus method-specific diagnostics. The three comparison tables concern fetal results; some ML plots also contain maternal/chest diagnostics. The single-fiber DSP branches supply no maternal prediction.

`hr_metrics.json` contains `scores.raw` and `scores.corrected`, plot R/MAE, HR descriptors, and separate lag-based evaluation fields. DSP `run.json` records requested/actual windows, band, sample rate, and carrier estimates. `run_settings.json` records the loaded source/interpreter, flags, selected patients, resolved windows, model choice, and reference selection. `batch_summary.json` records per-job success or exception and requested window.

The batch catches job failures and continues to later methods/patients, then exits nonzero if any job failed. Before a job runs, its previous metric files are removed so the new tables cannot silently reuse old scores. Some earlier plots can still remain after a failed rerun: consult the current summary rather than assuming an existing image is new.

Intermediate `Pipeline` disk caching is disabled by default to prevent large `.pkl` files from exhausting storage. Stages still write plots and metrics. Developers may explicitly opt into `cache_enabled=True`; the default workflow recomputes the stages, including reference processing for separate runners.

Rerunning a patient replaces reports under the same method directory, even with a different window or specialized pair. The three top-level tables and run metadata are overwritten each invocation. Archive them with meaningful run names when preserving experiments. Keeping old text tables does not automatically preserve the corresponding plots or settings.

## 9. Specialized fiber/band selection is external to this repository

The selection analysis runs independently in another repository. This workflow consumes its selected pairs; it does not implement that search.

The current research procedure, as described by the investigator, examines candidate fibers and bandpass ranges, computes Hilbert-envelope spectra, and scores power around the expected fetal heartbeat modulation region (roughly 2–3 Hz for the selection hypothesis). Candidate pairs with strong envelope power are reviewed with Welch PSD plots. Nearby bands and coherent regions of the search are inspected using DSP judgment, sometimes retaining several candidates before deciding the reported pair.

Describe this as **expert-guided spectral selection**, not a fully automated optimizer or a proven globally optimal band. A spectral peak alone does not establish fetal specificity. For reproducibility, record the searched ranges, power-score definition, normalization, visual criteria, and how ties or multiple candidates are resolved. The selected pairs should be fixed before using reference-based R/MAE to judge performance; otherwise evaluation becomes reference-tuned. Using the entire recording for selection defines an offline adaptive analysis rather than a demonstrated prospective selection algorithm.

## 10. Interpreting comparisons

The tables provide per-patient descriptive results; they do not currently calculate equal-patient aggregate scores, confidence intervals, CDFs, or valid-HR coverage. Different window lengths do not change the definitions of R or MAE, but they change the evidence available and may expose different signal conditions.

For an overall research comparison, use patient-level results rather than simply pooling all timestamps, which would give longer recordings more influence. Keep paired comparisons on the same eligible intervals and report missing/failed outputs. R measures association, MAE measures error magnitude, and signed bias measures systematic offset; none alone establishes reliable performance.

Patient-specific pair selection, input channel differences, detector differences, reference quality, temporal dependence, and any overlap between model training and evaluation patients should be disclosed. The guide documents the computation; it does not assert that the current experiment is an independently validated clinical system.

## 11. Source map

| Component | Source |
|---|---|
| Orchestration and configuration | [main.py](src/analyze/main.py) |
| Data loading and windows | [data.py](src/analyze/data.py), [sot.py](src/analyze/sot.py) |
| DSP branches and carrier extraction | [demodulation_runner.py](src/analyze/demodulation_runner.py), [demodulate.py](src/analyze/demodulate.py) |
| Model runners | [funet_runner.py](src/analyze/funet_runner.py), [neossnet.py](src/analyze/neossnet.py), [tslnet_runner.py](src/analyze/tslnet_runner.py) |
| Beat detection | [hr/__init__.py](src/analyze/hr/__init__.py), [detect_v2.py](src/analyze/hr/detect_v2.py), [detect_v7.py](src/analyze/hr/detect_v7.py) |
| Reference timing correction | [drift.py](src/analyze/drift.py) |
| Plot HR and paired statistics | [plot_hr.py](src/analyze/plot_hr.py), [report_hr.py](src/analyze/report_hr.py) |
| Lag-based evaluation | [evaluate_v3.py](src/analyze/evaluate_v3.py) |
| Three table renderers | [comparison_table.py](src/analyze/comparison_table.py) |
| Shared constants and cache behavior | [constants.py](src/analyze/constants.py), [pipeline.py](src/analyze/pipeline.py) |
