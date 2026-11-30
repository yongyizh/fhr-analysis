For the current nine-pipeline workflow, beat detection, computations, and three output tables, see [PIPELINE_GUIDE.md](PIPELINE_GUIDE.md).

# fhr-analysis

Fetal heart rate (FHR) extraction and evaluation from Banner chest/abdomen
fiber sensor recordings. Several separation methods (ICA, MNMF, MLCMED, NMCF,
NeoSSNet-based source separation) are implemented as composable pipeline
stages and scored against microphone/PPG "sources of truth."

## Setup

```bash
./setup.sh
```

That installs Poetry if you don't have it (via `pipx` if present, otherwise the
official installer), initializes the git submodules, and runs `poetry install`,
which creates the virtualenv, installs the locked dependency set, and installs
this project into it in editable mode. It needs a Python >= 3.12 on `PATH`; if
it can't find one it prints every interpreter it did find, with versions and
paths, plus whatever virtualenv or conda env is active — usually the reason the
wrong one is being picked up.

3.12 is the real floor, not a preference: `numpy` and `scipy` are the strictest
direct dependencies, and no source file uses syntax newer than 3.10. It is kept
at the floor deliberately so the cluster's `module load miniforge` python
(3.12.x) satisfies it without a separate conda env. `setup.sh` reads the version
straight out of `requires-python`, so raising the floor there is the only change
needed — the check and its error messages follow.

If Poetry gets installed, it lands in `~/.local/bin`, which may not be on your
`PATH` — the script prints the line to add to your shell profile.

Everything runs through `poetry run`:

```bash
poetry run main                  # the analysis pipeline
poetry run funet-train lib/funet/fetal-config.yaml
```

or activate the environment once and drop the prefix:

```bash
eval $(poetry env activate)
```

The install must stay editable (it is, by default): `analyze.constants.PROJECT_DIR`
derives the repo root from `__file__`, and every model checkpoint and data path
hangs off it.

`pyproject.toml` declares the direct dependencies; `poetry.lock` pins the exact
resolution and is what `poetry install` reads. (`requirements.txt` is a leftover
pip lockfile from before the Poetry migration — nothing reads it anymore.)

## Layout

Source lives in `src/` and `lib/`, and the import name is always the directory
name. `poetry install` writes a `fhr_analysis.pth` listing the roots below, so
every package is importable by name from any working directory — no
`PYTHONPATH`, no `sys.path` juggling.

| Import name | On disk | What it is |
|---|---|---|
| `analyze` | `src/analyze/` | Core library: pipeline stages, detectors, scoring |
| `beat_app` | `src/beat_app/` | Local beat-marking web app |
| `rtmon` | `src/rtmon/` | Live rig: recording + real-time HR, served to a browser ([README](src/rtmon/README.md)) |
| `fhr_bin` | `src/fhr_bin/` | Standalone CLI utilities |
| `common` | `lib/common/` | Shared training engine: config, phases, optim, losses, io |
| `funet` | `lib/funet/funet/` | FUNet beat-activity model |
| `ssnet` | `lib/tune-ssnet/ssnet/` | NeoSSNet fine-tuning |
| `tslnet` | `lib/tslnet/tslnet/` | TSLNet: frozen TimesFM backbone + trainable head |
| `palnet` | `lib/palnet/palnet/` | PALNet: frozen PANNs ResNet22 (AudioSet) backbone + trainable head |
| `models`, `utils`, `loss_fn` | `lib/neossnet/` | Submodule, vendored unmodified — it uses bare imports internally, so these stay top-level |

```
src/
  analyze/           -> package `analyze`
    constants.py      Shared paths, sample rates, acoustic bands, BPM ranges.
    data.py           Audio / FiberData / FiberPair containers + raw loaders.
    filters.py        Bandpass / notch filter stages.
    pipeline.py       Pipeline class: stage chaining with content-hash caching.
    main.py           Entry point wiring stages into full analysis runs.
    hr/               Beat detectors (v1-v8) and source classification.
    ica.py, mnmf.py, mlcmed.py, nmcf.py, neossnet.py, funet_pipeline.py
                      Source separation / beat-activity methods. funet_pipeline
                      is deliberately not named funet.py -- see below.
    evaluate*.py, plot_hr.py
                      Scoring against the SOT and result plots.
  fhr_bin/           -> package `fhr_bin`
    generate_training_snippets.py   Build fine-tuning snippet sets.
    pico2data.py                    Convert PicoScope CSV exports.
    plots/            Waveform/clip plotting scripts.
    snr/, peak_det/   SNR and peak-detector comparison scripts.
  beat_app/          -> package `beat_app`
  rtmon/             -> package `rtmon`; the live rig — probed device sources, the
                        configurable processing matrix, streamed recording, and the
                        browser UI it all serves. Replaces the old PyQt5 app in
                        bin/record_with_realtime_tracking/.

lib/
  common/            -> package `common`; training loop + losses shared by every model.
  funet/             -> package `funet` (funet/), plus configs and checkpoints.
  tune-ssnet/        -> package `ssnet` (ssnet/), plus configs and checkpoints.
  tslnet/            -> package `tslnet` (tslnet/), plus its config and clips spec.
                      No backbone checkpoints of its own: the frozen TimesFM weights
                      come from the Hugging Face cache, and only the head is saved.
  palnet/            -> package `palnet` (palnet/), plus its config and clips spec
                      (the same 3-fiber training_clips.yaml FUNet uses). Same deal as
                      tslnet: the frozen PANNs ResNet22 weights come from the Hugging
                      Face cache and only the head is saved -- unless the run
                      fine-tunes or recalibrates BatchNorm, which writes the lot.
  neossnet/           Git submodule: base pretrained NeoSSNet model + code.
  beats/              Hand-marked mic beat times.

bin/record*/          Standalone recording apps. Separate venvs and separate,
                      conflicting dependency pins — not part of this install.
Banner_data/          Patient recording data (gitignored).
.out/                 Pipeline run outputs/cache (gitignored).
```

## Running

Every entry point is a console script, so it works from any directory:

| Command | Does |
|---|---|
| `poetry run main` | Run the analysis pipeline (`analyze/main.py`) |
| `poetry run funet-train [config.yaml]` | Train FUNet |
| `poetry run funet-optimize [config.yaml] [--trials N]` | Optuna search for FUNet |
| `poetry run ssnet-train [config.yaml]` | Fine-tune NeoSSNet |
| `poetry run ssnet-optimize [config.yaml] [--trials N]` | Optuna search for SSNet |
| `poetry run tslnet-train [config.yaml]` | Train TSLNet's head (backbone stays frozen) |
| `poetry run tslnet-optimize [config.yaml] [--trials N]` | Optuna search for TSLNet |
| `poetry run palnet-train [config.yaml]` | Train PALNet's head (PANNs backbone stays frozen by default) |
| `poetry run palnet-optimize [config.yaml] [--trials N]` | Optuna search for PALNet |
| `poetry run beat-app` | Serve the beat-marking web app |
| `poetry run rtmon` | Live rig: record the fibers and track fetal HR in real time |
| `poetry run rtmon-recover <session-dir>` | Finalize a recording whose server was killed |
| `poetry run fhr-snippets <clips.yaml> --out-dir out/` | Build training snippet sets |
| `poetry run fhr-pico2data` | Convert PicoScope CSV exports |
| `poetry run fhr-concat` | Concatenate two `.npy` recordings |
| `poetry run fhr-change-start` | Re-zero a recording's start time |
| `poetry run fhr-snr` | SNR plots from CSV data |
| `poetry run fhr-plot-clips <clips.yaml> --out-dir out/` | Plot the sections a clips yaml selects |
| `poetry run fhr-plot-waveforms <dir>... --out-dir out/` | Plot every channel of a recording |
| `poetry run fhr-peak-det` | Compare peak detectors |
| `poetry run fhr-beat-buildup [patient] [--source mic\|fiber] [--variant v2\|v4\|v7\|all]` | Build a detector up one step at a time |

Paths inside a config are resolved relative to that config file, not to the
working directory, so `poetry run funet-train lib/funet/fetal-config.yaml`
behaves the same from anywhere.

`analyze/main.py` selects which pipeline runs via the `PATIENT`/`WINDOW`
constants and the (mostly commented-out) calls in `main()`.

Anything without a console script runs as a module:

```bash
poetry run python -m analyze.evaluate_v3
```

### Cluster jobs

The long training and tuning runs live in `jobs/` as Slurm batch scripts.
`./batch.sh` lists them with the resources each one requests and the command it
runs, and submits the ones you pick:

```bash
./batch.sh                 # pick from the menu
./batch.sh train_funet     # submit by name, no prompt
./batch.sh -n all          # print the sbatch commands without submitting
```

It creates `logs/` before submitting — Slurm will not create a missing output
directory, and a job whose `-o` path is unwritable dies with nowhere to report
why. It also passes `--chdir` and `--job-name` on the command line, which take
precedence over the `#SBATCH` directives in the script: `--chdir` because the
scripts hardcode `~/dev/fhr-analysis` and sbatch does no tilde expansion, and
`--job-name` because the default is the filename *with* `.sh`, which would turn
the `%x` in the log pattern into `train_funet.sh_123.out`.

To submit one by hand instead, fix those two things yourself:

```bash
mkdir -p logs && sbatch --chdir="$PWD" --job-name=train_funet jobs/train_funet.sh
```

### One naming rule

`poetry install` puts the five source roots on `sys.path` (via
`fhr_analysis.pth`), but running a file as a script rather than with `-m` puts
that file's *own* directory at `sys.path[0]` — ahead of all of them. So a local
filename always wins over a package of the same name. A module in `src/analyze/`
named `funet.py` shadows the `funet` package and breaks
`from funet.config import ...` with a confusing `'funet' is not a package`.

So: **don't name a module or subpackage after one of the packages in the table
above** (`analyze`, `beat_app`, `rtmon`, `fhr_bin`, `common`, `funet`, `ssnet`,
`tslnet`, `models`, `utils`, `loss_fn`). Two renames exist for exactly this reason —
`analyze/funet_pipeline.py` (not `funet.py`) and `fhr_bin/plots/` (not
`fhr_bin/analyze/`). One dormant case is left, `src/analyze/hr/utils.py`, which
would shadow `utils` if anything in that directory were ever run as a script.

## Carrier demodulation alongside FUNet

`src/analyze/main.py` now calls `run_demodulation_pipeline` before the existing
FUNet call when `RUN_DEMODULATION = True`. Set `DEMOD_FIBER`, `DEMOD_BAND_HZ`,
and `DEMOD_LOWPASS_HZ` beside `PATIENT`/`WINDOW`. Defaults are fiber `1B`,
200–230 Hz acoustic bandpass, and 25 Hz baseband low-pass. The branch's existing
model selections and commented model calls are retained.

After `poetry install` registers the new console entry point:

```bash
poetry run main
# Or just the DSP experiment, with terminal arguments:
poetry run demodulation --patient PT18_3 --start 0 --end 1200 \
  --fiber 1B --band-low 200 --band-high 230 --lowpass 25
# Equivalent without the console entry point:
poetry run python -m analyze.demodulation_runner --patient PT18_3 --end 1200
```

`--data-dir` overrides the recording directory; `--out` selects a separate
experiment output directory. Both `1B` and `belly_1B` are accepted. Use separate
output directories when comparing parameter choices; repeated runs overwrite
reports. No checkpoint is needed for the DSP path, but the normal project
imports/dependencies and NeoSSNet submodule must be available.

The runner reuses this branch's `analyze.demodulate` two-pass carrier estimation,
Butterworth bandpass and I/Q low-pass, plus its envelope-aware v7 detector.
Three branches run on the same window: `bandpass_control` (v7 on acoustics),
`envelope_aware` (v7 on amplitude without Shannon extraction), and `non_aware`
(ordinary v7 on amplitude). Output is `.out/<patient>/demodulation/`, with
`run.json` parameters/carrier estimates, `demodulation_activity.png`, and one
report directory per branch. The activity image downsamples only for display;
detection and HR statistics use the full signal/beat arrays.

### Shared scoring contract

The standard FUNet, TSLNet, PALNet and NeoSSNet runners and the new DSP branches
call `analyze.report_hr.report_hr`. Existing optional no-SOT/belly-machine and
classical runners retain their previous behavior.

- `hr_comparison.png` and `evaluation_v3.png`: original reference times.
- `hr_comparison_corrected.png` and `corrected/evaluation_v3.png`: the same
  dropout-corrected reference times, using `nst_dropouts.csv` if available.
- `hr_metrics.json`: fetal zero-lag Pearson R/MAE and lag-searched evaluation
  scores, raw and corrected, with the scoring settings and log-presence flag.

The plot statistic uses the existing 4 Hz grid and 20-beat HR smoothing.
Evaluator v3 uses its existing 50 Hz grid, 5-beat correlation smoothing and
±5-second lag search; its display smoothing is 20 beats. These remain distinct
metrics. Missing dropout logs leave the corrected reference unchanged. Reference
microphone detection is standard v7, with the same pre-detection windowing as
the standard ML runners. Out-of-window reference support is not added here.

This ports the demodulation signal path and its three controls, not the old
Plotly HTML exporter, optional HR outlier masking, or reference-driven band
optimization. The shared reports deliberately apply the same HR processing to
DSP and ML. Changing band/fiber settings is explicit through main.py or the CLI.
For a fair comparison use the same patient/window, source recordings and dropout
log, and compare raw with raw or corrected with corrected. Model-specific beat
detectors remain part of each method.

Tests: `poetry run pytest tests/test_demodulation_runner.py -q`. They cover a
known modulated carrier, invalid selection/bands, corrected-reference scoring
without mutating the original beats, and all three branches on a synthetic
on-disk recording.

### Single-patient and batch comparison

Edit `src/analyze/main.py`, then run `poetry run main` from this checkout:

```python
batch_all_patients = True  # False runs only PATIENT
list_of_patients = ["PT17", "PT18_2"]
FUNET_MODEL = "funet-v29"  # Or "funet-v74", exactly one version per run
PATIENT_DEMOD = {
    "PT17": ("1B", (210.0, 230.0)),
    "PT18_2": ("2D", (195.0, 215.0)),
}
TABLE_REFERENCE = "raw"  # Or "corrected"
```

The full dictionary in main contains the nine supplied patient-specific pairs.
Add an entry for every other patient you select (including PT12_2). An unspecified
pair fails only the specialized DSP run; the fixed control and ML methods still
run. It is never silently replaced with the control settings.

`WINDOW` is the fallback for patients without a window override. Batch paths are `DATA_ROOT / patient`; single
patient mode uses `DATA_DIR`. IDs must be quoted directory names. Both modes run
one selected FUNet version, NeoSSNet v12, TSLNet v9, and two DSP configurations.
`RUN_FUNET`, `RUN_NEOSSNET`, `RUN_TSLNET`, and `RUN_DEMODULATION` toggle these groups.
TSLNet also requires its configured TimesFM backbone (download/cache), as in the
original runner.

The fixed control always uses 1B, 200–230 Hz; the specialized configuration uses
that patient's dictionary entry. Both run bandpass, envelope-aware and non-aware
detection. `DEMOD_LOWPASS_HZ` applies to both demodulation configurations.

The final CLI table has patient columns with specialized fiber/band headers and
nine method rows: the six DSP results, FUNet, NeoSSNet and TSLNet. It uses the
shared HR plot's Pearson R (`scores.raw.pearson_r` by default), not the
lag-optimized `best_corr`. Set `TABLE_REFERENCE = "corrected"` to consistently
use dropout-corrected reference results instead. No values are copied from a
previous run or the example table. Undefined correlations, missing configurations
and failed runs appear as `N/A`.

Outputs are separated under `.out/<patient>/`: `funet-v29/` (or `funet-v74/`),
`neossnet/`, `tslnet/`, and `demodulation/{control_1B_200_230,custom}/`. Each DSP
folder contains `bandpass_control/`, `envelope_aware/`, and `non_aware/`.
Re-running a patient replaces reports in those folders. `run.json` records each
DSP configuration. `.out/batch_summary.json` records run status and errors;
`.out/correlation_table.txt` saves the final CLI table. Both summarize the latest
invocation. Failures do not stop remaining methods/patients, but the command exits
with status 1 if any run failed.

In this sparse checkout the requested FUNet checkpoints, NeoSSNet v12 inference
files, and TSLNet v9 head/config have been extracted. If reapplying sparse checkout
removes them, restore them with:

```sh
git restore --source=HEAD --worktree --ignore-skip-worktree-bits -- lib/funet/models/funet-v29 lib/funet/models/funet-v74 lib/tune-ssnet/models/tuned-model-v12/model.yaml lib/tune-ssnet/models/tuned-model-v12/model_best.pt lib/tslnet/models/tslnet-v9/config.yaml lib/tslnet/models/tslnet-v9/model_best.pt
```

### Intermediate cache storage

`Pipeline` now runs in memory by default (`cache_enabled=False`), avoiding large
intermediate audio pickle files. It does not read or write cache metadata in this
mode, so interrupted cache files cannot block a rerun. Stage-generated plots and
metrics are still saved normally. Developers can explicitly opt into disk caching
with `Pipeline(..., cache_enabled=True)` when sufficient disk space is available.

### Patient-specific windows

Add an optional third item to each `PATIENT_DEMOD` entry:

```python
PATIENT_DEMOD = {
    "PT17": ("1B", (210.0, 230.0), (0, 1200)),
    "PT18_2": ("2D", (195.0, 215.0), (30, 900)),
    "PT18_3": ("2B", (180.0, 190.0)),  # Uses global WINDOW
}
```

These example windows are illustrative; enter the desired interval for each
recording. In both batch and single-patient mode, the resolved window applies to
all enabled ML and DSP methods, including the fixed control. It is shown in the
table headers and recorded in `run_settings.json` and `batch_summary.json`.
Invalid intervals are rejected before starting any patient. Existing two-item
entries remain supported. Output folders remain the same, so rerunning a patient
with a new window replaces its earlier reports.

### MAE comparison table

Each invocation now prints both the Pearson R table and an MAE table (bpm), with
the same pipeline rows, patient columns, and resolved windows. The MAE values
come directly from the shared plots’ `hr_metrics.json`, using `TABLE_REFERENCE`
for both tables. The additional table is saved to `.out/mae_table.txt`. Failed
or undefined results remain `N/A`; earlier runs are not silently reused.

### Specialized-bandpass patient statistics

`list_of_patients = list(PATIENT_DEMOD)` includes every active dictionary entry
in batch mode; commented entries are excluded. Single-patient mode still uses PATIENT.

The third CLI table, saved to `.out/patient_statistics.txt`, has statistics as
rows and patients as columns. It uses only the current run's specialized bandpass
output, selected according to `TABLE_REFERENCE`. Rows include the configured
fiber/band, sensor-overlap duration, detector beat counts before HR gating,
fiber/NST HR means and medians, mean signed HR difference, sample SD of paired HR
differences, and the existing plot MAE. HR levels are summarized over each side's
own plotted HR samples; differences use the plots' common 4 Hz grid. These are
HR statistics in bpm, not acoustic amplitude statistics. Duration is actual
sensor overlap and must not be interpreted as valid-HR coverage.

The table requires a new run to generate the additional fields. If demodulation
is disabled or the specialized run fails, its measurements show N/A; configured
fiber/band remain visible. Reports do not search for or certify an optimal pair.
