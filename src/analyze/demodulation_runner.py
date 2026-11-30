"""Offline carrier demodulation with the same HR reports as the ML runners.

Run through main(), the demodulation console command, or
python -m analyze.demodulation_runner. Selection is explicit; this is not a
reference-optimized band search and does not reject HR outliers differently
from the ML reports.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from analyze.constants import DEFAULT_DATA_DIR, NST_DRIFT_LOG_FILE, PROJECT_DIR
from analyze.data import FiberPair, load_data
from analyze.demodulate import (
    DEMOD_BANDPASS_HZ, DEMOD_BANDPASS_ORDER, DEMOD_BASEBAND_HZ,
    check_band_below_nyquist, demodulate_audio,
)
from analyze.filters import bp_filter
from analyze.hr import fiber_beats, sot_beats
from analyze.hr.detect_v7 import v7_beat_detector, v7_envelope_aware_beat_detector
from analyze.report_hr import report_hr
from analyze.sot import load_sot


def prepare_demodulation(data, fiber="1B", bandpass_hz=DEMOD_BANDPASS_HZ,
                         baseband_hz=DEMOD_BASEBAND_HZ):
    name = fiber.removeprefix("belly_")
    if name not in data.abdomen:
        raise ValueError(f"Unknown abdomen fiber {name!r}; available: {list(data.abdomen)}")
    raw = data.abdomen[name]
    if raw.data.size < 32 or not np.isfinite(raw.data).all():
        raise ValueError("Demodulation requires at least 32 finite signal samples")
    check_band_below_nyquist("Fiber bandpass", bandpass_hz, raw.hz)
    bandpassed = bp_filter(raw, *bandpass_hz, order=DEMOD_BANDPASS_ORDER,
                           filter_type="butter")
    amplitude, initial, residual, corrected, final = demodulate_audio(
        bandpassed, baseband_hz=baseband_hz)
    return bandpassed, amplitude, dict(
        fiber=name, bandpass_hz=list(bandpass_hz), baseband_hz=baseband_hz,
        bandpass_order=DEMOD_BANDPASS_ORDER, initial_carrier_hz=initial,
        residual_offset_hz=residual, corrected_carrier_hz=corrected,
        final_residual_hz=final)


def run_demodulation_pipeline(patient, window, datadir, fiber="1B",
                              bandpass_hz=DEMOD_BANDPASS_HZ,
                              baseband_hz=DEMOD_BASEBAND_HZ, out=None):
    if not (np.isfinite(window).all() and 0 <= window[0] < window[1]):
        raise ValueError("Window must satisfy 0 <= start < end with finite bounds")
    out = Path(out) if out is not None else Path(PROJECT_DIR) / ".out" / patient / "demodulation"
    out.mkdir(parents=True, exist_ok=True)
    # Same reference preparation/window/detector as the standard ML runners.
    sot = sot_beats(v7_beat_detector, out / "reference")(
        load_sot()(str(datadir)).window(*window))
    data = load_data(str(datadir)).window(*window)
    bandpassed, amplitude, metadata = prepare_demodulation(data, fiber, bandpass_hz, baseband_hz)
    metadata.update(patient=patient, requested_window=list(window), datadir=str(datadir),
                    actual_window=[float(amplitude.time[0]), float(amplitude.time[-1])],
                    sample_rate=amplitude.hz)
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(24, 6), sharex=True)
    for ax, audio, label in zip(axes, (bandpassed, amplitude), ("Bandpassed acoustic signal", "Demodulated amplitude")):
        step = max(1, len(audio.time) // 20000)
        ax.plot(audio.time[::step], audio.data[::step], lw=0.5)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "demodulation_activity.png", dpi=150)
    plt.close(fig)

    evaluations = {}
    for name, audio, detector in (
        ("bandpass_control", bandpassed, v7_beat_detector),
        ("envelope_aware", amplitude, v7_envelope_aware_beat_detector),
        ("non_aware", amplitude, v7_beat_detector),
    ):
        directory = out / name
        # No maternal prediction: this experiment analyzes one abdominal fiber.
        result = fiber_beats(detector, directory)(FiberPair(None, audio))
        evaluations[name] = report_hr(sot, Path(datadir) / NST_DRIFT_LOG_FILE, directory)(result)
    return evaluations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--data-dir", type=Path, help="Recording directory; defaults to Banner data / patient")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--fiber", default="1B")
    parser.add_argument("--band-low", type=float, default=DEMOD_BANDPASS_HZ[0])
    parser.add_argument("--band-high", type=float, default=DEMOD_BANDPASS_HZ[1])
    parser.add_argument("--lowpass", type=float, default=DEMOD_BASEBAND_HZ)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    run_demodulation_pipeline(args.patient, (args.start, args.end),
                              args.data_dir or Path(DEFAULT_DATA_DIR) / args.patient,
                              fiber=args.fiber, bandpass_hz=(args.band_low, args.band_high),
                              baseband_hz=args.lowpass, out=args.out)


if __name__ == "__main__":
    main()
