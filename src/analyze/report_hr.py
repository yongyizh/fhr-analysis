"""Common offline reports: keep raw and dropout-corrected references explicit."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from analyze.constants import FETAL_BPM_RANGE
from analyze.drift import correct_drift
from analyze.evaluate_v3 import evaluate_v3
from analyze.plot_hr import _current_hr_func, _pairwise_r, plot_hr_comparison


def trace_summary(source, reference):
    """Beat counts and HR descriptors using the plots' HR transform and 4 Hz grid."""
    hr = _current_hr_func()
    tf, hf = hr(source.fetal_beats, FETAL_BPM_RANGE)
    tn, hn = hr(reference.mic_beats, FETAL_BPM_RANGE)
    ft, nt = source.fetal_source.time, reference.mic.time
    duration = max(0., min(float(ft[-1]), float(nt[-1])) -
                   max(float(ft[0]), float(nt[0]))) if len(ft) and len(nt) else 0.
    result = dict(duration_s=duration, beats_fiber=len(source.fetal_beats),
                  beats_nst=len(reference.mic_beats),
                  mean_fiber_bpm=float(np.mean(hf)) if len(hf) else None,
                  median_fiber_bpm=float(np.median(hf)) if len(hf) else None,
                  mean_nst_bpm=float(np.mean(hn)) if len(hn) else None,
                  median_nst_bpm=float(np.median(hn)) if len(hn) else None,
                  bias_bpm=None, sd_diff_bpm=None, paired_grid_points=0)
    if len(tf) >= 2 and len(tn) >= 2:
        grid = np.arange(max(tf[0], tn[0]), min(tf[-1], tn[-1]), 0.25)
        if len(grid):
            diff = np.interp(grid, tf, hf) - np.interp(grid, tn, hn)
            result.update(bias_bpm=float(np.mean(diff)),
                          sd_diff_bpm=float(np.std(diff, ddof=1)) if len(diff) > 1 else None,
                          paired_grid_points=len(diff))
    return result


def report_hr(sot, drift_log_path, out):
    """Stage shared by ML and DSP runners; return the legacy raw evaluation.

    The existing raw evaluation stays in evaluation_v3.png. The corrected
    evaluation goes in corrected/evaluation_v3.png, with the exact same corrected
    reference as hr_comparison_corrected.png. No lag is applied to plot R/MAE.
    """
    out = Path(out)

    def run_report_hr(result):
        source = getattr(result, "fetal_result", result)
        corrected = replace(sot, mic_beats=correct_drift(sot.mic_beats, drift_log_path))
        rows = {}
        raw_evaluation = None
        for name, reference, directory, filename in (
            ("raw", sot, out, "hr_comparison.png"),
            ("corrected", corrected, out / "corrected", "hr_comparison_corrected.png"),
        ):
            plot_hr_comparison(source, reference, out, filename=filename)
            evaluation = evaluate_v3(reference, directory, hr_smooth=20)(source)
            if name == "raw":
                raw_evaluation = evaluation
            hr = _current_hr_func()
            stats = _pairwise_r([
                ("prediction", *hr(source.fetal_beats, FETAL_BPM_RANGE)),
                ("reference", *hr(reference.mic_beats, FETAL_BPM_RANGE)),
            ])
            r, mae = stats.get(("prediction", "reference"), (None, None))
            ev = evaluation.fetal
            rows[name] = dict(pearson_r=r, mae_bpm=mae, best_corr=ev.best_corr,
                              lag_s=ev.lag_s, n_ref=ev.n_ref, n_pred=ev.n_pred,
                              precision=ev.precision, recall=ev.recall, f1=ev.f1)
            rows[name].update(trace_summary(source, reference))
        def finite(value):
            if isinstance(value, dict):
                return {k: finite(v) for k, v in value.items()}
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                return None
            return value
        payload = dict(reference_detector="v7 (standard offline runners)",
                       drift_log=str(drift_log_path),
                       drift_log_present=Path(drift_log_path).is_file(),
                       plot_grid_hz=4, plot_smooth_beats=20,
                       evaluation_grid_hz=50, evaluation_smooth_beats=5,
                       evaluation_lag_bound_s=5, fetal_bpm_range=FETAL_BPM_RANGE,
                       scores=rows)
        (out / "hr_metrics.json").write_text(json.dumps(finite(payload), indent=2) + "\n")
        return raw_evaluation

    run_report_hr.__name__ = "report_hr"
    return run_report_hr
