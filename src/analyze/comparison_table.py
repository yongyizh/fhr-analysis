"""Collect the shared plot Pearson R, with no lag optimization or stale results."""
import json
import math

from prettytable import PrettyTable


def comparison_rows(funet, neossnet, tslnet, run_funet, run_neossnet, run_tslnet, run_demod):
    rows = []
    if run_demod:
        for branch, label in (("non_aware", "Envelope-non-aware demodulated"),
                              ("envelope_aware", "Envelope-aware demodulated"),
                              ("bandpass_control", "Bandpass")):
            for config, suffix in (("custom", "specialized"),
                                   ("control_1B_200_230", "control 1B, 200-230 Hz")):
                rows.append((f"{label} ({suffix})", config,
                             f"demodulation/{config}/{branch}"))
    for enabled, label, job in ((run_funet, funet, funet),
                                (run_neossnet, f"NeoSSNet {neossnet}", "neossnet"),
                                (run_tslnet, tslnet, "tslnet")):
        if enabled:
            rows.append((label, job, job))
    return rows


def collect_scores(patient, destinations, reference, metric="pearson_r"):
    values = {}
    for label, directory in destinations.items():
        path = directory / "hr_metrics.json"
        if path.is_file():
            value = json.loads(path.read_text())["scores"][reference][metric]
            if isinstance(value, (int, float)) and math.isfinite(value):
                values[label, patient] = value
    return values


def print_table(patients, pairs, rows, scores, reference, windows=None, metric="pearson_r"):
    headers = ["Pipeline"]
    for patient in patients:
        if patient in pairs:
            fiber, (low, high) = pairs[patient][:2]
            headers.append(f"{patient}: {fiber}, {low:g}-{high:g} Hz")
        else:
            headers.append(f"{patient}: Specialized pair unset")
        if windows is not None:
            start, end = windows[patient]
            headers[-1] += f"; {start:g}-{end:g} s"
    table = PrettyTable(headers)
    table.align["Pipeline"] = "l"
    for label, _, _ in rows:
        table.add_row([label] + [f"{scores[label, patient]:.2f}"
                                if (label, patient) in scores else "N/A"
                                for patient in patients])
    metric_label = {"pearson_r": "Pearson R", "mae_bpm": "MAE (bpm)"}[metric]
    text = (f"{metric_label} ({reference} reference; shared HR plot computation, no lag search)\n"
            "Headers show specialized pairs; control always uses 1B, 200-230 Hz.\n"
            "N/A = missing configuration, failed run, or undefined/unavailable metric.\n"
            + str(table))
    print(text)
    return text


def print_patient_statistics(patients, pairs, statistics, reference):
    """One column per patient; specialized bandpass only, from this invocation."""
    fields = [
        ("Selected fiber", "fiber"), ("Selected bandpass (Hz)", "band"),
        ("Analyzed sensor-overlap duration (s)", "duration_s"),
        ("Detected beats: fiber", "beats_fiber"), ("Detected beats: NST", "beats_nst"),
        ("Mean HR: fiber (bpm)", "mean_fiber_bpm"),
        ("Median HR: fiber (bpm)", "median_fiber_bpm"),
        ("Mean HR: NST (bpm)", "mean_nst_bpm"),
        ("Median HR: NST (bpm)", "median_nst_bpm"),
        ("Mean HR difference: fiber - NST (bpm)", "bias_bpm"),
        ("SD of HR differences (bpm)", "sd_diff_bpm"),
        ("MAE (bpm)", "mae_bpm"),
    ]
    table = PrettyTable(["Statistic", *patients])
    table.align["Statistic"] = "l"
    for label, key in fields:
        values = []
        for patient in patients:
            pair = pairs.get(patient)
            if key == "fiber":
                value = pair[0] if pair else None
            elif key == "band":
                value = f"{pair[1][0]:g}-{pair[1][1]:g}" if pair else None
            else:
                value = statistics.get(patient, {}).get(key)
            if value is None or isinstance(value, float) and not math.isfinite(value):
                values.append("N/A")
            else:
                values.append(f"{value:.2f}" if isinstance(value, float) else str(value))
        table.add_row([label, *values])
    text = (f"Patient statistics: specialized bandpass ({reference} reference)\n"
            "HR means/medians use each trace's plotted HR samples; error statistics use the shared 4 Hz grid.\n"
            "Beat counts are detector outputs before HR gating. Duration is sensor overlap, not valid-HR coverage.\n"
            "Fiber/band are configured selections, not optimized by this report. N/A = unavailable in this run.\n"
            + str(table))
    print(text)
    return text
