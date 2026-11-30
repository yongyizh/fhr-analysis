import json

import pytest

from analyze import main as entry


def configure(monkeypatch, tmp_path, batch):
    calls = []
    monkeypatch.setattr(entry, "FUNET_MODEL", "funet-v29")
    monkeypatch.setattr(entry, "PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(entry, "DATA_DIR", str(tmp_path / "single"))
    monkeypatch.setattr(entry, "PATIENT", "PT14_3")
    monkeypatch.setattr(entry, "batch_all_patients", batch)
    monkeypatch.setattr(entry, "list_of_patients", ["PT12_2", "PT17"])
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {p: ("2C", (250., 280.)) for p in ("PT12_2", "PT17", "PT14_3")})
    for flag in ("RUN_FUNET", "RUN_NEOSSNET", "RUN_TSLNET", "RUN_DEMODULATION"):
        monkeypatch.setattr(entry, flag, True)
    for name in ("run_funet_pipeline", "run_neossnet_pipeline", "run_tslnet_pipeline", "run_demodulation_pipeline"):
        def runner(patient, window, datadir, _name=name, **kwargs):
            calls.append((_name, patient, window, datadir, kwargs))
        monkeypatch.setattr(entry, name, runner)
    return calls


@pytest.mark.parametrize("batch", [False, True])
def test_comparison_suite(monkeypatch, tmp_path, batch):
    calls = configure(monkeypatch, tmp_path, batch)
    entry.main()
    patients = ["PT12_2", "PT17"] if batch else ["PT14_3"]
    assert len(calls) == 5 * len(patients)
    for patient in patients:
        selected = [call for call in calls if call[1] == patient]
        expected_dir = tmp_path / "data" / patient if batch else tmp_path / "single"
        assert all(call[3] == str(expected_dir) for call in selected)
        assert selected[0][4]["model_name"] == "funet-v29"
        assert len([call for call in selected if call[0] == "run_funet_pipeline"]) == 1
        control, custom = selected[3][4], selected[4][4]
        assert (control["fiber"], control["bandpass_hz"]) == ("1B", (200., 230.))
        assert (custom["fiber"], custom["bandpass_hz"]) == ("2C", (250., 280.))
        assert control["out"] != custom["out"]
    summary = json.loads((tmp_path / ".out/batch_summary.json").read_text())
    assert all(row["status"] == "ok" for row in summary)


def test_failure_continues_other_methods_and_patients(monkeypatch, tmp_path):
    calls = configure(monkeypatch, tmp_path, True)
    def fail(*args, **kwargs):
        raise FileNotFoundError("missing checkpoint")
    monkeypatch.setattr(entry, "run_neossnet_pipeline", fail)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 1
    assert len(calls) == 8
    summary = json.loads((tmp_path / ".out/batch_summary.json").read_text())
    assert len(summary) == 10
    assert sum(row["status"] == "failed" for row in summary) == 2


def test_missing_pair_does_not_use_control_as_specialized(monkeypatch, tmp_path):
    calls = configure(monkeypatch, tmp_path, False)
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {})
    with pytest.raises(SystemExit):
        entry.main()
    assert len(calls) == 4
    assert calls[-1][4]["fiber"] == "1B"
    text = (tmp_path / ".out/correlation_table.txt").read_text()
    assert "Specialized pair unset" in text


def test_table_uses_selected_pearson_not_best_corr(tmp_path, capsys):
    from analyze.comparison_table import collect_scores, print_table, comparison_rows
    rows = comparison_rows("funet-v29", "tuned-model-v12", "tslnet-v9", True, True, True, True)
    assert len(rows) == 9
    label = rows[0][0]
    (tmp_path / "hr_metrics.json").write_text(json.dumps({"scores": {
        "raw": {"pearson_r": -0.15, "best_corr": 0.99},
        "corrected": {"pearson_r": 0.78}}}))
    values = collect_scores("PT17", {label: tmp_path}, "raw")
    assert values[label, "PT17"] == -0.15
    assert collect_scores("PT17", {label: tmp_path}, "corrected")[label, "PT17"] == 0.78
    text = print_table(["PT17"], {"PT17": ("1B", (210., 230.))}, rows, values, "raw")
    assert "-0.15" in text and "210-230 Hz" in text and "N/A" in text


@pytest.mark.parametrize("batch", [False, True])
def test_disabled_demodulation_skips_calls_and_rows(monkeypatch, tmp_path, batch):
    calls = configure(monkeypatch, tmp_path, batch)
    monkeypatch.setattr(entry, "RUN_DEMODULATION", False)
    entry.main()
    assert len(calls) == (6 if batch else 3)
    assert all(call[0] != "run_demodulation_pipeline" for call in calls)
    text = (tmp_path / ".out/correlation_table.txt").read_text()
    assert "Envelope-aware" not in text
    assert "Envelope-non-aware" not in text
    assert "Bandpass (" not in text
    settings = json.loads((tmp_path / ".out/run_settings.json").read_text())
    assert settings["flags"]["RUN_DEMODULATION"] is False


def test_quoted_false_rejected(monkeypatch, tmp_path):
    calls = configure(monkeypatch, tmp_path, True)
    monkeypatch.setattr(entry, "RUN_DEMODULATION", "False")
    with pytest.raises(TypeError, match="without quotes"):
        entry.main()
    assert calls == []


@pytest.mark.parametrize("batch", [False, True])
def test_patient_window_applies_to_every_method(monkeypatch, tmp_path, batch):
    calls = configure(monkeypatch, tmp_path, batch)
    monkeypatch.setattr(entry, "WINDOW", (0, 1200))
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {
        "PT12_2": ("1B", (200., 225.), (10, 660)),
        "PT17": ("2C", (210., 230.)),
        "PT14_3": ("2D", (195., 215.), (20, 450)),
    })
    entry.main()
    expected = {"PT12_2": (10, 660), "PT17": (0, 1200), "PT14_3": (20, 450)}
    assert all(call[2] == expected[call[1]] for call in calls)
    records = json.loads((tmp_path / ".out/batch_summary.json").read_text())
    assert all(row["window"] == list(expected[row["patient"]]) for row in records)
    text = (tmp_path / ".out/correlation_table.txt").read_text()
    assert ("10-660 s" if batch else "20-450 s") in text


@pytest.mark.parametrize("window", [(20, 10), (-1, 20), (0, float("inf")), (0,)])
def test_invalid_window_fails_before_running(monkeypatch, tmp_path, window):
    calls = configure(monkeypatch, tmp_path, False)
    monkeypatch.setattr(entry, "PATIENT_DEMOD", {"PT14_3": ("1B", (200, 230), window)})
    with pytest.raises(ValueError, match="window must"):
        entry.main()
    assert not calls


def test_mae_table_reads_existing_plot_mae(tmp_path):
    from analyze.comparison_table import collect_scores, print_table
    (tmp_path / "hr_metrics.json").write_text(json.dumps({"scores": {
        "raw": {"pearson_r": 0.8, "mae_bpm": 4.25},
        "corrected": {"pearson_r": 0.9, "mae_bpm": 2.50}}}))
    scores = collect_scores("PT17", {"method": tmp_path}, "corrected", metric="mae_bpm")
    assert scores["method", "PT17"] == 2.50
    text = print_table(["PT17"], {}, [("method", "job", "path")], scores,
                       "corrected", metric="mae_bpm")
    assert "MAE (bpm)" in text and "2.50" in text


def test_statistics_table_is_patient_by_statistic():
    from analyze.comparison_table import print_patient_statistics
    text = print_patient_statistics(["PT17", "PT20"], {"PT17": ("1B", (210, 230))},
        {"PT17": {"beats_fiber": 42, "mae_bpm": 3.25, "sd_diff_bpm": 1.5}}, "corrected")
    assert "Statistic" in text and "specialized bandpass (corrected" in text
    assert "42" in text and "3.25" in text and "210-230" in text and "N/A" in text


def test_trace_summary_uses_hr_samples_and_paired_differences(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import analyze.report_hr as report
    fiber = np.array([100., 120., 140.])
    nst = np.array([90., 110., 130.])
    times = np.array([0., 1., 2.])
    monkeypatch.setattr(report, "_current_hr_func", lambda: lambda beats, band: (times, beats))
    source = SimpleNamespace(fetal_beats=fiber, fetal_source=SimpleNamespace(time=times))
    ref = SimpleNamespace(mic_beats=nst, mic=SimpleNamespace(time=times))
    stats = report.trace_summary(source, ref)
    assert stats["beats_fiber"] == stats["beats_nst"] == 3
    assert stats["mean_fiber_bpm"] == stats["median_fiber_bpm"] == 120
    assert stats["mean_nst_bpm"] == 110
    assert stats["bias_bpm"] == 10 and stats["sd_diff_bpm"] == 0
    assert stats["duration_s"] == 2 and stats["paired_grid_points"] == 8
