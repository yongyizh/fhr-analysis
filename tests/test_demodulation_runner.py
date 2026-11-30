import json

import numpy as np
import pytest
from scipy.io import wavfile

from analyze.data import Audio, FiberData
from analyze.demodulation_runner import prepare_demodulation, run_demodulation_pipeline
from analyze.hr import fHROutput
from analyze.plot_hr import _current_hr_func, _pairwise_r
from analyze.report_hr import report_hr
from analyze.sot import SOTResult


def signal():
    hz = 1000
    t = np.arange(12000) / hz
    envelope = 0.2 + (0.5 * (1 + np.cos(2 * np.pi * 2.4 * t))) ** 8
    return Audio(t, hz, envelope * np.sin(2 * np.pi * 215 * t))


def test_demodulation_preserves_time_and_recovers_carrier():
    raw = signal()
    band, amplitude, metadata = prepare_demodulation(FiberData(None, {"1B": raw}), "belly_1B")
    np.testing.assert_array_equal(amplitude.time, raw.time)
    assert amplitude.data.shape == raw.data.shape
    assert np.isfinite(amplitude.data).all() and (amplitude.data >= 0).all()
    assert metadata['corrected_carrier_hz'] == pytest.approx(215, abs=0.5)
    with pytest.raises(ValueError, match='Unknown'):
        prepare_demodulation(FiberData(None, {"1B": raw}), "2D")
    with pytest.raises(ValueError, match='Nyquist'):
        prepare_demodulation(FiberData(None, {"1B": raw}), bandpass_hz=(200, 600))


def test_reports_use_corrected_beats_for_corrected_evaluation(tmp_path):
    audio = signal()
    ref = np.cumsum(0.42 + 0.02 * np.sin(np.arange(24)))
    pred = ref + np.where(ref >= 5, 0.3, 0)
    sot = SOTResult(ppg=None, ppg_beats=None, mic=audio, mic_beats=ref.copy())
    result = fHROutput(audio, pred, None, None)
    log = tmp_path / 'nst_dropouts.csv'
    log.write_text('time_s,seconds_lost\n5,0.3\n')
    report_hr(sot, log, tmp_path)(result)
    metrics = json.loads((tmp_path / 'hr_metrics.json').read_text())
    assert metrics['scores']['corrected']['pearson_r'] == pytest.approx(1)
    assert metrics['scores']['corrected']['mae_bpm'] == pytest.approx(0)
    assert metrics['scores']['corrected']['best_corr'] == pytest.approx(1)
    np.testing.assert_array_equal(sot.mic_beats, ref)
    assert (tmp_path / 'corrected/evaluation_v3.png').exists()
    hr = _current_hr_func()
    expected = _pairwise_r([('prediction', *hr(pred, (90, 280))),
                           ('reference', *hr(ref, (90, 280)))])
    assert metrics['scores']['raw']['pearson_r'] == pytest.approx(expected[('prediction', 'reference')][0])


def test_complete_recording_pipeline(tmp_path):
    raw = signal()
    np.save(tmp_path / 'ps4000.npy', np.column_stack((raw.time, raw.data, raw.data)))
    np.save(tmp_path / 'ps3000a.npy', np.column_stack((raw.time, raw.data, raw.data, raw.data, raw.data)))
    ppg_t = np.arange(600) / 50
    np.save(tmp_path / 'pvs.npy', np.column_stack((ppg_t, np.sin(2*np.pi*1.2*ppg_t))))
    wavfile.write(tmp_path / 'microphone.wav', raw.hz, raw.data.astype('float32'))
    out = tmp_path / 'reports'
    results = run_demodulation_pipeline('synthetic', (0, 11), tmp_path, out=out)
    assert set(results) == {'bandpass_control', 'envelope_aware', 'non_aware'}
    assert (out / 'run.json').exists()
    for name, evaluation in results.items():
        assert evaluation.fetal.n_pred > 0
        metrics = json.loads((out / name / 'hr_metrics.json').read_text())
        assert metrics['scores']['raw'] == metrics['scores']['corrected']
        assert not metrics['drift_log_present']


def test_envelope_detector_recovers_modulation_rate():
    from analyze.hr.detect_v7 import v7_envelope_aware_beat_detector
    raw = signal()
    _, amplitude, _ = prepare_demodulation(FiberData(None, {'1B': raw}))
    beats = v7_envelope_aware_beat_detector(amplitude, (90, 280))['times']
    assert len(beats) > 10
    assert np.median(60 / np.diff(beats)) == pytest.approx(144, abs=8)
