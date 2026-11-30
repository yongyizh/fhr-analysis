from analyze.pipeline import Pipeline


def increment(value):
    return value + 1


def test_default_ignores_old_cache_and_writes_no_cache(tmp_path):
    (tmp_path / 'sig.json').write_text('broken metadata from interrupted write')
    (tmp_path / 'increment.pkl').write_bytes(b'broken pickle')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    pipe = Pipeline([increment], str(tmp_path), min_cache_seconds=0)
    assert pipe.process(4) == 5
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_explicit_cache_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(Pipeline, 'FORCE', False)
    pipe = Pipeline([increment], str(tmp_path), min_cache_seconds=0, cache_enabled=True)
    assert pipe.process(4) == 5
    assert (tmp_path / 'increment.pkl').is_file()
    second = Pipeline([increment], str(tmp_path), min_cache_seconds=0, cache_enabled=True)
    assert second.process(4) == 5
