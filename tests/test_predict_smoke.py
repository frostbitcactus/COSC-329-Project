from src.predict import predict
from tests.conftest import FIXTURES, ROOT


def test_predict_prints_nonempty_call_list(tmp_path, capsys):
    calls = predict("AAA", "2014J", "midterm", 0.2, model="xgb", config=str(ROOT / "configs" / "main.yaml"),
                    raw_dir=str(FIXTURES), out_dir=str(tmp_path), n_jobs=1)
    out = capsys.readouterr().out
    assert len(calls) > 0
    assert "CALL LIST" in out and "HOW DID WE DO" in out
    assert (tmp_path / "demo" / "AAA_2014J.csv").exists()
    assert calls["risk"].between(0, 1).all()
    assert calls["risk"].is_monotonic_decreasing


def test_predict_other_models(tmp_path, capsys):
    for m in ("logreg", "svm"):
        calls = predict("BBB", "2014J", "midterm", 0.2, model=m, config=str(ROOT / "configs" / "main.yaml"),
                        raw_dir=str(FIXTURES), out_dir=str(tmp_path), n_jobs=1)
        assert len(calls) > 0
