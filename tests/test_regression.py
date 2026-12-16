from pathlib import Path
import pytest
from regression import load_data, evaluate, predict

DATA = Path(__file__).resolve().parents[1] / "data.csv"

def test_original_data_and_baseline():
    df = load_data(DATA)
    report = evaluate(df)
    assert report["rows"] == 10
    assert report["models"]["linear"]["mae"] < report["models"]["mean_baseline"]["mae"]
    assert report["models"]["linear"]["rmse"] >= 0

def test_prediction():
    df = load_data(DATA)
    assert 0 <= predict(df,5) <= 100
    with pytest.raises(ValueError):
        predict(df,20)

def test_invalid_data(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("Hours,Scores\n1,45\n2,200\n3,50\n")
    with pytest.raises(ValueError):
        load_data(p)
