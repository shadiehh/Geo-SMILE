"""The ``geosmile run`` command on a small synthetic dataset."""

import json

import numpy as np
import pandas as pd
import pytest

from geosmile.cli import main


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    n = 240
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    frame["x"] = rng.uniform(0, 10, n)
    frame["y"] = rng.uniform(0, 10, n)
    frame["target"] = (
        2 * frame["f0"] + frame["f1"] + np.sin(frame["x"]) + 0.1 * rng.normal(size=n)
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def test_run_writes_tables_and_metrics(dataset, tmp_path):
    out = tmp_path / "out"
    main(
        [
            "run",
            str(dataset),
            "--target",
            "target",
            "--coords",
            "x",
            "y",
            "--groups",
            "15",
            "--n-perturb",
            "300",
            "--seeds",
            "1",
            "2",
            "--reference-features",
            "f0",
            "f1",
            "--model",
            "hist_gb",
            "--no-maps",
            "--out",
            str(out),
        ]
    )
    feature = pd.read_csv(out / "feature_global.csv")
    assert feature["player"].iloc[0] in {"f0", "f1"}  # the two real drivers lead
    geo = pd.read_csv(out / "geosensitivity.csv")
    assert len(geo) == 15
    assert geo["rank"].tolist() == list(range(1, 16))
    assert (
        geo["abs_geosensitivity"].diff().dropna() <= 1e-12
    ).all()  # sorted by magnitude
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["fidelity"]) == {"feature", "geo"}
    assert metrics["consistency"]["feature"]["seeds"] == [1, 2]
    assert metrics["accuracy_feature"]["TP"] >= 1
    assert (out / "feature_local.csv").exists()
    assert (out / "run_config.json").exists()


def test_run_needs_two_coordinate_columns(dataset, tmp_path):
    with pytest.raises(SystemExit):
        main(["run", str(dataset), "--target", "target", "--out", str(tmp_path / "o")])
