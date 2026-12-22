import json

import numpy as np
import pandas as pd
import torch

from delphi.config import CacheConfig, ConstructorConfig, RunConfig, SamplerConfig
from delphi.log.result_analysis import (
    add_latent_f1,
    compute_auc,
    compute_confusion,
    get_agg_metrics,
    load_data,
)


def test_failed_count_counts_dropped_predictions():
    """
    compute_confusion must report how many examples the scorer failed to
    produce a (parseable) prediction for. Failed examples are stored with a
    None/NaN ``prediction`` by the classifier and are dropped by the
    ``prediction.notna()`` filter, so ``failed_count`` should equal the number
    of rows removed by that filter, i.e. ``len(df) - len(valid rows)``.
    """
    df = pd.DataFrame(
        {
            "activating": [True, False, True, False],
            # Two examples failed to be parsed -> NaN prediction.
            "prediction": [1.0, 0.0, np.nan, np.nan],
            "probability": [0.9, 0.1, np.nan, np.nan],
        }
    )

    conf = compute_confusion(df)

    assert conf["total_examples"] == 2
    assert conf["failed_count"] == 2

    # Mirror the "fraction of failed examples" computation in log_results().
    fraction_failed = conf["failed_count"] / (
        conf["total_examples"] + conf["failed_count"]
    )
    assert fraction_failed == 0.5


def test_failed_count_zero_when_all_predictions_valid():
    df = pd.DataFrame(
        {
            "activating": [True, False],
            "prediction": [1.0, 0.0],
            "probability": [0.9, 0.1],
        }
    )

    conf = compute_confusion(df)

    assert conf["total_examples"] == 2
    assert conf["failed_count"] == 0


def _example(activating: bool, prediction: bool) -> dict:
    return {
        "str_tokens": ["a"],
        "distance": 0,
        "activating": activating,
        "prediction": prediction,
        "probability": None,
        "correct": activating == prediction,
        "activations": [1.0],
    }


def _write_scores(tmp_path):
    """Detection scores for latent 0 of "layers.1" (all correct) and of
    "layers.10" (all wrong), whose name starts with "layers.1"."""
    scores = tmp_path / "scores" / "detection"
    scores.mkdir(parents=True)
    (tmp_path / "log").mkdir()
    (scores / "layers.1_latent0.txt").write_text(
        json.dumps([_example(True, True), _example(False, False)])
    )
    (scores / "layers.10_latent0.txt").write_text(
        json.dumps([_example(True, False), _example(False, True)])
    )
    counts = {"layers.1": torch.tensor([5, 3]), "layers.10": torch.tensor([7, 2])}
    torch.save(counts, tmp_path / "log" / "hookpoint_firing_counts.pt")
    return tmp_path / "scores"


def test_load_data_keeps_modules_with_shared_prefix_apart(tmp_path):
    latent_df, _ = load_data(_write_scores(tmp_path), ["layers.1", "layers.10"])

    assert latent_df.groupby("module").size().to_dict() == {
        "layers.1": 2,
        "layers.10": 2,
    }
    layers_1 = latent_df[latent_df["module"] == "layers.1"]
    assert (layers_1["activating"] == layers_1["prediction"]).all()
    # firing counts are looked up by latent index
    assert layers_1["firing_count"].tolist() == [5, 5]


def test_frequency_weighted_f1_with_several_modules(tmp_path):
    latent_df, counts = load_data(_write_scores(tmp_path), ["layers.1", "layers.10"])

    metrics = get_agg_metrics(latent_df, counts)

    # per-module F1 is 1.0 for "layers.1" and 0.0 for "layers.10"
    assert metrics["weighted_f1"].tolist() == [0.5]


def test_logging_without_firing_counts_keeps_classification_metrics(
    monkeypatch, tmp_path, capsys
):
    from delphi.log import result_analysis as analysis

    frame = pd.DataFrame(
        {
            "module": ["layers.1", "layers.1"],
            "latent_idx": [0, 0],
            "score_type": ["detection", "detection"],
            "activating": [True, False],
            "prediction": [True, False],
            "probability": [None, None],
        }
    )
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, None))
    monkeypatch.setattr(
        analysis,
        "plot_firing_vs_f1",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Missing counts must skip the firing-rate plot")
        ),
    )
    monkeypatch.setattr(analysis, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(analysis, "plot_accuracy_hist", lambda *args: None)
    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection"]
    )
    assert "Class-Balanced Accuracy: 1.000" in capsys.readouterr().out


def test_logging_counts_interpreted_features_not_examples(
    monkeypatch, tmp_path, capsys
):
    from delphi.log import result_analysis as analysis

    # two scored latents with three examples each
    frame = pd.DataFrame(
        {
            "module": ["layers.1"] * 6,
            "latent_idx": [0, 0, 0, 1, 1, 1],
            "score_type": ["detection"] * 6,
            "activating": [True, False, True, True, False, True],
            "prediction": [True, False, True, True, False, False],
            "probability": [None] * 6,
        }
    )
    counts = {"layers.1": torch.tensor([5, 3, 0])}
    (tmp_path / "run_config.json").write_text(json.dumps({}))
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, counts))
    monkeypatch.setattr(analysis, "plot_firing_vs_f1", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(analysis, "plot_accuracy_hist", lambda *args: None)
    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection"]
    )
    assert "Number of interpreted live features: 2\n" in capsys.readouterr().out


def test_logging_empty_scores_returns_before_plotting(monkeypatch, tmp_path, capsys):
    from delphi.log import result_analysis as analysis

    frame = pd.DataFrame(columns=["score_type"])
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, None))
    analysis.log_results(tmp_path / "scores", tmp_path / "viz", [], ["detection"])
    assert "No data found" in capsys.readouterr().out


def test_result_analysis_imports_without_plotly(monkeypatch):
    """plotly is an optional extra (`[visualize]`); `delphi.__main__` imports this
    module unconditionally, so importing it must not require plotly."""
    import importlib
    import sys

    for name in [m for m in sys.modules if m == "plotly" or m.startswith("plotly.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.delitem(sys.modules, "delphi.log.result_analysis", raising=False)

    analysis = importlib.import_module("delphi.log.result_analysis")
    assert callable(analysis.log_results)


def test_load_data_without_score_files_returns_empty_frame(tmp_path):
    """A run that scored no latents leaves no score files behind."""
    (tmp_path / "scores" / "detection").mkdir(parents=True)

    latent_df, _ = load_data(tmp_path / "scores", ["layers.1"])

    assert latent_df.empty


def test_logging_without_score_files_reports_no_data(monkeypatch, tmp_path, capsys):
    from delphi.log import result_analysis as analysis

    (tmp_path / "scores" / "detection").mkdir(parents=True)
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)

    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection"]
    )

    assert "No data found" in capsys.readouterr().out


def test_auc_is_none_when_only_one_class_has_probabilities():
    """AUC is undefined with one class: scikit-learn >= 1.6 returns NaN and
    older versions raise. This happens with n_non_activating=0 or when every
    non-activating example failed to parse."""
    df = pd.DataFrame(
        {
            "activating": [True, True, False],
            "prediction": [1.0, 0.0, np.nan],
            "probability": [0.9, 0.2, np.nan],
        }
    )

    assert compute_auc(df) is None
    assert compute_auc(df.iloc[:0]) is None


def test_logging_with_single_class_scores_reports_no_auc(monkeypatch, tmp_path, capsys):
    from delphi.log import result_analysis as analysis

    frame = pd.DataFrame(
        {
            "module": ["layers.1"] * 3,
            "latent_idx": [0, 0, 0],
            "score_type": ["detection"] * 3,
            "activating": [True, True, True],
            "prediction": [True, False, True],
            "probability": [0.8, 0.3, 0.9],
        }
    )
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, None))
    monkeypatch.setattr(analysis, "plot_accuracy_hist", lambda *args: None)
    monkeypatch.setattr(
        analysis,
        "roc_curve",
        lambda *args: (_ for _ in ()).throw(
            AssertionError("A ROC curve needs both classes")
        ),
    )
    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection"]
    )
    out = capsys.readouterr().out
    assert "Recall: 0.667" in out
    assert "AUC: nan" not in out


def test_firing_rate_uses_the_runs_token_count(monkeypatch, tmp_path):
    from delphi.log import result_analysis as analysis

    frame = pd.DataFrame(
        {
            "module": ["layers.1"] * 2,
            "latent_idx": [0, 0],
            "score_type": ["detection"] * 2,
            "activating": [True, False],
            "prediction": [True, False],
            "probability": [None, None],
        }
    )
    counts = {"layers.1": torch.tensor([5, 3])}
    RunConfig(
        cache_cfg=CacheConfig(n_tokens=2_000_000),
        constructor_cfg=ConstructorConfig(),
        sampler_cfg=SamplerConfig(),
    ).save_json(tmp_path / "run_config.json")
    num_tokens = []
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, counts))
    monkeypatch.setattr(
        analysis,
        "plot_firing_vs_f1",
        lambda *args, **kwargs: num_tokens.append(kwargs["num_tokens"]),
    )
    monkeypatch.setattr(analysis, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(analysis, "plot_accuracy_hist", lambda *args: None)
    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection"]
    )
    assert num_tokens == [2_000_000]


def test_accuracy_histogram_gets_one_accuracy_per_latent(monkeypatch, tmp_path):
    from delphi.log import result_analysis as analysis

    # two scorers x two latents; latent 2 of fuzz has no parsed prediction
    frame = pd.DataFrame(
        {
            "module": ["layers.1"] * 10,
            "latent_idx": [0, 0, 1, 1, 0, 0, 1, 1, 2, 2],
            "score_type": ["detection"] * 4 + ["fuzz"] * 6,
            "activating": [True, False] * 5,
            "prediction": [True, False, False, False, True, True, True, False]
            + [None, None],
            "probability": [None] * 10,
        }
    )
    plotted = []
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)
    monkeypatch.setattr(analysis, "load_data", lambda *args: (frame, None))
    monkeypatch.setattr(analysis, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(
        analysis, "plot_accuracy_hist", lambda df, out_dir: plotted.append(df)
    )
    analysis.log_results(
        tmp_path / "scores", tmp_path / "viz", ["layers.1"], ["detection", "fuzz"]
    )

    (hist_df,) = plotted
    assert hist_df[["score_type", "latent_idx", "accuracy"]].values.tolist() == [
        ["detection", 0, 1.0],
        ["detection", 1, 0.5],
        ["fuzz", 0, 0.5],
        ["fuzz", 1, 1.0],
    ]


def test_roc_curve_has_one_curve_per_scorer(monkeypatch, tmp_path):
    """Scorers' probabilities are not comparable, so pooling them gives a curve
    whose AUC matches none of the per-scorer AUCs in the summary."""
    import sys
    import types

    from delphi.log import result_analysis as analysis

    frame = pd.DataFrame(
        {
            "score_type": ["detection"] * 4 + ["fuzz"] * 4 + ["simulation"] * 2,
            "activating": [True, True, False, False] * 2 + [True, False],
            "probability": [0.9, 0.6, 0.5, 0.1, 0.4, 0.3, 0.2, 0.1] + [np.nan, np.nan],
        }
    )

    class Scatter:
        def __init__(self, **kwargs):
            self.name = kwargs.get("name")

    class Figure:
        def __init__(self, data):
            self.data = data
            figures.append(self)

        def update_layout(self, **kwargs):
            pass

        def write_image(self, path):
            pass

    figures = []
    go = types.ModuleType("plotly.graph_objects")
    go.Scatter, go.Figure = Scatter, Figure  # type: ignore
    plotly = types.ModuleType("plotly")
    plotly.graph_objects = go  # type: ignore
    monkeypatch.setitem(sys.modules, "plotly", plotly)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", go)
    monkeypatch.setattr(analysis, "import_plotly", lambda: None)

    analysis.plot_roc_curve(frame, tmp_path)

    (fig,) = figures
    # the pooled curve has AUC 0.875: fuzz positives rank below a detection negative
    assert [trace.name for trace in fig.data] == [
        "detection (AUC=1.000)",
        "fuzz (AUC=1.000)",
        None,
    ]


def test_import_plotly_without_kaleido_scope(monkeypatch):
    """plotly >= 7 removed `plotly.io.kaleido.scope` (Kaleido v0 support), so
    `import_plotly()` must not assume it exists."""
    import pytest

    pio = pytest.importorskip("plotly.io")
    from delphi.log.result_analysis import import_plotly

    monkeypatch.delattr(pio.kaleido, "scope", raising=False)

    px = import_plotly()
    assert callable(px.scatter)


def test_import_plotly_disables_mathjax_with_kaleido_scope(monkeypatch):
    """Where the Kaleido v0 scope exists, the MathJax workaround still applies."""
    import types

    import pytest

    pio = pytest.importorskip("plotly.io")
    from delphi.log.result_analysis import import_plotly

    scope = types.SimpleNamespace(mathjax="https://cdn.example/mathjax.js")
    monkeypatch.setattr(pio.kaleido, "scope", scope, raising=False)

    import_plotly()
    assert scope.mathjax is None


def test_latent_f1_is_computed_per_scorer():
    """A latent the detection scorer gets right and the fuzzing scorer gets wrong
    must not be reported with one F1 that blends the two scorers' examples."""
    rows = []
    for score_type, correct in [("detection", True), ("fuzz", False)]:
        for activating in [True, True, False, False]:
            prediction = activating if correct else not activating
            rows.append(
                {
                    "score_type": score_type,
                    "module": "layers.0",
                    "latent_idx": 0,
                    "activating": activating,
                    "prediction": float(prediction),
                }
            )

    with_f1 = add_latent_f1(pd.DataFrame(rows))

    f1 = with_f1.groupby("score_type")["f1_score"].unique()
    assert list(f1["detection"]) == [1.0]
    assert list(f1["fuzz"]) == [0.0]
    assert len(with_f1) == len(rows)
