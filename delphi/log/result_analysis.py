from pathlib import Path
from typing import Optional

import orjson
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from ..config import CacheConfig


def plot_firing_vs_f1(
    latent_df: pd.DataFrame, num_tokens: int, out_dir: Path, run_label: str
) -> None:
    px = import_plotly()
    out_dir.mkdir(parents=True, exist_ok=True)
    for module, module_df in latent_df.groupby("module"):
        # latent_df has one row per scored example; plot one point per latent and scorer
        module_df = module_df.drop_duplicates(["score_type", "latent_idx"]).copy()
        module_df["firing_rate"] = module_df["firing_count"] / num_tokens
        fig = px.scatter(
            module_df, x="firing_rate", y="f1_score", color="score_type", log_x=True
        )
        fig.update_layout(
            xaxis_title="Firing rate", yaxis_title="F1 score", xaxis_range=[-5.4, 0]
        )
        fig.write_image(out_dir / f"{run_label}_{module}_firing_rates.pdf")


def import_plotly():
    """Import plotly with mitigiation for MathJax bug."""
    try:
        import plotly.express as px  # type: ignore
        import plotly.io as pio  # type: ignore
    except ImportError:
        raise ImportError(
            "Plotly is not installed.\n"
            "Please install it using `pip install plotly`, "
            "or install the `[visualize]` extra."
        )
    # https://github.com/plotly/plotly.py/issues/3469 (Kaleido v0 "Loading MathJax"
    # box in PDFs). plotly >= 7 removed `pio.kaleido.scope` together with Kaleido v0
    # support, so only apply the workaround where the scope still exists.
    scope = getattr(pio.kaleido, "scope", None)
    if scope is not None:
        scope.mathjax = None
    return px


def compute_auc(df: pd.DataFrame) -> float | None:
    valid_df = df[df.probability.notna()]
    # AUC is undefined without both activating and non-activating examples
    if valid_df.activating.nunique() < 2:
        return None

    return roc_auc_score(valid_df.activating, valid_df.probability)  # type: ignore


def plot_accuracy_hist(df: pd.DataFrame, out_dir: Path):
    px = import_plotly()
    out_dir.mkdir(exist_ok=True, parents=True)
    for label in df["score_type"].unique():
        fig = px.histogram(
            df[df["score_type"] == label],
            x="accuracy",
            nbins=100,
            title=f"Accuracy distribution: {label}",
        )
        fig.write_image(out_dir / f"{label}_accuracy.pdf")


def plot_roc_curve(df: pd.DataFrame, out_dir: Path):
    # one curve per scorer, so that each matches the AUC reported for it
    curves = []
    for label, score_type_df in df.groupby("score_type"):
        auc = compute_auc(score_type_df)
        if auc is None:
            continue
        # filter out NANs
        valid_df = score_type_df[score_type_df.probability.notna()]
        fpr, tpr, _ = roc_curve(valid_df.activating, valid_df.probability)
        curves.append((label, fpr, tpr, auc))
    if not curves:
        return

    import_plotly()
    import plotly.graph_objects as go  # type: ignore

    fig = go.Figure(
        data=[
            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{label} (AUC={auc:.3f})")
            for label, fpr, tpr, auc in curves
        ]
        + [go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"))]
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="FPR",
        yaxis_title="TPR",
    )
    out_dir.mkdir(exist_ok=True, parents=True)
    fig.write_image(out_dir / "roc_curve.pdf")


def compute_confusion(df: pd.DataFrame, threshold: float = 0.5) -> dict:
    df_valid = df[df["prediction"].notna()]
    act = df_valid["activating"].astype(bool)

    total = len(df_valid)
    pos = act.sum()
    neg = total - pos

    tp = ((df_valid.prediction >= threshold) & act).sum()
    tn = ((df_valid.prediction < threshold) & ~act).sum()
    fp = ((df_valid.prediction >= threshold) & ~act).sum()
    fn = ((df_valid.prediction < threshold) & act).sum()

    assert fp <= neg and tn <= neg and tp <= pos and fn <= pos

    return dict(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        total_examples=total,
        total_positives=pos,
        total_negatives=neg,
        failed_count=len(df) - total,
    )


def compute_classification_metrics(conf: dict) -> dict:
    tp = conf["true_positives"]
    tn = conf["true_negatives"]
    fp = conf["false_positives"]
    fn = conf["false_negatives"]
    total = conf["total_examples"]
    pos = conf["total_positives"]
    neg = conf["total_negatives"]

    assert pos + neg == total, "pos + neg must equal total"

    # accuracy = (tp + tn) / total if total > 0 else 0
    balanced_accuracy = (
        (tp / pos if pos > 0 else 0) + (tn / neg if neg > 0 else 0)
    ) / 2

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / pos if pos > 0 else 0
    f1 = (
        2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
    )

    return dict(
        precision=precision,
        recall=recall,
        f1_score=f1,
        accuracy=balanced_accuracy,
        true_positive_rate=tp / pos if pos > 0 else 0,
        true_negative_rate=tn / neg if neg > 0 else 0,
        false_positive_rate=fp / neg if neg > 0 else 0,
        false_negative_rate=fn / pos if pos > 0 else 0,
        total_examples=total,
        total_positives=pos,
        total_negatives=neg,
        positive_class_ratio=pos / total if total > 0 else 0,
        negative_class_ratio=neg / total if total > 0 else 0,
    )


def load_data(scores_path: Path, modules: list[str]):
    """Load all on-disk data into a single DataFrame."""

    def parse_score_file(path: Path) -> pd.DataFrame:
        """
        Load a score file and return a raw DataFrame
        """
        try:
            data = orjson.loads(path.read_bytes())
        except orjson.JSONDecodeError:
            print(f"Error decoding JSON from {path}. Skipping file.")
            return pd.DataFrame()

        latent_idx = int(path.stem.split("latent")[-1])

        return pd.DataFrame(
            [
                {
                    "text": "".join(ex["str_tokens"]),
                    "distance": ex["distance"],
                    "activating": ex["activating"],
                    "prediction": ex["prediction"],
                    "probability": ex["probability"],
                    "correct": ex["correct"],
                    "activations": ex["activations"],
                    "latent_idx": latent_idx,
                }
                for ex in data
            ]
        )

    counts_file = scores_path.parent / "log" / "hookpoint_firing_counts.pt"
    counts = torch.load(counts_file, weights_only=True) if counts_file.exists() else {}
    if not all(module in counts for module in modules):
        print("Missing firing counts for some modules, setting counts to None.")
        print(f"Missing modules: {[m for m in modules if m not in counts]}")
        counts = None

    # Collect per-latent data
    latent_dfs = []
    for score_type_dir in scores_path.iterdir():
        if not score_type_dir.is_dir():
            continue
        for module in modules:
            # Score files are named f"{module}_latent{idx}" (see Latent.__str__);
            # match the full module name so that e.g. "layers.1" does not also
            # pick up the files of "layers.10"
            safe_module = module.replace("/", "--")
            for file in score_type_dir.glob(f"{safe_module}_latent*"):
                latent_idx = int(file.stem.split("latent")[-1])

                latent_df = parse_score_file(file)
                latent_df["score_type"] = score_type_dir.name
                latent_df["module"] = module
                latent_df["latent_idx"] = latent_idx
                if counts:
                    latent_df["firing_count"] = (
                        counts[module][latent_idx].item()
                        if latent_idx < len(counts[module])
                        else None
                    )

                latent_dfs.append(latent_df)

    if not latent_dfs:
        # pd.concat raises on an empty list; log_results reports "No data found"
        return pd.DataFrame(columns=["score_type", "module", "latent_idx"]), counts

    return pd.concat(latent_dfs, ignore_index=True), counts


def frequency_weighted_f1(
    df: pd.DataFrame, counts: dict[str, torch.Tensor]
) -> float | None:
    rows = []
    for (module, latent_idx), grp in df.groupby(["module", "latent_idx"]):
        f1 = compute_classification_metrics(compute_confusion(grp))["f1_score"]
        fire = counts[module][latent_idx].item()
        rows.append(
            {
                "module": module,
                "latent_idx": latent_idx,
                "f1_score": f1,
                "firing_count": fire,
            }
        )

    latent_df = pd.DataFrame(rows)

    per_module_f1 = []
    for module in latent_df["module"].unique():
        module_df = latent_df[latent_df["module"] == module]

        # Index with the values: a pandas Series would be indexed by its labels,
        # which do not start at 0 for any module but the first
        latent_indices = torch.as_tensor(module_df["latent_idx"].to_numpy())
        firing_weights = counts[module][latent_indices].float()
        total_weight = firing_weights.sum()
        if total_weight == 0:
            continue

        f1_tensor = torch.as_tensor(module_df["f1_score"].values, dtype=torch.float32)
        module_f1 = (f1_tensor * firing_weights).sum() / firing_weights.sum()
        per_module_f1.append(module_f1)

    overall_frequency_weighted_f1 = torch.stack(per_module_f1).mean()
    return (
        overall_frequency_weighted_f1.item()
        if not overall_frequency_weighted_f1.isnan()
        else None
    )


def get_agg_metrics(
    latent_df: pd.DataFrame, counts: Optional[dict[str, torch.Tensor]]
) -> pd.DataFrame:
    processed_rows = []
    for score_type, group_df in latent_df.groupby("score_type"):
        conf = compute_confusion(group_df)
        class_m = compute_classification_metrics(conf)
        auc = compute_auc(group_df)
        f1_w = frequency_weighted_f1(group_df, counts) if counts else None

        row = {
            "score_type": score_type,
            **conf,
            **class_m,
            "auc": auc,
            "weighted_f1": f1_w,
        }
        processed_rows.append(row)

    return pd.DataFrame(processed_rows)


def add_latent_f1(latent_df: pd.DataFrame) -> pd.DataFrame:
    """Add each latent's un-weighted F1 under each scorer to every example row."""
    keys = ["score_type", "module", "latent_idx"]
    f1s = (
        latent_df.groupby(keys)
        .apply(
            lambda g: compute_classification_metrics(compute_confusion(g))["f1_score"]
        )
        .reset_index(name="f1_score")
    )
    return latent_df.merge(f1s, on=keys)


def get_latent_accuracy(latent_df: pd.DataFrame) -> pd.DataFrame:
    """Class-balanced accuracy of each latent, for each scorer."""
    rows = []
    for (score_type, module, latent_idx), grp in latent_df.groupby(
        ["score_type", "module", "latent_idx"]
    ):
        conf = compute_confusion(grp)
        # a latent without any parsed prediction has no accuracy
        if conf["total_examples"] == 0:
            continue
        rows.append(
            {
                "score_type": score_type,
                "module": module,
                "latent_idx": latent_idx,
                "accuracy": compute_classification_metrics(conf)["accuracy"],
            }
        )
    return pd.DataFrame(
        rows, columns=["score_type", "module", "latent_idx", "accuracy"]
    )


def log_results(
    scores_path: Path, viz_path: Path, modules: list[str], scorer_names: list[str]
):
    import_plotly()

    latent_df, counts = load_data(scores_path, modules)
    latent_df = latent_df[latent_df["score_type"].isin(scorer_names)]
    if latent_df.empty:
        print("No data found")
        return

    latent_df = add_latent_f1(latent_df)
    if counts:
        # Load config for run
        with open(scores_path.parent / "run_config.json", "r") as f:
            run_cfg = orjson.loads(f.read())

        # Firing counts were collected over the run's cached tokens
        n_tokens = run_cfg.get("cache_cfg", {}).get("n_tokens", CacheConfig.n_tokens)
        plot_firing_vs_f1(
            latent_df,
            num_tokens=n_tokens,
            out_dir=viz_path,
            run_label=scores_path.name,
        )
        dead = sum((counts[m] == 0).sum().item() for m in modules)
        print(f"Number of dead features: {dead}")
        # latent_df has one row per scored example, so count distinct latents
        n_interpreted = latent_df.groupby(["module", "latent_idx"]).ngroups
        print(f"Number of interpreted live features: {n_interpreted}")

        constructor_cfg = run_cfg.get("constructor_cfg", {})
        min_examples = constructor_cfg.get("min_examples", None)
        print("min examples", min_examples)

        if min_examples is not None:
            uninterpretable_features = sum(
                [(counts[m] < min_examples).sum() for m in modules]
            )
            print(
                f"Number of features below the interpretation firing"
                f" count threshold: {uninterpretable_features}"
            )

    plot_roc_curve(latent_df, viz_path)

    processed_df = get_agg_metrics(latent_df, counts)

    plot_accuracy_hist(get_latent_accuracy(latent_df), viz_path)

    for score_type in processed_df.score_type.unique():
        score_type_summary = processed_df[processed_df.score_type == score_type].iloc[0]
        print(f"\n--- {score_type.title()} Metrics ---")
        print(f"Class-Balanced Accuracy: {score_type_summary['accuracy']:.3f}")
        print(f"F1 Score: {score_type_summary['f1_score']:.3f}")
        if score_type_summary["weighted_f1"] is not None:
            print(
                f"Frequency-Weighted F1 Score: {score_type_summary['weighted_f1']:.3f}"
            )
            print("Frequency-weighted F1 is averaged over hookpoints.")
        print(f"Precision: {score_type_summary['precision']:.3f}")
        print(f"Recall: {score_type_summary['recall']:.3f}")
        # Only print AUC if unbalanced AUC is not -1.
        if score_type_summary["auc"] is not None:
            print(f"AUC: {score_type_summary['auc']:.3f}")
        else:
            print("AUC not available: needs probabilities for both classes.")

        fractions_failed = [
            score_type_summary["failed_count"]
            / (
                score_type_summary["total_examples"]
                + score_type_summary["failed_count"]
            )
        ]
        print(f"""Average fraction of failed examples: \
{sum(fractions_failed) / len(fractions_failed)}""")

        print("\nConfusion Matrix:")
        print(
            f"True Positive Rate:  {score_type_summary['true_positive_rate']:.3f} "
            f"({score_type_summary['true_positives'].sum()})"
        )
        print(
            f"True Negative Rate:  {score_type_summary['true_negative_rate']:.3f} "
            f"({score_type_summary['true_negatives'].sum()})"
        )
        print(
            f"False Positive Rate: {score_type_summary['false_positive_rate']:.3f} "
            f"({score_type_summary['false_positives'].sum()})"
        )
        print(
            f"False Negative Rate: {score_type_summary['false_negative_rate']:.3f} "
            f"({score_type_summary['false_negatives'].sum()})"
        )

        print("\nClass Distribution:")
        print(f"""Positives: {score_type_summary["total_positives"].sum():.0f}""")
        print(f"""Negatives: {score_type_summary["total_negatives"].sum():.0f}""")
        print(f"Total: {score_type_summary['total_examples'].sum():.0f}")
