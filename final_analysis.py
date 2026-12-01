"""Report artifacts, paired model comparisons, and explicit H1-H3 evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from final_config import MODELS, VARIANTS, atomic_json, digest_json
from milestone_pipeline import Settings, _atomic_csv, _sha256_file, conditions, plot_heatmaps, summarize


def collect_results(result_root, split, allow_partial=False):
    frames, manifests = [], []
    for path in sorted((Path(result_root) / split).glob("*/shard-*/per_song.csv")):
        manifests.append(json.loads(path.with_name("manifest.json").read_text()))
        frames.append(pd.read_csv(path, keep_default_na=True))
    if not frames:
        raise FileNotFoundError(f"No {split} evaluation results under {result_root}")
    protocols = {digest_json(m["protocol"]) for m in manifests}
    if len(protocols) != 1:
        raise ValueError("Results have incompatible mixture, scoring, code, or selection protocols")
    for model in MODELS:
        model_manifests = [m for m in manifests if m["model"] == model]
        if len({(m["checkpoint_sha256"], m["weights_sha256"]) for m in model_manifests}) > 1:
            raise ValueError(f"Different checkpoints were evaluated across shards for {model}")
    # Check actual song WAV fingerprints across all models/shards.
    fingerprints = {}
    for manifest in manifests:
        for name, checksum in manifest["source_sha256"].items():
            if name in fingerprints and fingerprints[name] != checksum:
                raise ValueError(f"Input audio changed across evaluation jobs: {name}")
            fingerprints[name] = checksum
    all_rows = pd.concat(frames, ignore_index=True)
    if all_rows.duplicated(["model", "song", "condition"]).any():
        raise ValueError("Duplicate model/song/condition rows; do not mix multiple shard layouts")
    settings = Settings(**manifests[0]["protocol"]["settings"])
    # JSON turns tuples into lists; grid functions accept either.
    expected_songs = 14 if split == "valid" else 50
    expected_conditions = len(conditions(settings))
    expected_keys = set((g, "none" if s is None else str(s)) for g, s in conditions(settings))
    coverage = []
    for model in MODELS:
        group = all_rows[all_rows.model == model]
        complete = len(group) == expected_songs * expected_conditions and group.song.nunique() == expected_songs
        for _, song in group.groupby("song"):
            complete &= set(zip(song.gain_db, song.snr_label.astype(str))) == expected_keys
        coverage.append({"model": model, "rows": len(group), "songs": group.song.nunique(),
                         "expected_rows": expected_songs * expected_conditions,
                         "ok_rows": int((group.status == "ok").sum()), "complete": bool(complete)})
    if not allow_partial and not all(row["complete"] for row in coverage):
        raise ValueError("Evaluation is incomplete. Finish all models/shards or explicitly use --allow-partial.")
    return all_rows, pd.DataFrame(coverage), settings, manifests[0]["protocol"]["training_ranges"]


def condition_range(gain, snr, ranges=None):
    ranges = ranges or {"gain_min": -12, "gain_max": -3, "snr_min": 5, "snr_max": 20}
    no_noise = snr is None or str(snr) == "none"
    if gain == 0 and no_noise:
        return "clean"
    outside_gain = gain != 0 and not ranges["gain_min"] <= gain <= ranges["gain_max"]
    outside_snr = not no_noise and not ranges["snr_min"] <= float(snr) <= ranges["snr_max"]
    return "outside_training_range" if outside_gain or outside_snr else "within_training_range"


def paired_comparison(rows, model, comparator, settings):
    columns = ["song", "condition", "gain_db", "snr_label", "sdr_db", "si_sdr_db"]
    a = rows[rows.model == model][columns]
    b = rows[rows.model == comparator][["song", "condition", "sdr_db", "si_sdr_db"]]
    paired = a.merge(b, on=["song", "condition"], suffixes=("", "_comparator"),
                     how="inner", validate="one_to_one")
    paired["model"], paired["comparator"] = model, comparator
    for metric in ("sdr_db", "si_sdr_db"):
        paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_comparator"]
    result = []
    for condition, group in paired.groupby("condition", sort=False):
        record = {"model": model, "comparator": comparator, "condition": condition,
                  "gain_db": group.iloc[0].gain_db, "snr_label": str(group.iloc[0].snr_label)}
        for metric in ("sdr_db", "si_sdr_db"):
            values = group[f"delta_{metric}"].replace([np.inf, -np.inf], np.nan).dropna()
            rng = np.random.default_rng(settings.seed)
            if len(values) >= 2:
                boot = rng.choice(values.to_numpy(), size=(2000, len(values)), replace=True).mean(axis=1)
                low, high = np.quantile(boot, [.025, .975])
            else:
                low, high = np.nan, np.nan
            record.update({f"{metric}_n": len(values), f"{metric}_mean_delta": values.mean(),
                f"{metric}_std_delta": values.std(ddof=1), f"{metric}_median_delta": values.median(),
                f"{metric}_q25_delta": values.quantile(.25), f"{metric}_q75_delta": values.quantile(.75),
                f"{metric}_fraction_positive": (values > 0).mean() if len(values) else np.nan,
                f"{metric}_ci95_low": low, f"{metric}_ci95_high": high})
        result.append(record)
    return paired, pd.DataFrame(result)


def hypothesis_evidence(paired_rows, settings, training_ranges=None):
    """Average within each song first: grid cells are not independent replicates."""
    panels = [("H1", "vocal", "control", "quiet"), ("H2", "noise", "control", "noise"),
              ("H3", "combined", "vocal", "combined"), ("H3", "combined", "noise", "combined")]
    evidence = []
    for hypothesis, model, comparator, panel in panels:
        group = paired_rows[(paired_rows.model == model) & (paired_rows.comparator == comparator)]
        noisy = group.snr_label.astype(str) != "none"
        if panel == "quiet":
            group = group[(group.gain_db < 0) & ~noisy]
        elif panel == "noise":
            group = group[(group.gain_db == 0) & noisy]
        else:
            group = group[(group.gain_db < 0) & noisy]
        grid = [(g, s) for g, s in conditions(settings) if
                (panel == "quiet" and g < 0 and s is None) or
                (panel == "noise" and g == 0 and s is not None) or
                (panel == "combined" and g < 0 and s is not None)]
        ranges = pd.Series([condition_range(g, s, training_ranges) for g, s in
                            zip(group.gain_db, group.snr_label)], index=group.index)
        for evaluation_range in ("all", "within_training_range", "outside_training_range"):
            subset = group if evaluation_range == "all" else group[ranges == evaluation_range]
            expected_cells = sum(evaluation_range == "all" or condition_range(g, s, training_ranges) == evaluation_range
                                 for g, s in grid)
            for metric in ("sdr_db", "si_sdr_db"):
                finite = subset.replace([np.inf, -np.inf], np.nan).dropna(subset=[f"delta_{metric}"])
                counts = finite.groupby("song").size()
                eligible = counts[counts == expected_cells].index
                means = finite[finite.song.isin(eligible)].groupby("song")[f"delta_{metric}"].mean()
                rng = np.random.default_rng(settings.seed)
                if len(means) >= 2:
                    boot = rng.choice(means.to_numpy(), size=(2000, len(means)), replace=True).mean(axis=1)
                    low, high = np.quantile(boot, [.025, .975])
                    delta = means.mean()
                    assessment = "positive" if low > 0 else "negative" if high < 0 else "inconclusive"
                else:
                    low, high, delta, assessment = np.nan, np.nan, means.mean(), "insufficient_data"
                evidence.append({"hypothesis": hypothesis, "model": model, "comparator": comparator,
                    "panel": panel, "evaluation_range": evaluation_range, "metric": metric,
                    "conditions_per_song": expected_cells, "n_songs": len(means), "mean_delta_db": delta,
                    "ci95_low": low, "ci95_high": high, "evidence": assessment,
                    "note": "Song-bootstrap descriptive interval; one training seed does not estimate seed variability"})
    return pd.DataFrame(evidence)


def analyze(result_root, split, output_dir, allow_partial=False):
    rows, coverage, settings, training_ranges = collect_results(result_root, split, allow_partial)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_csv(coverage, output_dir / "coverage.csv")
    _atomic_csv(rows, output_dir / "all_scores.csv")
    summaries = []
    for model, group in rows.groupby("model", sort=False):
        folder = output_dir / model
        summary, _ = summarize(group, folder)
        summaries.append(summary.assign(model=model))
        fig = plot_heatmaps(summary, settings, folder)
        import matplotlib.pyplot as plt
        plt.close(fig)
    summaries = pd.concat(summaries, ignore_index=True)
    _atomic_csv(summaries, output_dir / "model_summary.csv")
    pairs, changes = [], []
    comparisons = [(variant, "control") for variant in ("vocal", "noise", "combined")]
    comparisons += [("combined", "vocal"), ("combined", "noise"), ("control", "pretrained")]
    for model, comparator in comparisons:
        pair, change = paired_comparison(rows, model, comparator, settings)
        pairs.append(pair)
        changes.append(change)
    pairs = pd.concat(pairs, ignore_index=True)
    changes = pd.concat(changes, ignore_index=True)
    _atomic_csv(pairs, output_dir / "paired_model_deltas.csv")
    _atomic_csv(changes, output_dir / "paired_model_summary.csv")
    _atomic_csv(hypothesis_evidence(pairs, settings, training_ranges), output_dir / "hypothesis_evidence.csv")
    clean = changes[changes.condition == "gain0_snrnone"]
    _atomic_csv(clean, output_dir / "clean_tradeoffs.csv")
    # Select examples by a predeclared ranking, including failures, rather than
    # silently choosing only favorable songs. Export audio with the examples CLI.
    candidates = pairs[(pairs.model == "combined") & (pairs.comparator == "control")].dropna(subset=["delta_si_sdr_db"])
    examples = pd.concat([candidates.nsmallest(3, "delta_si_sdr_db").assign(example_type="largest_regression"),
                          candidates.nlargest(3, "delta_si_sdr_db").assign(example_type="largest_improvement")])
    _atomic_csv(examples, output_dir / "listening_candidates.csv")
    atomic_json(output_dir / "report_status.json", {"split": split,
        "complete": bool(coverage.complete.all()), "expected_models": list(MODELS),
        "training_ranges": training_ranges, "analysis_sha256": _sha256_file(__file__),
        "primary_metric": "mean per-song joint-stereo SI-SDR",
        "uncertainty": "Bootstrap over songs; not independent training seeds"})
    _plot_comparisons(summaries, output_dir)
    return coverage, summaries, changes


def plot_training_curves(run_root, output_dir):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    reports = []
    for variant in VARIANTS:
        folder = Path(run_root) / variant
        if not (folder / "history.csv").exists():
            reports.append({"model": variant, "status": "not_available"})
            continue
        history = pd.read_csv(folder / "history.csv")
        axes[0].plot(history.step, history.training_mse, label=variant)
        axes[1].plot(history.step, history.validation_mse, label=variant)
        state = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {}
        reports.append({"model": variant, **state})
    for axis, title in zip(axes, ("Training magnitude MSE", "Fixed-panel validation magnitude MSE")):
        axis.set(xlabel="Optimizer updates", ylabel="MSE", title=title)
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    _atomic_csv(pd.DataFrame(reports), output_dir / "training_status.csv")
    return pd.DataFrame(reports), fig


def _plot_comparisons(summaries, output_dir):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for model in MODELS:
        group = summaries[summaries.model == model]
        quiet = group[group.snr_label.astype(str) == "none"].sort_values("gain_db")
        noise = group[(group.gain_db == 0) & (group.snr_label.astype(str) != "none")].copy()
        noise["snr_numeric"] = pd.to_numeric(noise.snr_label)
        noise = noise.sort_values("snr_numeric")
        axes[0].plot(quiet.gain_db, quiet.si_sdr_db_mean, marker="o", label=model)
        axes[1].plot(noise.snr_numeric, noise.si_sdr_db_mean, marker="o", label=model)
    axes[0].set(xlabel="Vocal gain (dB), no added noise", ylabel="Mean vocal SI-SDR (dB)", title="Quiet-vocal robustness")
    axes[1].set(xlabel="Music-to-noise SNR (dB), original vocals", ylabel="Mean vocal SI-SDR (dB)", title="Noise robustness")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.savefig(Path(output_dir) / "robustness_curves.png", dpi=180)
    plt.close(fig)
