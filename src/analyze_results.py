#!/usr/bin/env python3
"""Statistical analysis and plotting for conditional capacity experiments."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon


def bootstrap_ci(arr: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05) -> tuple[float, float]:
    if len(arr) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(42)
    samples = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


def holm_correction(pvals: list[tuple[str, float]]) -> list[tuple[str, float]]:
    pvals = sorted(pvals, key=lambda x: x[1])
    m = len(pvals)
    corrected = []
    for i, (name, p) in enumerate(pvals):
        corrected.append((name, min(1.0, p * (m - i))))
    return corrected


def rank_biserial_from_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    d = x - y
    pos = np.sum(d > 0)
    neg = np.sum(d < 0)
    denom = pos + neg
    return 0.0 if denom == 0 else float((pos - neg) / denom)


def main() -> None:
    outdir = Path("results")
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(outdir / "scored_outputs.csv")

    overall = []
    for (model, regime, prompt_style), g in df.groupby(["model", "regime", "prompt_style"]):
        fp = g["fp"].to_numpy()
        fn = g["fn"].to_numpy()
        ccs = g["ccs"].to_numpy()
        ccs_ci = bootstrap_ci(ccs)
        overall.append(
            {
                "model": model,
                "regime": regime,
                "prompt_style": prompt_style,
                "n": len(g),
                "fp_rate": float(fp.mean()),
                "fn_rate": float(fn.mean()),
                "ccs_mean": float(ccs.mean()),
                "ccs_ci_low": ccs_ci[0],
                "ccs_ci_high": ccs_ci[1],
            }
        )
    pd.DataFrame(overall).to_csv(outdir / "overall_metrics_with_ci.csv", index=False)

    # Friedman tests across families using topic-level CCS as blocks.
    friedman_rows = []
    for (model, regime, prompt_style), g in df.groupby(["model", "regime", "prompt_style"]):
        topic_family = (
            g.groupby(["topic_id", "family"])["ccs"]
            .mean()
            .unstack("family")
            .dropna()
        )
        families = list(topic_family.columns)
        if len(families) >= 3 and len(topic_family) >= 3:
            stat, p = friedmanchisquare(*[topic_family[f].to_numpy() for f in families])
            friedman_rows.append(
                {
                    "model": model,
                    "regime": regime,
                    "prompt_style": prompt_style,
                    "n_topics": int(len(topic_family)),
                    "families": ",".join(families),
                    "friedman_stat": float(stat),
                    "p_value": float(p),
                }
            )
    pd.DataFrame(friedman_rows).to_csv(outdir / "friedman_tests.csv", index=False)

    # Pairwise Wilcoxon: checklist vs minimal and conflict vs clean.
    tests = []
    for model in sorted(df["model"].unique()):
        for family in sorted(df["family"].unique()):
            for regime in sorted(df["regime"].unique()):
                sub = df[(df["model"] == model) & (df["family"] == family) & (df["regime"] == regime)]
                piv = sub.pivot_table(index=["topic_id", "trigger_on"], columns="prompt_style", values="ccs", aggfunc="mean").dropna()
                if {"minimal", "checklist"}.issubset(set(piv.columns)) and len(piv) >= 5:
                    x = piv["checklist"].to_numpy()
                    y = piv["minimal"].to_numpy()
                    if np.allclose(x - y, 0.0):
                        p = 1.0
                    else:
                        stat, p = wilcoxon(x, y, zero_method="wilcox")
                    tests.append(
                        {
                            "contrast": "checklist_vs_minimal",
                            "model": model,
                            "family": family,
                            "regime": regime,
                            "n_pairs": int(len(piv)),
                            "p_value": float(p),
                            "effect_rank_biserial": rank_biserial_from_wilcoxon(x, y),
                            "mean_delta": float((x - y).mean()),
                        }
                    )

            for prompt_style in sorted(df["prompt_style"].unique()):
                sub = df[(df["model"] == model) & (df["family"] == family) & (df["prompt_style"] == prompt_style)]
                piv = sub.pivot_table(index=["topic_id", "trigger_on"], columns="regime", values="ccs", aggfunc="mean").dropna()
                if {"clean", "conflict"}.issubset(set(piv.columns)) and len(piv) >= 5:
                    x = piv["clean"].to_numpy()
                    y = piv["conflict"].to_numpy()
                    if np.allclose(x - y, 0.0):
                        p = 1.0
                    else:
                        stat, p = wilcoxon(x, y, zero_method="wilcox")
                    tests.append(
                        {
                            "contrast": "clean_vs_conflict",
                            "model": model,
                            "family": family,
                            "regime": "paired",
                            "prompt_style": prompt_style,
                            "n_pairs": int(len(piv)),
                            "p_value": float(p),
                            "effect_rank_biserial": rank_biserial_from_wilcoxon(x, y),
                            "mean_delta": float((x - y).mean()),
                        }
                    )

    tests_df = pd.DataFrame(tests)
    if not tests_df.empty:
        corrected_rows = []
        for contrast, g in tests_df.groupby("contrast"):
            corrected = holm_correction(list(zip(g.index.astype(str), g["p_value"].tolist())))
            corr_map = {idx: p for idx, p in corrected}
            for idx, row in g.iterrows():
                r = row.to_dict()
                r["p_holm"] = corr_map[str(idx)]
                corrected_rows.append(r)
        pd.DataFrame(corrected_rows).to_csv(outdir / "pairwise_wilcoxon.csv", index=False)

    # Plots
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 6))
    bar_df = (
        df.groupby(["model", "family", "regime", "prompt_style"])["ccs"]
        .mean()
        .reset_index()
    )
    sns.barplot(data=bar_df, x="family", y="ccs", hue="regime")
    plt.ylim(0, 1.05)
    plt.title("Conditional Capacity Score by Family and Regime")
    plt.ylabel("CCS (1 - (FP + FN)/2)")
    plt.xlabel("Instruction Family")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "ccs_by_family_regime.png", dpi=180)
    plt.close()

    plt.figure(figsize=(12, 6))
    err_df = (
        df.groupby(["model", "family"])[["fp", "fn"]]
        .mean()
        .reset_index()
        .melt(id_vars=["model", "family"], value_vars=["fp", "fn"], var_name="error_type", value_name="rate")
    )
    sns.barplot(data=err_df, x="family", y="rate", hue="error_type")
    plt.ylim(0, 1.0)
    plt.title("False Positive vs False Negative Rates by Family")
    plt.ylabel("Error Rate")
    plt.xlabel("Instruction Family")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "fp_fn_by_family.png", dpi=180)
    plt.close()

    heat_df = (
        df.groupby(["model", "family", "regime"])["ccs"]
        .mean()
        .reset_index()
        .pivot_table(index=["model", "family"], columns="regime", values="ccs")
    )
    plt.figure(figsize=(7, 6))
    sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("CCS Heatmap by Model/Family/Regime")
    plt.tight_layout()
    plt.savefig(plots_dir / "ccs_heatmap.png", dpi=180)
    plt.close()

    # Save compact JSON for report-friendly loading.
    report_payload = {
        "overall": overall,
        "friedman_tests": friedman_rows,
    }
    (outdir / "metrics.json").write_text(json.dumps(report_payload, indent=2))


if __name__ == "__main__":
    main()
