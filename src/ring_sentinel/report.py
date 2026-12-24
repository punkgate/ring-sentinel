"""Aggregate multi-seed runs into statistics, a markdown report and static figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from ring_sentinel.eval.metrics import RELIABILITY_EDGES  # noqa: E402
from ring_sentinel.eval.stress import SCENARIOS  # noqa: E402
from ring_sentinel.models.train import DEPLOYABLE, GRID, SPECS  # noqa: E402

P = "P_graph_delayed_feedback"
BASELINES = ["B2_graph_naive", "B2_graph_matured_only", "B1_tabular_naive"]
ORDER = [P, "B2_graph_naive", "B2_graph_matured_only", "B1_tabular_naive", "ORACLE_graph_true_labels"]
SHORT = {P: "P: graph + delayed-feedback loss", "B2_graph_naive": "B2-naive: graph, naive labels",
         "B2_graph_matured_only": "B2-matured: graph, matured labels", "B1_tabular_naive": "B1: tabular, naive labels",
         "ORACLE_graph_true_labels": "Oracle: graph, true labels"}
COLOR = {P: "#257de0", "B2_graph_naive": "#f47230", "B2_graph_matured_only": "#00b894",
         "B1_tabular_naive": "#f2a600", "ORACLE_graph_true_labels": "#666666"}
METRICS = ["pr_auc", "recall@0.1%fpr", "recall@0.5%fpr", "ece", "regret", "friction_cost", "fraud_loss",
           "mean_p_vs_rate", "decline_rate"]
LOWER_BETTER = {"ece", "regret", "friction_cost", "fraud_loss"}
PAIRED = ["pr_auc", "recall@0.1%fpr", "recall@0.5%fpr", "ece", "regret"]
NICE = {"pr_auc": "PR-AUC", "recall@0.1%fpr": "Recall @ 0.1% FPR", "recall@0.5%fpr": "Recall @ 0.5% FPR",
        "ece": "ECE", "regret": "Net $ regret", "friction_cost": "False-decline $", "fraud_loss": "Approved-fraud $",
        "mean_p_vs_rate": "mean p / rate", "decline_rate": "Decline rate"}
TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
                     "text.parse_math": False})


def _usd(x, _=None) -> str:
    return f"{'-' if x < 0 else ''}${abs(x) / 1000:.{0 if abs(x) >= 10_000 or x == 0 else 1}f}k"


BUCKET_LABEL = {"[0,10)": "$0-10", "[10,100)": "$10-100", "[100,500)": "$100-500", "[500,inf)": "$500+"}
LOG_TICKS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def ci(v) -> dict:
    v = np.asarray(v, float)
    n, m = len(v), float(v.mean())
    s = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": m, "std": s, "ci_lo": m - h, "ci_hi": m + h, "n": n, "values": v.tolist()}


def _holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def aggregate(runs: list[dict], latency: dict) -> dict:
    scen = list(SCENARIOS)
    S: dict = {"seeds": [r["seed"] for r in runs], "latency": latency}
    S["clean"] = {m: {k: ci([r["results"]["clean"][m][k] for r in runs]) for k in METRICS} for m in ORDER}

    rows, pvals = [], []
    for b in BASELINES:
        for k in PAIRED:
            d = np.array([r["results"]["clean"][P][k] - r["results"]["clean"][b][k] for r in runs])
            better = (d < 0) if k in LOWER_BETTER else (d > 0)
            ties = int((d == 0).sum())
            wins = int(better.sum())
            sign_p = float(stats.binomtest(wins, len(d) - ties, 0.5).pvalue) if len(d) > ties else 1.0
            t_p = float(stats.ttest_1samp(d, 0.0).pvalue) if d.std() > 0 else 1.0
            rows.append({"baseline": b, "metric": k, "diff": ci(d), "wins": wins, "ties": ties,
                         "sign_p": sign_p, "t_p": t_p})
            pvals.append(t_p)
    for row, a in zip(rows, _holm(pvals)):
        row["t_p_holm"] = a
    S["paired"] = rows

    S["adversarial"] = {}
    for s in scen:
        S["adversarial"][s] = {"family": SCENARIOS[s][0], "n_test": ci([r["results"][s]["_n_test"]["fraud"] for r in runs])}
        for m in ORDER:
            S["adversarial"][s][m] = {k: ci([r["results"][s][m][k] for r in runs]) for k in ("pr_auc", "recall@0.5%fpr", "regret")}
            S["adversarial"][s][m]["delta_pr_auc"] = ci([r["results"][s][m]["pr_auc"] - r["results"]["clean"][m]["pr_auc"] for r in runs])
            S["adversarial"][s][m]["delta_regret"] = ci([r["results"][s][m]["regret"] - r["results"]["clean"][m]["regret"] for r in runs])

    S["economics"] = {}
    for m in ORDER:
        e = {v: {k: ci([r["economics"][m][v][k] for r in runs]) for k in
                 ("regret", "friction_cost", "fraud_loss", "n_false_declines", "n_missed_fraud", "approve_all_loss")}
             for v in ("raw_bayes", "cal_bayes", "cal_val_k")}
        buckets = runs[0]["economics"][m]["by_amount"]
        e["by_amount"] = {b: {k: ci([r["economics"][m]["by_amount"][b][k] for r in runs]) for k in
                              ("friction_cost", "fraud_loss", "regret", "n", "fraud")} for b in buckets}
        e["prevalence"] = {w: ci([r["economics"][m]["prevalence"][w]["regret_over_approve_all"] for r in runs])
                           for w in runs[0]["economics"][m]["prevalence"]}
        S["economics"][m] = e

    S["calibration"] = {}
    for m in ORDER:
        c = {}
        for v in ("raw", "cal"):
            n = np.sum([r["calibration"][m][v]["n"] for r in runs], 0)
            sp = np.sum([r["calibration"][m][v]["sum_p"] for r in runs], 0)
            sy = np.sum([r["calibration"][m][v]["sum_y"] for r in runs], 0)
            c[v] = {"n": n.tolist(), "mean_p": (sp / np.maximum(n, 1)).tolist(), "rate": (sy / np.maximum(n, 1)).tolist()}
        c["ece_raw"] = ci([r["calibration"][m]["ece_raw"] for r in runs])
        c["ece_cal"] = ci([r["calibration"][m]["ece_cal"] for r in runs])
        S["calibration"][m] = c

    S["selection"] = {m: {"grid_counts": np.bincount([r["info"]["selection"][m]["grid_index"] for r in runs], minlength=len(GRID)).tolist(),
                          "k": ci([r["info"]["selection"][m]["k"] for r in runs]),
                          "val_ece_raw": ci([r["info"]["selection"][m]["val_ece_raw"] for r in runs]),
                          "val_ece_cal": ci([r["info"]["selection"][m]["val_ece_cal"] for r in runs])} for m in ORDER}
    S["data"] = {k: ci([r["info"][k] for r in runs]) for k in
                 ("n_train", "n_train_matured", "train_true_fraud", "train_observed_fraud", "n_val", "val_fraud")}
    S["data"]["test_events"] = ci([r["results"]["clean"]["_n_test"]["events"] for r in runs])
    S["data"]["test_fraud"] = ci([r["results"]["clean"]["_n_test"]["fraud"] for r in runs])
    S["runtime_s"] = ci([r["runtime_s"] for r in runs])

    d = {}
    for m in ("B1_tabular_naive", "B2_graph_naive"):
        d[m] = {b: {k: ci([r["diagnostics"][m][b][k] for r in runs]) for k in runs[0]["diagnostics"][m][b]}
                for b in runs[0]["diagnostics"][m]}
    corr = {f: ci([r["diagnostics"]["feature_time_corr"].get(f, 0.0) for r in runs]) for f in runs[0]["diagnostics"]["feature_time_corr"]}
    d["feature_time_corr_top"] = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]["mean"]))[:8])
    S["diagnostics"] = d
    return S


# ----------------------------------------------------------------------------- figures
def _dotplot(ax, items, metric_name):
    """items: list of (label, ci dict, color). Rows top to bottom."""
    for i, (_, c, col) in enumerate(items):
        y = len(items) - 1 - i
        ax.scatter(c["values"], np.full(len(c["values"]), y) + np.linspace(-0.12, 0.12, len(c["values"])),
                   s=10, facecolors="none", edgecolors="#9c9c9c", linewidths=0.8, zorder=2)
        ax.plot([c["ci_lo"], c["ci_hi"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([c["mean"]], [y], s=46, color=col, edgecolors="white", linewidths=2, zorder=4)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1])
    ax.set_title(metric_name, loc="left", fontsize=9, color=TEXT)
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    ax.set_axisbelow(True)


def figures(S: dict, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    n = len(S["seeds"])
    files = []

    # 1. multi-seed CIs (clean test)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    for ax, k in zip(axes, ["pr_auc", "recall@0.5%fpr", "ece", "regret"]):
        _dotplot(ax, [(SHORT[m], S["clean"][m][k], COLOR[m] if m != P else COLOR[P]) for m in ORDER],
                 f"{NICE[k]} ({'lower' if k in LOWER_BETTER else 'higher'} is better)")
        if k == "regret":
            ax.xaxis.set_major_formatter(_usd)
    fig.suptitle(f"Clean test set, {n} seeds: mean (filled), 95% t-interval (line), per-seed values (hollow)",
                 x=0.01, y=1.06, ha="left", fontsize=10)
    files.append(_save(fig, out / "fig_multiseed_ci.png"))

    # 2. paired differences P - baseline
    fig, axes = plt.subplots(1, len(PAIRED), figsize=(15, 2.8), sharey=True)
    for ax, k in zip(axes, PAIRED):
        items = [(f"P − {SHORT[b]}",
                  next(r["diff"] for r in S["paired"] if r["baseline"] == b and r["metric"] == k), COLOR[b]) for b in BASELINES]
        _dotplot(ax, items, f"Δ {NICE[k]}\n({'< 0' if k in LOWER_BETTER else '> 0'} favours P)")
        ax.axvline(0, color=TEXT2, lw=1, zorder=1)
        if k == "regret":
            ax.xaxis.set_major_formatter(_usd)
    fig.suptitle(f"Paired per-seed differences, proposed minus baseline ({n} seeds, 95% t-interval)", x=0.01, y=1.2, ha="left", fontsize=10)
    files.append(_save(fig, out / "fig_paired_differences.png"))

    # 3. adversarial intensity curves
    rot = [("clean", 0), ("rotate_25", 25), ("rotate_50", 50), ("rotate_100", 100)]
    spl = [("clean", "none"), ("split_500", "500"), ("split_300", "300"), ("split_200", "200"), ("split_100", "100")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for row, k in enumerate(["pr_auc", "regret"]):
        for col, (pts, xl) in enumerate([(rot, "Share of attacker txns on a fresh device (%)"),
                                         (spl, "Split threshold, $ (attacker keeps each piece below it)")]):
            ax = axes[row, col]
            x = np.arange(len(pts))
            for m in ORDER:
                c = [S["adversarial"][s][m][k] for s, _ in pts]
                mu = np.array([v["mean"] for v in c])
                ax.plot(x, mu, color=COLOR[m], lw=2, ls="--" if m.startswith("ORACLE") else "-",
                        marker="o", ms=6, mec="white", mew=1.5, label=SHORT[m])
            ax.set_xticks(x)
            ax.set_xticklabels([str(lbl) for _, lbl in pts])
            ax.set_xlabel(xl)
            ax.set_ylabel(NICE[k])
            ax.grid(axis="y", color=GRIDC, lw=0.8)
            if k == "regret":
                ax.yaxis.set_major_formatter(_usd)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0.0, 1.03))
    fig.text(0.0, -0.01, f"Mean over {n} seeds (intervals: fig_adversarial_delta.png, results.md). Split scenarios add rows, so per-row "
             "PR-AUC can rise while dollar regret worsens.", color=TEXT2, fontsize=8)
    fig.tight_layout()
    files.append(_save(fig, out / "fig_adversarial_curves.png"))

    # 4. degradation per scenario, small multiples per deployable model
    scen = [s for s in SCENARIOS if s != "clean"]
    fig, axes = plt.subplots(1, len(DEPLOYABLE), figsize=(14, 4.2), sharey=True, sharex=True)
    for ax, m in zip(axes, [P, "B2_graph_naive", "B2_graph_matured_only", "B1_tabular_naive"]):
        _dotplot(ax, [(s, S["adversarial"][s][m]["delta_pr_auc"], COLOR[m]) for s in scen], SHORT[m])
        ax.axvline(0, color=TEXT2, lw=1, zorder=1)
        ax.set_xlabel("Δ PR-AUC vs clean")
    fig.suptitle(f"Evasion impact on PR-AUC per deployable model ({n} seeds, 95% t-interval). "
                 "No model was tuned on any scenario.", x=0.01, y=1.03, ha="left", fontsize=10)
    files.append(_save(fig, out / "fig_adversarial_delta.png"))

    # 5. calibration (reliability, pooled across seeds)
    fig, axes = plt.subplots(1, len(ORDER), figsize=(15, 3.3), sharey=True)
    for ax, m in zip(axes, ORDER):
        ax.plot([1e-4, 1], [1e-4, 1], color="#bbbbbb", lw=1, zorder=1)
        for v, col, lab in (("raw", "#f47230", "raw model"), ("cal", "#257de0", "Platt-calibrated (val only)")):
            c = S["calibration"][m][v]
            ok = np.array(c["n"]) >= 50
            ax.plot(np.clip(np.array(c["mean_p"])[ok], 1e-4, 1), np.clip(np.array(c["rate"])[ok], 1e-4, 1), color=col, lw=2,
                    marker="o", ms=6, mec="white", mew=1.5, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(1e-4, 1)
        ax.set_xticks(LOG_TICKS, [f"{t:g}" for t in LOG_TICKS])
        ax.set_yticks(LOG_TICKS, [f"{t:g}" for t in LOG_TICKS])
        ax.minorticks_off()
        er, ec = S["calibration"][m]["ece_raw"]["mean"], S["calibration"][m]["ece_cal"]["mean"]
        ax.set_title(f"{SHORT[m]}\nECE raw {er:.4f} → cal {ec:.4f}", loc="left", fontsize=8.5)
        ax.set_xlabel("Mean predicted P(fraud)")
        ax.grid(color=GRIDC, lw=0.6)
    axes[0].set_ylabel("Observed fraud rate (true labels)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.1))
    fig.text(0.0, -0.06, f"Test set, bins pooled over {n} seeds, log-spaced bins with >= 50 events. Diagonal = perfect calibration.",
             color=TEXT2, fontsize=8)
    files.append(_save(fig, out / "fig_calibration.png"))

    # 6. regret decomposition
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9), sharey=True, sharex=True)
    titles = {"raw_bayes": "Raw model, Bayes rule (k = 1)", "cal_bayes": "Calibrated, Bayes rule (k = 1)",
              "cal_val_k": "Calibrated, k tuned on validation (deployed)"}
    for ax, v in zip(axes, titles):
        y = np.arange(len(ORDER))[::-1]
        fr = np.array([S["economics"][m][v]["friction_cost"]["mean"] for m in ORDER])
        fl = np.array([S["economics"][m][v]["fraud_loss"]["mean"] for m in ORDER])
        ax.barh(y, fr, color="#257de0", edgecolor="white", linewidth=2, height=0.62, label="False-decline friction")
        ax.barh(y, fl, left=fr, color="#f47230", edgecolor="white", linewidth=2, height=0.62, label="Approved fraud + fees")
        for yi, tot in zip(y, fr + fl):
            ax.text(tot, yi, f"  ${tot / 1000:.1f}k", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT[m] for m in ORDER])
        ax.set_title(titles[v], loc="left", fontsize=9)
        ax.xaxis.set_major_formatter(_usd)
        ax.grid(axis="x", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.08))
    fig.text(0.0, -0.04, f"Mean net dollar regret on the clean test set over {n} seeds "
             "(friction $5 + 10% of amount per false decline; amount + $15 per approved fraud).", color=TEXT2, fontsize=8)
    files.append(_save(fig, out / "fig_regret_decomposition.png"))

    # 7. prevalence and amount sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    ws = list(S["economics"][P]["prevalence"])
    xs = [float(w[1:]) for w in ws]
    for m in ORDER:
        c = [S["economics"][m]["prevalence"][w] for w in ws]
        axes[0].plot(xs, [v["mean"] for v in c], color=COLOR[m], lw=2, ls="--" if m.startswith("ORACLE") else "-",
                     marker="o", ms=6, mec="white", mew=1.5, label=SHORT[m])
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f"{x:g}x" for x in xs])
    axes[0].set_xlabel("Fraud prevalence multiplier (decisions fixed)")
    axes[0].set_ylabel("Regret / approve-all loss")
    axes[0].grid(color=GRIDC, lw=0.8)
    buckets = list(S["economics"][P]["by_amount"])
    width = 0.8 / len(ORDER)
    for i, m in enumerate(ORDER):
        vals = [S["economics"][m]["by_amount"][b]["regret"]["mean"] for b in buckets]
        axes[1].bar(np.arange(len(buckets)) + (i - 2) * width, vals, width, color=COLOR[m], edgecolor="white", linewidth=2)
    axes[1].set_xticks(range(len(buckets)))
    axes[1].set_xticklabels([BUCKET_LABEL.get(b, b) for b in buckets])
    axes[1].set_xlabel("Transaction amount bucket")
    axes[1].set_ylabel("Net $ regret (deployed policy)")
    axes[1].yaxis.set_major_formatter(_usd)
    axes[1].grid(axis="y", color=GRIDC, lw=0.8)
    axes[1].set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0.0, 1.08))
    fig.text(0.0, -0.04, f"Mean over {n} seeds, clean test set, deployed (calibrated, validation-k) policy.", color=TEXT2, fontsize=8)
    fig.tight_layout()
    files.append(_save(fig, out / "fig_economic_sensitivity.png"))
    return files


def _save(fig, path: Path) -> str:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path.name


# ----------------------------------------------------------------------------- markdown
def _f(c: dict, fmt: str = ".4f", ci_: bool = True) -> str:
    if fmt == "$":
        s = f"${c['mean']:,.0f} ± {c['std']:,.0f}"
        return s + (f" [{c['ci_lo']:,.0f}, {c['ci_hi']:,.0f}]" if ci_ else "")
    s = f"{c['mean']:{fmt}} ± {c['std']:{fmt}}"
    return s + (f" [{c['ci_lo']:{fmt}}, {c['ci_hi']:{fmt}}]" if ci_ else "")


def markdown(S: dict, figs: list[str], config: dict) -> str:
    n = len(S["seeds"])
    L = ["# ring-sentinel — multi-seed validation results", "",
         f"Evaluation seeds: {S['seeds']} (n = {n}). Development seed {config['dev_seed']} was used while building "
         "the protocol and is **excluded** from every statistic below.",
         "Cells show mean ± sample std [95% t-interval over seeds]. These are intervals across simulated worlds; "
         "the within-test-set sampling error is not added.", "",
         "## Configuration", "", "| item | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in config.items()]
    d = S["data"]
    L += ["", f"Mean per seed: {d['n_train']['mean']:,.0f} final-train events "
          f"({d['train_observed_fraud']['mean']:,.0f} of {d['train_true_fraud']['mean']:,.0f} frauds observed at deploy), "
          f"{d['n_val']['mean']:,.0f} validation events ({d['val_fraud']['mean']:,.0f} fraud), "
          f"{d['test_events']['mean']:,.0f} test events ({d['test_fraud']['mean']:,.0f} fraud). "
          f"Runtime per seed {S['runtime_s']['mean']:.0f} s (5 parallel processes).", ""]

    L += ["## A. Clean test set, all models", "",
          "| model | PR-AUC | Recall @ 0.1% FPR | Recall @ 0.5% FPR | ECE | net $ regret |", "|---|---|---|---|---|---|"]
    for m in ORDER:
        c = S["clean"][m]
        L.append(f"| {SHORT[m]} | {_f(c['pr_auc'])} | {_f(c['recall@0.1%fpr'])} | {_f(c['recall@0.5%fpr'])} | "
                 f"{_f(c['ece'])} | {_f(c['regret'], '$')} |")
    L += ["", "### Paired comparison: proposed minus baseline (same seed)", "",
          "Wins = seeds where P is better. The sign test is exact two-sided. The t-test is a one-sample t on the paired "
          "differences, Holm-adjusted over all 15 comparisons in this table.", "",
          "| baseline | metric | Δ mean [95% CI] | wins / n | sign p | t p (Holm) | CI excludes 0? |", "|---|---|---|---|---|---|---|"]
    for r in S["paired"]:
        c = r["diff"]
        fmt = ",.0f" if r["metric"] == "regret" else "+.4f"
        excl = "yes" if (c["ci_lo"] > 0 or c["ci_hi"] < 0) else "no"
        L.append(f"| {SHORT[r['baseline']]} | {NICE[r['metric']]} | {c['mean']:{fmt}} [{c['ci_lo']:{fmt}}, {c['ci_hi']:{fmt}}] | "
                 f"{r['wins']} / {n} | {r['sign_p']:.3f} | {r['t_p_holm']:.3f} | {excl} |")

    L += ["", "## B. Model selection (validation only)", "",
          f"Grid ({len(GRID)} configs, fixed in advance): " + "; ".join(f"#{i} {g}" for i, g in enumerate(GRID)), "",
          "| model | config chosen (count per grid #) | k (mean, range) | val ECE raw → calibrated |", "|---|---|---|---|"]
    for m in ORDER:
        s = S["selection"][m]
        k = s["k"]
        L.append(f"| {SHORT[m]} | {s['grid_counts']} | {k['mean']:.2f} ({min(k['values']):.2f}–{max(k['values']):.2f}) | "
                 f"{s['val_ece_raw']['mean']:.4f} → {s['val_ece_cal']['mean']:.4f} |")
    L += ["", "Test-set ECE, raw → Platt-calibrated (calibrator fit on validation only):", "",
          "| model | test ECE raw | test ECE calibrated |", "|---|---|---|"]
    L += [f"| {SHORT[m]} | {_f(S['calibration'][m]['ece_raw'])} | {_f(S['calibration'][m]['ece_cal'])} |" for m in ORDER]

    L += ["", "## C. Adversarial validation (fixed models; no tuning on any scenario)", "",
          "PR-AUC (mean over seeds); Δ = mean paired change vs clean [95% CI].", "",
          "| scenario | family | " + " | ".join(SHORT[m] for m in ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for s, v in S["adversarial"].items():
        cells = []
        for m in ORDER:
            a, dd = v[m]["pr_auc"], v[m]["delta_pr_auc"]
            cells.append(f"{a['mean']:.3f}" + ("" if s == "clean" else f" (Δ {dd['mean']:+.3f} [{dd['ci_lo']:+.3f}, {dd['ci_hi']:+.3f}])"))
        L.append(f"| {s} | {v['family']} | " + " | ".join(cells) + " |")
    L += ["", "Net $ regret under each scenario (mean over seeds):", "",
          "| scenario | " + " | ".join(SHORT[m] for m in ORDER) + " |", "|---|" + "---|" * len(ORDER)]
    for s, v in S["adversarial"].items():
        L.append(f"| {s} | " + " | ".join(f"${v[m]['regret']['mean']:,.0f}" for m in ORDER) + " |")

    L += ["", "## D. Economic audit (clean test set)", "",
          "| model | policy | false-decline $ (#) | approved-fraud $ (#) | net regret |", "|---|---|---|---|---|"]
    for m in ORDER:
        for v, name in (("raw_bayes", "raw p, k = 1"), ("cal_bayes", "calibrated, k = 1"), ("cal_val_k", "calibrated, val k (deployed)")):
            e = S["economics"][m][v]
            L.append(f"| {SHORT[m]} | {name} | ${e['friction_cost']['mean']:,.0f} ({e['n_false_declines']['mean']:.0f}) | "
                     f"${e['fraud_loss']['mean']:,.0f} ({e['n_missed_fraud']['mean']:.0f}) | {_f(e['regret'], '$')} |")
    L += ["", f"Approve-everything loss: ${S['economics'][P]['raw_bayes']['approve_all_loss']['mean']:,.0f} per seed (mean).", "",
          "Regret by amount bucket (deployed policy, mean $):", "",
          "| model | " + " | ".join(BUCKET_LABEL.get(b, b) for b in S["economics"][P]["by_amount"]) + " |", "|---|" + "---|" * len(S["economics"][P]["by_amount"])]
    for m in ORDER:
        L.append(f"| {SHORT[m]} | " + " | ".join(f"{v['regret']['mean']:,.0f} (FD {v['friction_cost']['mean']:,.0f} / AF {v['fraud_loss']['mean']:,.0f})"
                                             for v in S["economics"][m]["by_amount"].values()) + " |")
    L += ["", "Prevalence sensitivity: regret / approve-all loss with fraud re-weighted ×w, decisions fixed (lower is better):", "",
          "| model | " + " | ".join(S["economics"][P]["prevalence"]) + " |", "|---|" + "---|" * len(S["economics"][P]["prevalence"])]
    for m in ORDER:
        L.append(f"| {SHORT[m]} | " + " | ".join(f"{c['mean']:.3f}" for c in S["economics"][m]["prevalence"].values()) + " |")
    L += ["", "### Why naive graph models lose money: in-sample predictions by label age at deploy", "",
          "Mean raw P(fraud) predicted by each naive model on its own final-training rows, against the observed (censored) "
          "rate it was trained on and the true rate:", "",
          "| bucket | true rate | observed rate | B1 tabular mean p | B2 graph mean p |", "|---|---|---|---|---|"]
    for b in S["diagnostics"]["B2_graph_naive"]:
        t2, t1 = S["diagnostics"]["B2_graph_naive"][b], S["diagnostics"]["B1_tabular_naive"][b]
        obs = f"{t2['observed_rate']['mean']:.4f}" if "observed_rate" in t2 else "—"
        L.append(f"| {b} | {t2['true_rate']['mean']:.4f} | {obs} | {t1['mean_p']['mean']:.4f} | {t2['mean_p']['mean']:.4f} |")
    L += ["", "Features most correlated with calendar time on final-training rows (mean r over seeds): " +
          ", ".join(f"{f} {c['mean']:+.2f}" for f, c in S["diagnostics"]["feature_time_corr_top"].items()), ""]

    lat = S["latency"]
    L += ["## E. Serving", "", f"Seed {lat['seed']}, proposed model, single thread, run alone after the experiment:", "",
          "| stage | p50 ms | p95 ms | p99 ms |", "|---|---|---|---|"]
    for k in ("feature_update_ms", "inference_ms", "total_ms"):
        L.append(f"| {k} | " + " | ".join(f"{lat[k][q]:.3f}" for q in ("p50", "p95", "p99")) + " |")
    L += ["", f"Streaming vs batch max |dp| = {lat['skew_max_abs_dp']:.2e} over {lat['n']} events.", "", "## Figures", ""]
    L += [f"![{f}](figures/{f})" for f in figs]
    return "\n".join(L) + "\n"
