"""Summarize signed repair probes from the existing training logs."""
import csv
from math import ceil

import numpy as np

from benchmark.data import DATASETS
from benchmark.evaluation import RESULTS, area, write_csv
from vendor.LongVul.model import METHOD
from vendor.rgcl.artifacts import read_json
from vendor.rgcl.config import BATCH_SIZE

NO_GATE = f"{METHOD}_without_utility_gating"


def count_from_mean(value, batches):
    count = round(value*batches)
    # A stored float32 division must identify a unique integer count.
    ulp = float(np.spacing(np.float32(value)))
    if ulp*batches >= .5 or abs(float(np.float32(count/batches))-value)>ulp:
        raise ValueError("Logged probe mean cannot recover an integer count")
    return count


def epoch_probes(row, batches):
    if row["optimizer_steps"] != batches:
        raise ValueError("Probe-batch denominator disagrees with the training log")
    eligible = count_from_mean(row["eligible_probes_per_batch"], batches)
    positive = count_from_mean(row["positive_probes_per_batch"], batches)
    if not 0 <= positive <= eligible:
        raise ValueError("Invalid positive probe count")
    negative = row.get("negative_probe_count")
    zero = None
    if negative is not None:
        if row["positive_probe_count"] != positive or not 0 <= negative <= eligible-positive:
            raise ValueError("Signed probe counts disagree with the logged means")
        zero = eligible-positive-negative
    return dict(eligible=eligible, positive=positive, negative=negative, zero=zero,
                nonpositive_unresolved=eligible-positive if negative is None else None)


def fractions(counts):
    eligible, pos, neg = (counts[k] for k in ("eligible","positive","negative"))
    return {
        **{k+"_fraction": counts[k]/eligible if eligible and counts[k] is not None else None
           for k in ("positive","negative","zero")},
        "negative_among_nonzero": neg/(pos+neg) if neg is not None and pos+neg else None,
    }


def plot_trends(rows, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True, layout="constrained")
    for ax, (dataset, label) in zip(axes, (("primevul_paired","PrimeVul original"),("secvuleval","SecVulEval")), strict=True):
        for method, field, name, color, marker, style in (
            (NO_GATE,"positive_fraction","Ungated positive","#0072B2","o","-"),
            (NO_GATE,"negative_fraction","Ungated negative","#D55E00","s","-"),
            (NO_GATE,"zero_fraction","Ungated zero","#555555","x",":"),
            (METHOD,"positive_fraction","LongVul positive","#007A5A","^","--"),
        ):
            cohort = [r for r in rows if r["dataset"]==dataset and r["method"]==method]
            ax.plot([r["epoch"] for r in cohort], [r[field] for r in cohort],
                    label=name, color=color, marker=marker, linestyle=style, linewidth=1.35, markersize=3)
        ax.set(title=label, xlabel="Training epoch", xticks=[1,4,8,12,16], ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(axis="y",color="#dddddd",linewidth=.6)
    axes[0].set_ylabel("Share of eligible probes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False,fontsize=9)
    with matplotlib.rc_context({"pdf.fonttype":42}):
        fig.savefig(directory/"rq5_probe_trends.pdf",facecolor="white")
        fig.savefig(directory/"rq5_probe_trends.png",dpi=220,facecolor="white")
    plt.close(fig)


def summarize_training_probes(directory):
    per_epoch, summary = [], []
    for dataset in ("primevul_paired", "secvuleval"):
        n = DATASETS[dataset][0]
        with (RESULTS/dataset/"comparison/rq3.csv").open(newline="") as stream:
            rq3 = {r["method"]:r for r in csv.DictReader(stream)}
        for method in (METHOD,NO_GATE):
            root = area(dataset,method,42)
            config = read_json(root/"config.json")
            history = read_json(root/"epochs.json")
            if config["effective_batch_size"] != BATCH_SIZE or len(history) != config["epochs"]:
                raise ValueError("Unexpected training protocol for logged probes")
            rows = []
            for epoch in history:
                counts = epoch_probes(epoch, ceil(n/BATCH_SIZE))
                rows.append(dict(dataset=dataset,method=method,epoch=epoch["epoch"],**counts,**fractions(counts),
                                 weighting="absolute" if method==NO_GATE else "positive_only",
                                 probe_gain_per_function=epoch["probe_gain_per_function"],
                                 repair_attention_loss=epoch["repair_attention_loss"]))
            per_epoch.extend(rows)
            total = {k:sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
                     for k in ("eligible","positive","negative","zero","nonpositive_unresolved")}
            summary.append(dict(dataset=dataset,method=method,**total,**fractions(total),
                                **{k:rq3[method][k] for k in ("overall_mcc","long_mcc","2041+_mcc")}))
    write_csv(directory/"rq5_probe_utility_epochs.csv",per_epoch)
    write_csv(directory/"rq5_probe_utility.csv",summary)
    plot_trends(per_epoch,directory)
