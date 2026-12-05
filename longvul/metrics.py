"""Function-level and paired classification metrics at probability > 0.5."""

from __future__ import annotations
import math
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import GROUPS


def metrics(labels, scores):
    if not labels or len(labels) != len(scores):
        raise ValueError("nonempty equal-length labels/scores required")
    if (
        any(type(y) is not int or y not in (0, 1) for y in labels)
        or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores)
    ):
        raise ValueError("invalid labels, probabilities or threshold")
    predictions = [s > 0.5 for s in scores]
    tp = sum(y == 1 and p for y, p in zip(labels, predictions))
    tn = sum(y == 0 and not p for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p for y, p in zip(labels, predictions))
    fn = sum(y == 1 and not p for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    both = 0 < sum(labels) < len(labels)
    return dict(
        accuracy=(tp + tn) / len(labels),
        precision=precision,
        recall=recall,
        f1=f1,
        mcc=(tp * tn - fp * fn) / denominator if denominator else 0.0,
        auc=float(roc_auc_score(labels, scores)) if both else None,
        auprc=float(average_precision_score(labels, scores)) if both else None,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        confusion_matrix=[[tn, fp], [fn, tp]],
        samples=len(labels),
        threshold=0.5,
    )


def paired_metrics(rows, scores):
    """Official LOSVER pairing and strict probability > .5 classification."""
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        matthews_corrcoef,
    )

    if not rows or len(rows) % 2 or len(rows) != len(scores):
        raise ValueError("complete, aligned official pairs required")
    labels = [r["target"] for r in rows]
    if labels != [1, 0] * (len(rows) // 2) or any(
        not math.isfinite(float(p)) or not 0 <= p <= 1 for p in scores
    ):
        raise ValueError("official labels and finite probabilities required")
    p = np.asarray(scores) > 0.5
    a, b = p[::2], p[1::2]
    if any(
        rows[i].get("pair_key") != rows[i + 1].get("pair_key")
        for i in range(0, len(rows), 2)
    ):
        raise ValueError("pair_key alignment differs")
    n = len(a)
    count = dict(
        p_c=int((a & ~b).sum()),
        p_v=int((a & b).sum()),
        p_b=int((~a & ~b).sum()),
        p_r=int((~a & b).sum()),
    )
    return dict(
        samples=len(rows),
        pairs=n,
        threshold=0.5,
        comparison=">",
        pair_counts=count,
        **{k: v / n for k, v in count.items()},
        accuracy=accuracy_score(labels, p),
        precision=precision_score(labels, p, zero_division=0),
        recall=recall_score(labels, p, zero_division=0),
        f1=f1_score(labels, p, zero_division=0),
        mcc=float(matthews_corrcoef(labels, p)),
        auc=float(roc_auc_score(labels, scores)),
        auprc=float(average_precision_score(labels, scores)),
        pair_ranking_accuracy=float(
            (np.asarray(scores)[::2] > np.asarray(scores)[1::2]).mean()
        ),
        pair_ranking_ties=int(
            (np.asarray(scores)[::2] == np.asarray(scores)[1::2]).sum()
        ),
        patched_fpr=float(b.mean()),
    )


def reliable_pairs(rows):
    by_key = {r["sample_key"]:i for i,r in enumerate(rows)}
    pairs = []
    for i,row in enumerate(rows):
        if row["target"]!=1 or not row.get("diff_reliable",False):
            continue
        if row.get("repair_key") is None and row["sample_key"].startswith("megavul:"):
            # MegaVul's after-version is annotation material, not a classification member.
            continue
        mate = by_key.get(row.get("repair_key"))
        if mate is None or rows[mate]["target"]!=0:
            raise ValueError(f"{row['sample_key']}: missing or invalid reliable counterpart")
        pairs.append((i,mate))
    return pairs


def pair_outcomes(rows, scores, pairs):
    if not pairs:
        return dict(p_c=None, pair_ranking_accuracy=None, pairs=0)
    flat = [i for pair in pairs for i in pair]
    paired = [dict(rows[i], pair_key=str(j//2)) for j,i in enumerate(flat)]
    return paired_metrics(paired, [scores[i] for i in flat])


def outcomes(rows, lengths, scores):
    pairs = reliable_pairs(rows)
    output = {}
    for name,(lo,hi) in GROUPS.items():
        members = [i for i,n in enumerate(lengths) if lo<=n<=hi]
        cohort = [(a,b) for a,b in pairs if lo<=max(lengths[a],lengths[b])<=hi]
        result = (metrics([rows[i]["target"] for i in members],[scores[i] for i in members])
                  if members else dict(mcc=None, f1=None, precision=None, recall=None, auc=None, auprc=None))
        output[name] = dict(result,pairs=pair_outcomes(rows,scores,cohort),positive=sum(rows[i]["target"] for i in members))
    return output
