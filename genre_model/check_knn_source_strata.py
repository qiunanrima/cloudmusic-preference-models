import numpy as np
from sklearn.metrics import roc_auc_score


def summarize(labels, member, first, second, names):
    """Summarize additions against unlabeled candidates by old-cache membership.

    Inputs are aligned 1-D arrays; labels and member are boolean. Higher scores
    rank first, and every delta is second minus first. AUC gives score ties half
    credit. Undefined AUCs/deltas (and shares when no pairs exist) are None.
    Top-50 counts use only member=False candidates, with exact, case-sensitive
    ascending names breaking score ties. Names are never included in the result.
    """
    labels = np.asarray(labels, dtype=bool)
    member = np.asarray(member, dtype=bool)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    names = np.asarray(names, dtype=str)
    arrays = (labels, member, first, second, names)
    if any(array.ndim != 1 or array.shape != labels.shape for array in arrays):
        raise ValueError("Inputs must be aligned one-dimensional arrays.")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Scores must be finite.")

    positive_count = int(labels.sum())
    unlabeled_count = int(labels.size) - positive_count
    total_pairs = positive_count * unlabeled_count
    strata = []
    weighted_delta = 0.0 if total_pairs else None
    for positive_member in (True, False):
        positive = labels & (member == positive_member)
        for unlabeled_member in (True, False):
            unlabeled = ~labels & (member == unlabeled_member)
            n_positive = int(positive.sum())
            n_unlabeled = int(unlabeled.sum())
            pairs = n_positive * n_unlabeled
            share = pairs / total_pairs if total_pairs else None
            first_auc = second_auc = delta = None
            if pairs:
                mask = positive | unlabeled
                first_auc = float(roc_auc_score(labels[mask], first[mask]))
                second_auc = float(roc_auc_score(labels[mask], second[mask]))
                delta = second_auc - first_auc
                weighted_delta += share * delta
            strata.append({
                "positive_member": positive_member,
                "unlabeled_member": unlabeled_member,
                "positive_count": n_positive,
                "unlabeled_count": n_unlabeled,
                "pairs": pairs,
                "share": share,
                "first_auc": first_auc,
                "second_auc": second_auc,
                "delta": delta,
            })

    overall_first_auc = overall_second_auc = overall_delta = None
    if total_pairs:
        overall_first_auc = float(roc_auc_score(labels, first))
        overall_second_auc = float(roc_auc_score(labels, second))
        overall_delta = overall_second_auc - overall_first_auc

    outside = np.flatnonzero(~member)
    k = min(50, int(outside.size))
    outside_top50 = {"n": int(outside.size), "k": k}
    for method, scores in (("first", first), ("second", second)):
        order = np.lexsort((names[outside], -scores[outside]))
        top = outside[order[:k]]
        outside_top50[method] = {
            "positive_count": int(labels[top].sum()),
            "unlabeled_count": k - int(labels[top].sum()),
        }

    return {
        "positive_count": positive_count,
        "unlabeled_count": unlabeled_count,
        "total_pairs": total_pairs,
        "strata": strata,
        "weighted_delta": weighted_delta,
        "overall_first_auc": overall_first_auc,
        "overall_second_auc": overall_second_auc,
        "overall_delta": overall_delta,
        "outside_top50": outside_top50,
    }


if __name__ == "__main__":
    import json
    from pathlib import Path
    from check_frozen_knn_outside import paired_inputs
    from msclap_audio import read_vectors

    names, labels, diffusion, knn, _, archive, _, _ = paired_inputs()
    files, _ = read_vectors(archive)
    bank = {Path(path).name for path in files}
    assert len(bank) == len(files)
    result = summarize(labels, [n in bank for n in names], knn, diffusion, names)
    assert np.isclose(result["weighted_delta"], result["overall_delta"])
    print("first = KNN, second = diffusion")
    print(json.dumps(result, indent=2, allow_nan=False))
