"""Metrics shared by every detector, so all results are computed the same way."""
import numpy as np
from sklearn.metrics import confusion_matrix


def scores(y_true, y_pred):
    """Phishing (label 1) is the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(tn + fp + fn + tp),
        "accuracy": (tp + tn) / (tn + fp + fn + tp),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,  # legitimate emails wrongly flagged
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def attack_scores(y_true, clean_pred, attacked_pred):
    """scores() on the attacked emails plus the attack success rate (asr):
    the share of phishing caught on the clean email but missed after the attack."""
    y, c, a = (np.asarray(v) for v in (y_true, clean_pred, attacked_pred))
    r = scores(y, a)
    caught = (y == 1) & (c == 1)
    r["asr"] = float((a[caught] == 0).mean()) if caught.any() else 0.0
    return r


if __name__ == "__main__":
    s = scores([1, 1, 0, 0], [1, 0, 1, 0])
    assert (s["precision"], s["recall"], s["fpr"], s["accuracy"]) == (0.5, 0.5, 0.5, 0.5), s
    assert attack_scores([1, 1, 1, 0], [1, 1, 0, 0], [0, 1, 0, 0])["asr"] == 0.5
    print("ok")
