"""Evaluation helpers: accuracy, mean per-class accuracy, macro F1, confusion matrix plot."""
import numpy as np


def confusion(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def summarize(y_true, scores, num_classes):
    """scores: (N, C) class scores. Returns a dict of metrics and the confusion matrix."""
    y_true = np.asarray(y_true)
    pred = scores.argmax(1)
    top5 = np.argsort(-scores, axis=1)[:, :5]
    cm = confusion(y_true, pred, num_classes)
    support = cm.sum(1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(num_classes), where=support > 0)
    precision = np.divide(np.diag(cm), cm.sum(0), out=np.zeros(num_classes), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(num_classes),
                   where=(precision + recall) > 0)
    present = support > 0
    return {
        "top1": float((pred == y_true).mean()),
        "top5": float(np.mean([t in row for t, row in zip(y_true, top5)])),
        "mean_class_acc": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "n": int(len(y_true)),
    }, cm, recall, precision, f1


def plot_confusion(cm, class_names, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    k = len(class_names)
    fig, ax = plt.subplots(figsize=(0.45 * k + 2.5, 0.45 * k + 2))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(k))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(k))
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
