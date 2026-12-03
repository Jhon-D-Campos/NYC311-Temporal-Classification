import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def metrics(y, p):
    """Calculate binary classification metrics."""
    return {
        "accuracy": accuracy_score(y, p),
        "precision": precision_score(y, p, zero_division=0),
        "recall": recall_score(y, p, zero_division=0),
        "f1": f1_score(y, p, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, p),
    }


def confusion_table(y, p):
    """Build a labeled binary confusion matrix."""
    return pd.DataFrame(
        confusion_matrix(y, p, labels=[0, 1]),
        index=["real_0", "real_1"],
        columns=["pred_0", "pred_1"],
    )
