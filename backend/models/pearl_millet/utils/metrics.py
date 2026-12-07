from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, class_mapping):
    class_ids = sorted(class_mapping)
    names = [class_mapping[class_id] for class_id in class_ids]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=class_ids, average="weighted", zero_division=0)),
        "precision_macro": float(precision_recall_fscore_support(
            y_true, y_pred, labels=class_ids, average="macro", zero_division=0
        )[0]),
        "recall_macro": float(precision_recall_fscore_support(
            y_true, y_pred, labels=class_ids, average="macro", zero_division=0
        )[1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_ids).tolist(),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(names)
        },
        "classification_report": classification_report(
            y_true, y_pred, labels=class_ids, target_names=names, zero_division=0
        ),
    }
