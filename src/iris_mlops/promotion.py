def should_promote(
    challenger_metrics, champion_metrics, min_improvement=0.01, max_recall_drop=0.10
):

    # First deployment
    if champion_metrics is None:
        return True, "No existing champion"

    # Compare Macro F1
    f1_improvement = challenger_metrics["macro_f1"] - champion_metrics["macro_f1"]

    if f1_improvement < min_improvement - 1e-12:
        return False, "Insufficient Macro F1 improvement"

    # Compare recall for each class
    for species, old_recall in champion_metrics["recall_per_class"].items():
        new_recall = challenger_metrics["recall_per_class"][species]

        recall_drop = old_recall - new_recall

        if recall_drop > max_recall_drop + 1e-12:
            return False, f"Recall dropped for {species}"

    return True, "Challenger outperformed champion"
