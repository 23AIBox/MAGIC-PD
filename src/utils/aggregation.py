from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import pandas as pd


def predict_method(
    predictions_by_individual: Dict[str, List[float]],
    labels_by_individual: Dict[str, int],
    method: str = "avg",
) -> Tuple[List[float], List[int], List[str], Dict[str, float]]:

    scores, labels, ids = [], [], []
    score_by_id: Dict[str, float] = {}

    for individual_id, predictions in predictions_by_individual.items():
        if method == "max":
            score = max(predictions)
        elif method == "avg":
            score = sum(predictions) / len(predictions)
        elif method == "random":
            score = random.choice(predictions)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        score_by_id[individual_id] = score
        scores.append(score)
        labels.append(labels_by_individual[individual_id])
        ids.append(individual_id)

    return scores, labels, ids, score_by_id


def aggregate_subject_scores(
    records: Sequence[Dict[str, object]], method: str = "avg"
) -> Tuple[List[float], List[int], List[str]]:
    
    predictions = defaultdict(list)
    labels = {}
    for record in records:
        subject = str(record["healthCode"])
        predictions[subject].append(float(record["prediction"]))
        labels[subject] = int(record["label"])

    scores, subject_labels, ids, _ = predict_method(predictions, labels, method=method)
    return scores, subject_labels, ids

