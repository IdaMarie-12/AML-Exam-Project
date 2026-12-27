""" Problem 2 - functions used to build and evaluate models. """

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from common import LABELS

MAX_POSITION = 15

def add_position(df):
    """ Add the position features, using only the order of the rows within each abstract. """
    df = df.copy()
    groups = df.groupby("abstract_id", sort = False)
    number = groups.cumcount()
    n_sentences = groups["text"].transform("size")
    df["position"] = number.clip(upper = MAX_POSITION)
    df["from_end"] = (n_sentences - 1 - number).clip(upper = MAX_POSITION)
    df["relative"] = number / (n_sentences -1).clip(lower = 1)

    return df

def overall_scores(truth, predictions):
    """ Macro F1 (ised to choose models) and accuracy. """
    return {
        "macro F1": f1_score(truth, predictions, labels = LABELS, average = "macro"),
        "accuracy": accuracy_score(truth, predictions),
    }

def class_scores(truth, predictions):
    """ Precision, recall and F1 for each labels. """
    precision, recall, f1, n = precision_recall_fscore_support(truth, predictions, labels = LABELS, zero_division = 0)
    return pd.DataFrame({"precision": precision, "recall": recall, "F1": f1, "sentences": n}, index = LABELS)
