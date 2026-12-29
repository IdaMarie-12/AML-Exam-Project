""" Problem 2 - Functions for the final evaluation in Question 3.2. """

from common import FOLDER, LABELS, RESULTS
from context_tools import load_sentence_encoder, neighbours
from model_tools import add_position
from preprocess_2026 import preprocess
from rnn_tools import make_vectorizer, predict_labels, to_numbers

import json
import re

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

NAMES = ["position", "words", "combined", "sentence RNN", "context: before", "context: before + after"]

#-------------------------------------------
# The six final models
#-------------------------------------------
def load_models():
    """ The models exactly as they were saved in Question 1.2., 2.1. and 2.2. """
    models, folder = {}, FOLDER / "models"
    for name in ["position", "words", "combined"]:
        models[name] = joblib.load(folder / f"q1_2_{name}.joblib")
    models["sentence RNN"] = tf.keras.models.load_model(folder / "q2_1_sentence_rnn.keras", compile = False)
    models["context: before"] = tf.keras.models.load_model(folder / "q2_2_context_before.keras", compile = False)
    models["context: before + after"] = tf.keras.models.load_model(folder / "q2_2_context_both.keras", compile = False)
    models["encoder"], models["vectorizer"] = load_sentence_encoder(), make_vectorizer()
    models["settings"] = json.loads((RESULTS / "q2_2_final.json").read_text())

    return models

def predict_all(models, df):
    """ The predictions of all six models, one row for each sentence in df. """
    df = add_position(df)
    before, after = models["settings"]["before"], models["settings"]["after"]
    x = to_numbers(models["vectorizer"], df["text"])
    vectors = models["encoder"].predict(x, batch_size = 512, verbose = 0)
    predictions = {name: models[name].predict(df) for name in ["position", "words", "combined"]}
    predictions["sentence RNN"] = predict_labels(models["sentence RNN"], x)
    predictions["context: before"] = predict_labels(models["context: before"], neighbours(df, vectors, before, 0))
    predictions["context: before + after"] = predict_labels(models["context: before + after"], neighbours(df, vectors, before, after))

    return pd.DataFrame(predictions, index = df.index)[NAMES]

#-------------------------------------------
# Uncertainty: Draw whole abstracts at random with replacement
#-------------------------------------------
def confusion_per_abstract(df, column, labels = LABELS):
    """ One confusion matrix per abstract. The sum is the confusion matrix of all the sentences. """
    number = pd.factorize(df["abstract_id"])[0]
    index = {label: i for i, label in enumerate(labels)}
    matrices = np.zeros((number.max() + 1, len(labels), len(labels)))
    np.add.at(matrices, (number, df["label"].map(index).to_numpy(), df[column].map(index).to_numpy()), 1)

    return matrices

def macro_f1_of(matrix):
    """ The macro F1 score of a confusion matrix. """
    return np.mean(2 * np.diag(matrix) / np.maximum(matrix.sum(axis = 0) + matrix.sum(axis = 1), 1))

def random_macro_f1(matrices, seed, n = 1000):
    """ Macro F1 for n random draws of the abstracts. """
    rng = np.random.default_rng(seed)
    return np.array([macro_f1_of(matrices[rng.integers(0, len(matrices), len(matrices))].sum(axis = 0)) for _ in range(n)])

#-------------------------------------------
# 2026 abstracts from other areas (made with the same rules as in question 3.1.)
#-------------------------------------------
MAPPING = {
    "background": r"BACKGROUND|INTRODUCTION|IMPORTANCE|CONTEXT|RATIONALE|KNOWN|ETHNOPHARMACOLOGICAL",
    "objective": r"OBJECTIVE|\bAIMS?\b|PURPOSE|GOAL|HYPOTHES|QUESTION",
    "methods": r"METHOD|DESIGN|SETTING|PARTICIPANT|PATIENTS|SUBJECTS|INTERVENTION|MEASURE|PROCEDURE|ANALYSIS",
    "results": r"RESULT|FINDING",
    "conclusions": r"CONCLUSION|DISCUSSION|INTERPRETATION|IMPLICATION|LIMITATION|RELEVANCE|SIGNIFICANCE",
}
OUTSIDE = r"REGIST|CLINICAL ?TRIAL|TRIAL NUMBER|FUNDING|ETHIC|KEYWORD|PLAIN LANGUAGE|CONTRIBUTION|LEVEL OF EVIDENCE|REPORTING|PROTOCOL"

def map_heading(name):
    if re.search(OUTSIDE, name):
        return "outside"
    labels = [label for label, words in MAPPING.items() if re.search(words, name)]
    return labels[0] if len(labels) == 1 else "unclear"

def build_2026(sections):
    """ From sections to sentences, as in Question 3.1. Abstracts with an unclear heading are left out. """
    heading = sections["label_raw"].str.upper().str.replace(r"\s+", " ", regex = True).str.strip(" :.")
    sections = sections.assign(label = heading.map(map_heading))
    unclear = sections.loc[sections["label"] == "unclear", "pmid"].unique()
    kept = sections[sections["label"].isin(LABELS) & ~sections["pmid"].isin(unclear)]
    rows = []
    for pmid, label, text in zip(kept["pmid"], kept["label"], kept["text"]):
        rows += [{"abstract_id": pmid, "label": label, "text": sentence} for sentence in preprocess(text)]
    df = pd.DataFrame(rows)
    df["sentence_id"] = df.groupby("abstract_id").cumcount()
    return df