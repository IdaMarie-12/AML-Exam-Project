""" Problem 2: Question 1.2. What vs. Where. """

from common import FOLDER, LABELS, RESULTS, SEED, heading, load_split, save_figure, start_log
from model_tools import add_position, class_scores, overall_scores

import time

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn import svm, tree
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODELS = FOLDER / "models"
MODELS.mkdir(exist_ok = True)
start_log("q1_2")

train = add_position(load_split("train"))
val = add_position(load_split("validation"))
y_train, y_val = train["label"], val["label"]

def fit_and_score(model):
    """ Train on the training data, return the scores on training and validation data. """
    start = time.time()
    model.fit(train, y_train)
    seconds = time.time() - start
    scores = overall_scores(y_val, model.predict(val))
    train_scores = overall_scores(y_train, model.predict(train))
    return {"macro F1": scores["macro F1"], "accuracy": scores["accuracy"], "training macro F1": train_scores["macro F1"], "seconds": seconds}

def show_results(results, name):
    """ Print the experiments with the best first, save them and return the best row. """
    # Macro F1 weights each label equally, so smaller classes matter during model selection.
    results = pd.DataFrame(results).sort_values("macro F1", ascending = False)
    print(results.round(4).to_string(index = False))
    results.to_csv(RESULTS / f"{name}.csv", index = False)
    return results.iloc[0]

#-------------------------------------------
# 0. The simplest possible reference: always predict the largest class
#-------------------------------------------
heading("0. Always predict the largest class")

majority = y_train.value_counts().index[0]
reference = overall_scores(y_val, np.full(len(y_val), majority))
print(f"Always '{majority}': macro F1 {reference['macro F1']:.4f}, " f"accuracy {reference['accuracy']:.4f}")

# (i) Position only
heading("(i) Position only")

position_sets = {
    "from the start": ["position"],
    "whole abstract": ["position", "from_end", "relative"],
}

# Trees can split on position thresholds, capturing changes in label proportions across an abstract.
def position_model(features, max_leaf_nodes):
    return Pipeline([
        ("features", ColumnTransformer([("position", "passthrough", features)])),
        ("tree", tree.DecisionTreeClassifier(max_leaf_nodes = max_leaf_nodes, random_state = SEED)),
    ])

results = []
for feature_name, features in position_sets.items():
    for max_leaf_nodes in [5, 10, 20, 50, 100, 200]:
        scores = fit_and_score(position_model(features, max_leaf_nodes))
        results.append({"position": feature_name, "max_leaf_nodes": max_leaf_nodes, **scores})
best = show_results(results, "q1_2_position_experiments")
best_position = position_model(position_sets[best["position"]], int(best["max_leaf_nodes"]))

# (ii) Words only
heading("(ii) Words only")

token_patterns = {"without @ and punctuation": r"(?u)\b\w\w+\b", "with @ and punctuation": r"\S+"}

def tfidf(tokens, ngrams):
    # Excluding singleton terms reduces noise from one-off words in the training data.
    return TfidfVectorizer(token_pattern = token_patterns[tokens], ngram_range = (1, ngrams), min_df = 2, sublinear_tf = True)

def words_model(tokens, ngrams, C):
    # Linear SVMs work well with sparse, high-dimensional TF-IDF features.
    return Pipeline([
        ("features", ColumnTransformer([("words", tfidf(tokens, ngrams), "text")])),
        ("svm", svm.LinearSVC(C = C, random_state = SEED)),
    ])

results = []
for tokens in token_patterns:
    for ngrams in [1, 2]:
        for C in [0.03, 0.1, 0.3, 1]:
            scores = fit_and_score(words_model(tokens, ngrams, C))
            results.append({"tokens": tokens, "ngrams": ngrams, "C": C, **scores})
best_text = show_results(results, "q1_2_words_experiments")
best_words = words_model(best_text["tokens"], int(best_text["ngrams"]), float(best_text["C"]))

# (iii) Combined position and words
heading("(iii) Combined position and words")
onehot_sets = {
    "from the start": ["position"],
    "whole abstract": ["position", "from_end"],
}

def combined_model(position, C):
    return Pipeline([
        ("features", ColumnTransformer([
            ("words", tfidf(best_text["tokens"], int(best_text["ngrams"])), "text"),
            # One-hot encoding avoids assuming discrete positions are equally spaced.
            ("position", OneHotEncoder(handle_unknown = "ignore"), onehot_sets[position]),
        ])),
        ("svm", svm.LinearSVC(C = C, random_state = SEED)),
    ])

results = []
for position in onehot_sets:
    for C in [0.03, 0.1, 0.3, 1]:
        scores = fit_and_score(combined_model(position, C))
        results.append({"position": position, "C": C, **scores})
best = show_results(results, "q1_2_combined_experiments")
best_combined = combined_model(best["position"], float(best["C"]))

# The three final baselines
heading("Comparison of the three final baselines (validation data)")

models = {"position": best_position, "words": best_words, "combined": best_combined}
predictions = val[["abstract_id", "sentence_id", "label"]].copy()

overall, per_class = {}, {}
for name, model in models.items():
    model.fit(train, y_train)
    predictions[name] = model.predict(val)
    overall[name] = overall_scores(y_val, predictions[name])
    per_class[name] = class_scores(y_val, predictions[name])
    joblib.dump(model, MODELS / f"q1_2_{name}.joblib")
predictions.to_csv(RESULTS / "q1_2_predictions.csv", index = False)

overall = pd.DataFrame(overall).T
print(overall.round(4))
for name, table in per_class.items():
    print(f"\n{name}")
    print(table.round(3))

f1 = pd.DataFrame({name: table["F1"] for name, table in per_class.items()})
f1.to_csv(RESULTS / "q1_2_f1_per_class.csv")
ax = f1.plot.bar(figsize = (7, 3.8), rot = 0, width = 0.8, color = ["tab:orange", "tab:blue", "tab:green"])
ax.set_ylabel("F1 (validation)")
ax.set_ylim(0, 1)
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.4))
save_figure("q1_2_f1_per_class")

# Which mistakes do the baselines make? 
fig, axes = plt.subplots(1, 3, figsize = (13, 5.5), sharey = True)
for ax, name in zip(axes, models):
    matrix = 100 * confusion_matrix(y_val, predictions[name], labels = LABELS, normalize = "true")
    ax.imshow(matrix, cmap = "Blues", vmin = 0, vmax = 100)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha = "center", va = "center", color = "white" if matrix[i, j] > 55 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation = 40, ha = "right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_title(name)
    ax.set_xlabel("Predicted label")
axes[0].set_ylabel("True label")
save_figure("q1_2_confusion_matrices")

# What vs. Where: share of the sentences of each label (%)
heading("What vs. Where: share of the sentences of each label (%)")

position_right = predictions["position"] == y_val
words_right = predictions["words"] == y_val
who = pd.DataFrame({
    "both right": position_right & words_right,
    "only words right": ~position_right & words_right,
    "only position right": position_right & ~words_right,
    "both wrong": ~position_right & ~words_right
}).groupby(y_val).mean().loc[LABELS] * 100
who["combined right"] = (predictions["combined"] == y_val).groupby(y_val).mean() * 100

print(who.round(1))
who.to_csv(RESULTS / "q1_2_words_or_position.csv")

# Which words does the SVM use for each label?
heading("Which words does the SVM use for each label?")

words = best_words.named_steps["features"].named_transformers_["words"].get_feature_names_out()
weights = best_words.named_steps["svm"]
for label, coefficients in zip(weights.classes_, weights.coef_):
    top = words[np.argsort(coefficients)[::-1][:12]]
    print(f"{label:12s}", " | ".join(top))
