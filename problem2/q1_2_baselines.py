""" Problem 2: Question 1.2. What vs Where. """

from tools import (LABELS, RESULTS, SEED, NGRAMS, POSITION_FEATURES, TOKENS, add_position, class_scores, compare_models, draw_table, f1_per_class, fit_baselines, heading, load_split, make_tfidf, one_hot_positions, overall_scores, plot_f1_per_class, predict_baselines, save_baselines, save_figure)

import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.sparse import hstack
from sklearn import svm, tree
from sklearn.metrics import confusion_matrix

train = add_position(load_split("train"))
val = add_position(load_split("validation"))
y_train, y_val = train["label"], val["label"]

def fit_and_score(model, X_train, X_val):
    """ Train on the training data and return the scores on the validation and the training data. """
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start
    scores = overall_scores(y_val, model.predict(X_val))
    scores["training macro F1"] = overall_scores(y_train, model.predict(X_train))["macro F1"]
    scores["seconds"] = seconds
    return scores

def show_results(results, name):
    """ Print the experiments with the best first and save them. """
    results = pd.DataFrame(results).sort_values("macro F1", ascending = False)
    print(results.round(4).to_string(index = False))
    results.to_csv(RESULTS + name + ".csv", index = False)

#-------------------------------------------
# 0. Always predict the largest class
#-------------------------------------------
heading("0. Always predict the largest class")

largest = y_train.value_counts().index[0]
reference = overall_scores(y_val, np.full(len(y_val), largest))
print(f"Always '{largest}': macro F1 {reference['macro F1']:.4f}, accuracy {reference['accuracy']:.4f}")

#-------------------------------------------
# (i) Position only: a decision tree
#-------------------------------------------
heading("(i) Position only")

position_sets = {"from the start": ["position"], "whole abstract": POSITION_FEATURES}

results = []
for name, features in position_sets.items():
    for max_leaf_nodes in [5, 10, 20, 50, 100, 200]:
        model = tree.DecisionTreeClassifier(max_leaf_nodes = max_leaf_nodes, random_state = SEED)
        scores = fit_and_score(model, train[features], val[features])
        results.append({"position": name, "max_leaf_nodes": max_leaf_nodes, **scores})
show_results(results, "q1_2_position_experiments")

#-------------------------------------------
# (ii) Words only: a linear SVM on TF-IDF
#-------------------------------------------
heading("(ii) Words only")

# LinearSVC is a linear SVM made for large data. svm.SVC is too slow with more than 100,000 rows
token_patterns = {"without @ and punctuation": r"(?u)\b\w\w+\b", "with @ and punctuation": TOKENS}

results = []
for name, tokens in token_patterns.items():
    for ngrams in [1, 2]:
        tfidf = make_tfidf(tokens, ngrams)
        X_train = tfidf.fit_transform(train["text"])     # learn the vocabulary from the training data only
        X_val = tfidf.transform(val["text"])
        for C in [0.03, 0.1, 0.3, 1]:
            scores = fit_and_score(svm.LinearSVC(C = C, random_state = SEED), X_train, X_val)
            results.append({"tokens": name, "ngrams": ngrams, "C": C, **scores})
show_results(results, "q1_2_words_experiments")

#-------------------------------------------
# (iii) Combined position and words
#-------------------------------------------
heading("(iii) Combined position and words")

# The best word settings from (ii)
tfidf = make_tfidf(TOKENS, NGRAMS)
words_train = tfidf.fit_transform(train["text"])
words_val = tfidf.transform(val["text"])

position_sets = {"from the start": ["position"], "whole abstract": ["position", "from_end"]}

results = []
for name, features in position_sets.items():
    # hstack puts the word columns and the position columns next to each other
    X_train = hstack([words_train, one_hot_positions(train, features)]).tocsr()
    X_val = hstack([words_val, one_hot_positions(val, features)]).tocsr()
    for C in [0.03, 0.1, 0.3, 1]:
        scores = fit_and_score(svm.LinearSVC(C = C, random_state = SEED), X_train, X_val)
        results.append({"position": name, "C": C, **scores})
show_results(results, "q1_2_combined_experiments")

#-------------------------------------------
# Comparison of the three final baselines
#-------------------------------------------
heading("Comparison of the three final baselines (validation data)")

# fit_baselines in tools.py uses the best settings from the three tables above
baselines = fit_baselines(train)
save_baselines(baselines)
predictions = predict_baselines(baselines, val)
table = pd.concat([val[["abstract_id", "sentence_id", "label"]], predictions], axis = 1)
table.to_csv(RESULTS + "q1_2_predictions.csv", index = False)

print(compare_models(y_val, predictions).round(4))
for name in predictions:
    print(f"\n{name}")
    print(class_scores(y_val, predictions[name]).round(3))

f1 = f1_per_class(y_val, predictions)
f1.to_csv(RESULTS + "q1_2_f1_per_class.csv")
plot_f1_per_class(f1, "q1_2_f1_per_class")

# Which mistakes do the baselines make? Each row in a matrix sums to 100%
fig, axes = plt.subplots(1, 3, figsize = (13, 5.5), sharey = True)
for ax, name in zip(axes, predictions):
    matrix = confusion_matrix(y_val, predictions[name], labels = LABELS, normalize = "true") * 100
    matrix = pd.DataFrame(matrix, index = LABELS, columns = LABELS)
    draw_table(ax, matrix, "Blues", low = 0, high = 100, decimals = 0, white_above = 55)
    ax.tick_params(axis = "x", rotation = 40)
    ax.set_title(name)
    ax.set_xlabel("Predicted label")
axes[0].set_ylabel("True label")
save_figure("q1_2_confusion_matrices")

#-------------------------------------------
# What vs. Where: which sentences does each source of information get right?
#-------------------------------------------
heading("What vs. Where: share of the sentences of each label (%)")

position_right = predictions["position"] == y_val
words_right = predictions["words"] == y_val
who = pd.DataFrame({
    "both right": position_right & words_right,
    "only words right": ~position_right & words_right,
    "only position right": position_right & ~words_right,
    "both wrong": ~position_right & ~words_right,
    "combined right": predictions["combined"] == y_val,
})
who = who.groupby(y_val).mean().loc[LABELS] * 100
print(who.round(1))
who.to_csv(RESULTS + "q1_2_words_or_position.csv")

#-------------------------------------------
# Which words does the SVM use for each label?
#-------------------------------------------
heading("Which words does the SVM use for each label?")

# The SVM has one weight for each word and label. A high weight means that the word points to the label
words = baselines["tfidf"].get_feature_names_out()
model = baselines["words"]
for label, weights in zip(model.classes_, model.coef_):
    top = weights.argsort()[::-1][:12]
    print(f"{label:12s}", " | ".join(words[top]))