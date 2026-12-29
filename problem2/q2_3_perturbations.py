""" Problem 2 Question 2.3. Is the model reading or counting? """

from common import FOLDER, LABELS, RESULTS, heading, load_split, save_figure, start_log
from context_tools import load_sentence_encoder, neighbours
from model_tools import add_position, class_scores, overall_scores
from rnn_tools import SENTENCE_LEN, make_vectorizer, predict_labels, to_numbers

import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

SEEDS = [1, 2, 3, 4, 5]
MODELS = FOLDER / "models"
start_log("q2_3")

#-------------------------------------------
# 1. Load the six models
#-------------------------------------------
baselines = {name: joblib.load(MODELS / f"q1_2_{name}.joblib") for name in ["position", "words", "combined"]}
sentence_rnn = tf.keras.models.load_model(MODELS / "q2_1_sentence_rnn.keras", compile = False)
context_before = tf.keras.models.load_model(MODELS / "q2_2_context_before.keras", compile = False)
context_both = tf.keras.models.load_model(MODELS / "q2_2_context_both.keras", compile = False)
settings = json.loads((RESULTS / "q2_2_final.json").read_text())
BEFORE, AFTER = settings["before"], settings["after"]
vectorizer, encoder = make_vectorizer(), load_sentence_encoder()

NAMES = ["position", "words", "combined", "sentence RNN", "context: before", "context: before + after"]
COLORS = ["tab:orange", "tab:blue", "tab:green", "tab:red", "tab:purple", "tab:brown"]

def predict_all(df):
    """ The predictions of all six models, with one row for each sentence in df. """
    df = add_position(df)
    x = to_numbers(vectorizer, df["text"])
    vectors = encoder.predict(x, batch_size = 512, verbose = 0)
    predictions = {name: model.predict(df) for name, model in baselines.items()}
    predictions["sentence RNN"] = predict_labels(sentence_rnn, x)
    predictions["context: before"] = predict_labels(context_before, neighbours(df, vectors, BEFORE, 0))
    predictions["context: before + after"] = predict_labels(context_both, neighbours(df, vectors, BEFORE, AFTER))

    return pd.DataFrame(predictions, index = df.index)[NAMES]

def macro_f1(truth, predictions):
    return pd.Series({name: overall_scores(truth, predictions[name])["macro F1"] for name in NAMES})

def accuracy(truth, predictions):
    return pd.Series({name: overall_scores(truth, predictions[name])["accuracy"] for name in NAMES})

def f1_per_class(truth, predictions):
    return pd.DataFrame({name: class_scores(truth, predictions[name])["F1"] for name in NAMES})

#-------------------------------------------
# 2. The original validation data
#-------------------------------------------
heading("2. The original validation data")

val = load_split("validation")
original = predict_all(val)
original_f1, original_class = macro_f1(val["label"], original), f1_per_class(val["label"], original)

print("Macro F1 (must be the same as in Question 2.2.)")
print(original_f1.round(4).to_string())

#-------------------------------------------
# 3. Experiment A and C: shuffle the sentences or the words
#-------------------------------------------
def shuffle_sentences(df, seed):
    """ New random order of the sentences in each abstract. Each sentence keeps its label. """
    return df.sample(frac = 1, random_state = seed).sort_values("abstract_id", kind = "stable")

def shuffle_words(df, seed):
    """ New random order of the words in each sentence. Only the first SENTENCE_LEN words are shuffled, so that the RNN sees exactly the same words as before. """
    rng = np.random.default_rng(seed)

    def shuffle(sentence):
        words = sentence.split()
        return " ".join(list(rng.permutation(words[:SENTENCE_LEN])) + words[SENTENCE_LEN:])

    return df.assign(text = df["text"].map(shuffle))

rows, class_changes = [], {}
for experiment, change in [("A. Shuffle sentences", shuffle_sentences), ("C. Shuffle words", shuffle_words)]:
    heading(experiment)
    example = change(val, SEEDS[0])
    first = example[example["abstract_id"] == val["abstract_id"].iloc[0]]
    print("Example: the first abstract after the change")
    for text, label in zip(first["text"].head(4), first["label"]):
        print(f"[{label}] {text[:110]}")

    scores, accuracies, classes, changed = [], [], [], []
    for seed in SEEDS:
        new = change(val, seed)
        predictions = predict_all(new)
        scores.append(macro_f1(new["label"], predictions))
        accuracies.append(accuracy(new["label"], predictions))
        classes.append(f1_per_class(new["label"], predictions))
        changed.append((predictions.loc[val.index] != original).mean() * 100)
    scores = pd.DataFrame(scores)
    table = pd.DataFrame({
        "original": original_f1,
        "after": scores.mean(),
        "change": scores.mean() - original_f1,
        "lowest": scores.min(),
        "highest": scores.max(),
        "change in accuracy": pd.DataFrame(accuracies).mean() - accuracy(val["label"], original),
        "changed predictions (%)": pd.DataFrame(changed).mean(),
    })
    print(f"\nMacro F1, average of {len(SEEDS)} random orders")
    print(table.round(3).to_string())
    class_changes[experiment] = sum(classes) / len(SEEDS) - original_class
    print("\nChange in F1 for each class")
    print(class_changes[experiment].round(3).to_string())
    rows += [{"experiment": experiment, "model": name, **table.loc[name]} for name in NAMES]

#-------------------------------------------
# 4. Experiment B: remove the first sentences
#-------------------------------------------
heading("B. remove the first sentences")

for n in [1, 2, 3]:
    new = val[val["sentence_id"] >= n]
    predictions = predict_all(new)
    same = original.loc[new.index]
    before, after = macro_f1(new["label"], same), macro_f1(new["label"], predictions)
    table = pd.DataFrame({
        "original": before,
        "after": after,
        "change": after - before,
        "change in accuracy": accuracy(new["label"], predictions) - accuracy(new["label"], same),
        "changed predictions (%)": (predictions != same).mean() * 100,
    })
    print(f"\n--- Remove the first {n} sentences: {len(new)} sentences left ---")
    print("Labels left (%):", (new["label"].value_counts(normalize = True).reindex(LABELS) * 100).round(1).to_dict())
    print("\nMacro F1 for the sentences that are left")
    print(table.round(3).to_string())
    print("Original F1 for objective, position model:", round(f1_per_class(new["label"], same).loc["objective", "position"], 3))
    experiment = f"B. Remove first {n}"
    class_changes[experiment] = f1_per_class(new["label"], predictions) - f1_per_class(new["label"], same)
    print("\nChange in F1 for each class")
    print(class_changes[experiment].round(3).to_string())
    rows += [{"experiment": experiment, "model": name, **table.loc[name]} for name in NAMES]

    # Does a model believe that the new first sentence is the start of the abstract?
    first = new.drop_duplicates("abstract_id").index
    start = ["background", "objective"]
    share = pd.DataFrame({"original": same.loc[first].isin(start).mean() * 100, "after": predictions.loc[first].isin(start).mean() * 100})
    print(f"\nShare of the new first sentences labelled as background or objective (%). " f"True share: {new.loc[first, "label"].isin(start).mean():.1%}")
    print(share.round(1).to_string())

results = pd.DataFrame(rows)
results.to_csv(RESULTS / "q2_3_macro_f1.csv", index = False)
pd.concat(class_changes, names = ["experiment", "label"]).to_csv(RESULTS / "q2_3_change_per_class.csv")

#-------------------------------------------
# 5. All experiments together
#-------------------------------------------
heading("5. All experiments together")

experiments = ["A. Shuffle sentences", "B. Remove first 1", "B. Remove first 2", "B. Remove first 3", "C. Shuffle words"]
change = results.pivot(index = "model", columns = "experiment", values = "change").loc[NAMES, experiments]
print(change.round(3).to_string())

ax = change.T.plot.bar(figsize = (11, 4.2), rot = 0, width = 0.85, color = COLORS)
ax.axhline(0, color = "black", linewidth = 0.8)
ax.set_xlabel("")
ax.set_ylabel("Change in macro F1")
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q2_3_change_in_macro_f1")

# Which classes are affected?
fig, axes = plt.subplots(1, 3, figsize = (14, 4.8), sharey = True)
for ax, experiment in zip(axes, ["A. Shuffle sentences", "B. Remove first 3", "C. Shuffle words"]):
    table = class_changes[experiment].T.loc[NAMES, LABELS]
    ax.imshow(table, cmap = "RdBu", vmin = -0.7, vmax = 0.7, aspect = "auto")
    for i in range(len(NAMES)):
        for j in range(len(LABELS)):
            value = table.iloc[i, j]
            ax.text(j, i, f"{round(value, 2) + 0:.2f}", ha = "center", va = "center", color = "white" if abs(value) > 0.45 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation = 30, ha = "right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_title(experiment)
fig.suptitle("Change in F1 per class")
save_figure("q2_3_change_per_class")