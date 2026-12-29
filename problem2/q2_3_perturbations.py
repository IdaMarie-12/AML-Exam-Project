""" Problem 2: Question 2.3. Is the model reading or counting? """

from tools import (COLORS, LABELS, NAMES, RESULTS, SENTENCE_LEN, compare_models, draw_table, f1_per_class, heading, load_models, load_split, predict_all, save_figure)

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

SEEDS = [1, 2, 3, 4, 5]

#-------------------------------------------
# 1. Load the six models
#-------------------------------------------
models = load_models(load_split("train"))

#-------------------------------------------
# 2. The original validation data
#-------------------------------------------
heading("2. The original validation data")

val = load_split("validation")
original = predict_all(models, val)
original_scores = compare_models(val["label"], original)
original_class = f1_per_class(val["label"], original)

print("Macro F1 (must be the same as in Question 2.2.)")
print(original_scores["macro F1"].round(4).to_string())

all_changes = {}                 # the change in macro F1, for each experiment
class_changes = {}               # the change in F1 for each class, for each experiment
tables = []

#-------------------------------------------
# 3. Experiment A and C: shuffle the sentences or the words
#-------------------------------------------
def shuffle_sentences(df, seed):
    """ New random order of the sentences in each abstract. Each sentence keeps its label. """
    return df.sample(frac = 1, random_state = seed).sort_values("abstract_id", kind = "stable")

def shuffle_words(df, seed):
    """ New random order of the words in each sentence. The RNN only reads the first 60 words, so only they are shuffled. """
    rng = np.random.default_rng(seed)
    sentences = []
    for text in df["text"]:
        words = text.split()
        shuffled = list(rng.permutation(words[:SENTENCE_LEN]))
        sentences.append(" ".join(shuffled + words[SENTENCE_LEN:]))
    df = df.copy()
    df["text"] = sentences
    return df

for experiment, shuffle in [("A. Shuffle sentences", shuffle_sentences), ("C. Shuffle words", shuffle_words)]:
    heading(experiment)
    example = shuffle(val, SEEDS[0])
    first = example[example["abstract_id"] == val["abstract_id"].iloc[0]].head(4)
    print("Example: the first abstract after the change")
    for text, label in zip(first["text"], first["label"]):
        print(f"[{label}] {text[:110]}")

    # Repeat with five random orders, so the result does not depend on one lucky or unlucky order
    macro_f1, accuracy, classes, changed = [], [], [], []
    for seed in SEEDS:
        new = shuffle(val, seed)
        predictions = predict_all(models, new)
        scores = compare_models(new["label"], predictions)
        macro_f1.append(scores["macro F1"])
        accuracy.append(scores["accuracy"])
        classes.append(f1_per_class(new["label"], predictions))
        changed.append((predictions.loc[val.index] != original).mean() * 100)
    macro_f1 = pd.DataFrame(macro_f1)

    table = pd.DataFrame({
        "original": original_scores["macro F1"],
        "after": macro_f1.mean(),
        "change": macro_f1.mean() - original_scores["macro F1"],
        "lowest": macro_f1.min(),
        "highest": macro_f1.max(),
        "change in accuracy": pd.DataFrame(accuracy).mean() - original_scores["accuracy"],
        "changed predictions (%)": pd.DataFrame(changed).mean(),
    }).loc[NAMES]
    all_changes[experiment] = table["change"]
    class_changes[experiment] = sum(classes) / len(SEEDS) - original_class
    tables.append(table.assign(experiment = experiment))

    print(f"\nMacro F1, average of {len(SEEDS)} random orders")
    print(table.round(3).to_string())
    print("\nChange in F1 for each class")
    print(class_changes[experiment].round(3).to_string())

#-------------------------------------------
# 4. Experiment B: remove the first sentences
#-------------------------------------------
heading("B. remove the first sentences")

for n in [1, 2, 3]:
    # Compare the predictions for the sentences that are left, before and after the first ones are removed
    new = val[val["sentence_id"] >= n]
    y = new["label"]
    old_predictions = original.loc[new.index]
    new_predictions = predict_all(models, new)
    old_scores, new_scores = compare_models(y, old_predictions), compare_models(y, new_predictions)
    old_class, new_class = f1_per_class(y, old_predictions), f1_per_class(y, new_predictions)

    table = pd.DataFrame({
        "original": old_scores["macro F1"],
        "after": new_scores["macro F1"],
        "change": new_scores["macro F1"] - old_scores["macro F1"],
        "change in accuracy": new_scores["accuracy"] - old_scores["accuracy"],
        "changed predictions (%)": (new_predictions != old_predictions).mean() * 100,
    })
    experiment = f"B. Remove first {n}"
    all_changes[experiment] = table["change"]
    class_changes[experiment] = new_class - old_class
    tables.append(table.assign(experiment = experiment))

    print(f"\n--- Remove the first {n} sentences: {len(new)} sentences left ---")
    print("Labels left (%):", (y.value_counts(normalize = True).reindex(LABELS) * 100).round(1).to_dict())
    print("\nMacro F1 for the sentences that are left")
    print(table.round(3).to_string())
    print("Original F1 for objective, position model:", round(old_class.loc["objective", "position"], 3))
    print("\nChange in F1 for each class")
    print(class_changes[experiment].round(3).to_string())

    # Does a model believe that the new first sentence is the start of the abstract?
    first = new.drop_duplicates("abstract_id").index
    start = ["background", "objective"]
    share = pd.DataFrame({
        "original": old_predictions.loc[first].isin(start).mean() * 100,
        "after": new_predictions.loc[first].isin(start).mean() * 100,
    })
    print(f"\nShare of the new first sentences labelled as background or objective (%). True share: {y.loc[first].isin(start).mean():.1%}")
    print(share.round(1).to_string())

pd.concat(tables).rename_axis("model").to_csv(RESULTS + "q2_3_macro_f1.csv")
pd.concat(class_changes, names = ["experiment", "label"]).to_csv(RESULTS + "q2_3_change_per_class.csv")

#-------------------------------------------
# 5. All experiments together
#-------------------------------------------
heading("5. All experiments together")

order = ["A. Shuffle sentences", "B. Remove first 1", "B. Remove first 2", "B. Remove first 3", "C. Shuffle words"]
change = pd.DataFrame(all_changes)[order]
print(change.round(3).to_string())

ax = change.T.plot.bar(figsize = (11, 4.2), rot = 0, width = 0.85, color = [COLORS[name] for name in NAMES])
ax.axhline(0, color = "black", linewidth = 0.8)
ax.set_ylabel("Change in macro F1")
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q2_3_change_in_macro_f1")

# Which classes are affected?
fig, axes = plt.subplots(1, 3, figsize = (14, 4.8), sharey = True)
for ax, experiment in zip(axes, ["A. Shuffle sentences", "B. Remove first 3", "C. Shuffle words"]):
    draw_table(ax, class_changes[experiment].T, "RdBu", low = -0.7, high = 0.7, decimals = 2, white_above = 0.45)
    ax.tick_params(axis = "x", rotation = 30)
    ax.set_title(experiment)
fig.suptitle("Change in F1 per class")
save_figure("q2_3_change_per_class")