""" Problem 2: Question 2.2. Context-level RNN. """
from tools import (AFTER, BEFORE, LABELS, MODELS, NAMES, RESULTS, SEED, build_context_model, compare_models, draw_table, f1_per_class, fit_model, heading, label_numbers, load_split, make_encoder, neighbours, overall_scores, plot_f1_per_class, plot_histories, predict_labels, save_figure, sentence_vectors, to_numbers)

import json
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

MAX_BEFORE = 6
MAX_AFTER = 6
BATCH_SIZE = 256
SEEDS = [SEED, 1, 2]
RUNS = RESULTS + "q2_2_runs/"
os.makedirs(RUNS, exist_ok = True)

#-------------------------------------------
# 1. One vector per sentence, from the RNN in Question 2.1
#-------------------------------------------
heading("1. Sentence vectors")

train = load_split("train")
val = load_split("validation")
y_train, y_val = label_numbers(train["label"]), label_numbers(val["label"])

encoder = make_encoder(train["text"])
sentence_rnn = tf.keras.models.load_model(MODELS + "q2_1_sentence_rnn.keras")
start = time.time()
vectors_train = sentence_vectors(sentence_rnn, to_numbers(encoder, train["text"]))
vectors_val = sentence_vectors(sentence_rnn, to_numbers(encoder, val["text"]))

# The parameters of the sentence RNN without its last layer
parameters_vectors = sentence_rnn.count_params() - sentence_rnn.layers[-1].count_params()
print("Training vectors:", vectors_train.shape)
print("Validation vectors:", vectors_val.shape)
print(f"Time: {time.time() - start:.0f} s")
print(f"Parameters in the sentence encoder (not trained again): {parameters_vectors:,}")

#-------------------------------------------
# 2. Functions
#-------------------------------------------
def run_file(before, after, seed):
    """ The name of the files for one context model, without the file type. """
    return RUNS + f"before{before}_after{after}_seed{seed}"

def run_experiment(before, after, seed = SEED):
    """ Train a context model and save it. If the result already exists, it is loaded instead. """
    file = run_file(before, after, seed)

    if not os.path.exists(file + ".json"):
        x_train = neighbours(train, vectors_train, before, after)
        x_val = neighbours(val, vectors_val, before, after)
        model = build_context_model(before, after, seed)
        history, seconds = fit_model(model, x_train, y_train, x_val, y_val, BATCH_SIZE)
        predictions = predict_labels(model, x_val)
        result = {
            "before": before,
            "after": after,
            "seed": seed,
            **overall_scores(val["label"], predictions),
            "val loss": min(history["val_loss"]),
            "best epoch": int(np.argmin(history["val_loss"])) + 1,
            "seconds": seconds,
            "new parameters": model.count_params(),
        }
        model.save(file + ".keras")
        with open(file + ".json", "w") as f:
            json.dump({"history": history, "result": result, "predictions": predictions.tolist()}, f)

    with open(file + ".json") as f:
        return json.load(f)

#-------------------------------------------
# 3. How many sentences before and after?
#-------------------------------------------
heading("3. How many sentences before and after?")

rows = []
for before in range(MAX_BEFORE + 1):
    for after in range(MAX_AFTER + 1):
        result = run_experiment(before, after)["result"]
        rows.append(result)
        print(f"{before} before, {after} after: macro F1 {result['macro F1']:.4f} ({result['seconds']:.0f} s)")

results = pd.DataFrame(rows)
results.sort_values("macro F1", ascending = False).to_csv(RESULTS + "q2_2_experiments.csv", index = False)

grid = results.pivot(index = "before", columns = "after", values = "macro F1")
print("\nMacro F1 (rows = sentences before, columns = sentences after)")
print(grid.round(4))

fig, ax = plt.subplots(figsize = (6.5, 5))
high = results["macro F1"].max()
image = draw_table(ax, grid, "Blues", 0.80, high, decimals = 3, white_above = (0.80 + high) / 2)
ax.add_patch(Rectangle((AFTER - 0.5, BEFORE - 0.5), 1, 1, fill = False, edgecolor = "black", linewidth = 2))
ax.set_xlabel("Sentences after")
ax.set_ylabel("Sentences before")
fig.colorbar(image, label = "Macro F1 (validation)")
save_figure("q2_2_number_of_sentences")

best = results.loc[results["macro F1"].idxmax()]
print(f"\nHighest macro F1: {best['before']:.0f} before and {best['after']:.0f} after")

# From here on, BEFORE and AFTER from tools.py are used. They must be the same as the best numbers above
print(f"Used in the final models: {BEFORE} before and {AFTER} after")

#-------------------------------------------
# 4. The value of looking ahead, with three random seeds
#-------------------------------------------
heading("4. The value of looking ahead")

versions = {
    "no neighbours": (0, 0),
    "only before": (BEFORE, 0),
    "only after": (0, AFTER),
    "before and after": (BEFORE, AFTER),
    "2 before, 2 after": (2, 2),
}

rows, histories = [], {}
for name, (before, after) in versions.items():
    scores = [run_experiment(before, after, seed)["result"]["macro F1"] for seed in SEEDS]
    rows.append({"version": name, "before": before, "after": after,
                 "mean macro F1": np.mean(scores), "lowest": min(scores), "highest": max(scores)})
    histories[name] = run_experiment(before, after)["history"]

seeds = pd.DataFrame(rows)
print(seeds.round(4).to_string(index = False))
seeds.to_csv(RESULTS + "q2_2_seeds.csv", index = False)
plot_histories(histories, "q2_2_training")

#-------------------------------------------
# 5. (a) Comparison with the sentence-level RNN and the baselines, per class
#-------------------------------------------
heading("5. (a) Comparison of all models (validation data)")

run_before, run_both = run_experiment(BEFORE, 0), run_experiment(BEFORE, AFTER)

table = pd.read_csv(RESULTS + "q1_2_predictions.csv")
table["sentence RNN"] = pd.read_csv(RESULTS + "q2_1_predictions.csv")["sentence_rnn"]
table["context: before"] = run_before["predictions"]
table["context: before + after"] = run_both["predictions"]
table.to_csv(RESULTS + "q2_2_predictions.csv", index = False)

print(compare_models(val["label"], table[NAMES]).round(4))
f1 = f1_per_class(val["label"], table[NAMES])
f1.to_csv(RESULTS + "q2_2_f1_per_class.csv")
print("\nF1 per class")
print(f1.round(3).to_string())
plot_f1_per_class(f1, "q2_2_f1_per_class")

print("\nWhich labels are the objective and background sentences given? (%)")
for name in ["sentence RNN", "context: before", "context: before + after"]:
    shares = pd.crosstab(val["label"], table[name], normalize = "index")[LABELS] * 100
    print(f"\n{name}")
    print(shares.loc[["background", "objective"]].round(1).to_string())

# The cost: a context model also needs the sentence-level RNN, so its parameters and time are added
with open(RESULTS + "q2_1_final.json") as f:
    seconds_21 = json.load(f)["results"]["seconds"]
cost = [{"model": "sentence RNN", "parameters": sentence_rnn.count_params(), "training (s)": seconds_21}]
for name, run in [("context: before", run_before), ("context: before + after", run_both)]:
    cost.append({
        "model": name,
        "parameters": parameters_vectors + run["result"]["new parameters"],
        "training (s)": seconds_21 + run["result"]["seconds"],
    })
print("\nThe cost, including the sentence-level RNN that the context models build on")
print(pd.DataFrame(cost).to_string(index = False, float_format = "{:,.0f}".format))

#-------------------------------------------
# 6. (b) Examples where the context changes the prediction
#-------------------------------------------
heading("6. (b) Examples where the context changes the prediction")

truth = val["label"]
alone, back, both = table["sentence RNN"], table["context: before"], table["context: before + after"]
cases = {
    "The context corrects the sentence-level RNN": (alone != truth) & (back == truth) & (both == truth),
    "Only correct when the model also looks ahead": (alone != truth) & (back != truth) & (both == truth),
    "The context makes a correct prediction wrong": (alone == truth) & (both != truth),
}

def show_example(row):
    """ Print a sentence (marked with >>), its predictions and the two sentences on each side. """
    print(f"\nAbstract {val.loc[row, 'abstract_id']}, sentence_id {val.loc[row, 'sentence_id']}. True label: {truth[row]}")
    print(f"Sentence RNN: {alone[row]} | before: {back[row]} | before + after: {both[row]}")
    around = val.loc[row - 2:row + 2]
    around = around[around["abstract_id"] == val.loc[row, "abstract_id"]]
    for i, sentence in around.iterrows():
        mark = ">>" if i == row else "  "
        print(f" {mark} [{sentence['sentence_id']}, {sentence['label']}] {sentence['text'][:230]}")

for title, chosen in cases.items():
    print(f"\n--- {title}: {chosen.sum()} sentences ({chosen.mean():.1%}) ---")
    print("By true label:", truth[chosen].value_counts().reindex(LABELS, fill_value = 0).to_dict())
    for row in val[chosen].sample(3, random_state = SEED).index:
        show_example(row)

#-------------------------------------------
# 7. Save the two final models with a fixed name for Question 2.3 and 3.2
#-------------------------------------------
for name, before, after in [("before", BEFORE, 0), ("both", BEFORE, AFTER)]:
    model = tf.keras.models.load_model(run_file(before, after, SEED) + ".keras")
    model.save(MODELS + f"q2_2_context_{name}.keras")