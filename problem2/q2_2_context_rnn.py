""" Problem 2 Question 2.2. Context-level RNN. """

from common import FOLDER, LABELS, RESULTS, SEED, heading, load_split, save_figure, start_log
from context_tools import build_context_model, load_sentence_encoder, neighbours
from model_tools import class_scores, overall_scores
from rnn_tools import label_numbers, make_vectorizer, plot_histories, predict_labels, to_numbers

import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

MAX_BEFORE = 6
MAX_AFTER = 6
UNITS = 64
MAX_EPOCHS = 15
BATCH_SIZE = 256
SEEDS = [SEED, 1, 2]

MODELS = FOLDER / "models"
RUNS = RESULTS / "q2_2_runs"
RUNS.mkdir(exist_ok = True)
start_log("q2_2")

#-------------------------------------------
# 1. One vector per sentence, from the RNN in question 2.1.
#-------------------------------------------
heading("1. Sentence vectors")

train = load_split("train")
val = load_split("validation")
y_train, y_val = label_numbers(train["label"]), label_numbers(val["label"])

vectorizer = make_vectorizer()
encoder = load_sentence_encoder()
start = time.time()
vectors_train = encoder.predict(to_numbers(vectorizer, train["text"]), batch_size = 512, verbose = 0)
vectors_val = encoder.predict(to_numbers(vectorizer, val["text"]), batch_size = 512, verbose = 0)

print("Training vectors:", vectors_train.shape)
print("Validation vectors:", vectors_val.shape)
print(f"Time: {time.time() - start:.0f} s")
print(f"Parameters in the sentence encoder (not trained again): {encoder.count_params():,}")

#-------------------------------------------
# 2. Functions
#-------------------------------------------
def train_model(before, after, seed):
    """ Train one context model. Early stopping goes back to the epoch with the lowest validation loss. """
    tf.keras.backend.clear_session()

    model = build_context_model(before, after, UNITS, seed)
    x_train, x_val = neighbours(train, vectors_train, before, after), neighbours(val, vectors_val, before, after)
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor = "val_loss", patience = 2, restore_best_weights = True)

    start = time.time()
    history = model.fit(x_train, y_train, validation_data = (x_val, y_val), epochs = MAX_EPOCHS, batch_size = BATCH_SIZE, callbacks = [early_stopping], verbose = 0).history
    seconds = time.time() - start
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

    return model, history, result, predictions

def run_experiment(before, after, seed = SEED):
    """ Train a context model, or load the result if it already exists. """
    name = f"before{before}_after{after}_seed{seed}"
    file = RUNS / f"{name}.json"

    if not file.exists():
        model, history, result, predictions = train_model(before, after, seed)
        model.save(RUNS / f"{name}.keras")
        file.write_text(json.dumps({"history": history, "result": result, "predictions": predictions.tolist()}))

    run = json.loads(file.read_text())
    run["predictions"] = np.array(run["predictions"])

    return run

#-------------------------------------------
# 3. How many sentences before and after?
#-------------------------------------------
heading("3. How many sentences before and after?")

rows = []

for before in range(MAX_BEFORE + 1):
    for after in range(MAX_AFTER + 1):
        run_result = run_experiment(before, after)["result"]
        rows.append(run_result)
        print(f"{before} before, {after} after: macro F1 {run_result["macro F1"]:.4f} ({run_result["seconds"]:.0f} s)", flush = True)

results = pd.DataFrame(rows)
results.sort_values("macro F1", ascending = False).to_csv(RESULTS / "q2_2_experiments.csv", index = False)

grid = results.pivot(index = "before", columns = "after", values = "macro F1")
print("\nMacro F1 (rows = sentences before, columns = sentences after)")
print(grid.round(4))

fig, ax = plt.subplots(figsize = (6.5, 5))
image = ax.imshow(grid, cmap = "Blues")
middle = (grid.to_numpy().min() + grid.to_numpy().max()) / 2
for i in range(len(grid)):
    for j in range(len(grid.columns)):
        ax.text(j, i, f"{grid.iloc[i, j]:.3f}", ha = "center", va = "center", color = "white" if grid.iloc[i, j] > middle else "black")
ax.set_xticks(range(len(grid.columns)), grid.columns)
ax.set_yticks(range(len(grid)), grid.index)
ax.set_xlabel("Sentences after")
ax.set_ylabel("Sentences before")
fig.colorbar(image, label = "Macro F1 (validation)")
save_figure("q2_2_number_of_sentences")

best = results.loc[results["macro F1"].idxmax()]
BEFORE, AFTER = int(best["before"]), int(best["after"])
print(f"\nHighest macro F1: {BEFORE} before and {AFTER} after")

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

rows = []

for name, (before, after) in versions.items():
    scores = [run_experiment(before, after, seed)["result"]["macro F1"] for seed in SEEDS]
    rows.append({"version": name, "before": before, "after": after, "mean macro F1": np.mean(scores), "lowest": min(scores), "highest": max(scores)})

seeds = pd.DataFrame(rows)
print(seeds.round(4).to_string(index = False))
seeds.to_csv(RESULTS / "q2_2_seeds.csv", index = False)
plot_histories({name: run_experiment(*version)["history"] for name, version in versions.items()}, "q2_2_training")

#-------------------------------------------
# 5. (a) comparison with the sentence-level RNN and the baseline, per class
#-------------------------------------------
heading("5. (a) Comparison of all models (validation data)")

table = pd.read_csv(RESULTS / "q1_2_predictions.csv")
table["sentence RNN"] = pd.read_csv(RESULTS / "q2_1_predictions.csv")["sentence_rnn"]
table["context: before"] = run_experiment(BEFORE, 0)["predictions"]
table["context: before + after"] = run_experiment(BEFORE, AFTER)["predictions"]
table.to_csv(RESULTS / "q2_2_predictions.csv", index = False)
model_names = ["position", "words", "combined", "sentence RNN", "context: before", "context: before + after"]

print(pd.DataFrame({name: overall_scores(val["label"], table[name]) for name in model_names}).T.round(4))
f1 = pd.DataFrame({name: class_scores(val["label"], table[name])["F1"] for name in model_names})
f1.to_csv(RESULTS / "q2_2_f1_per_class.csv")
print("\nF1 per class")
print(f1.round(3).to_string())

ax = f1.plot.bar(figsize = (11, 4), rot = 0, width = 0.85, color = ["tab:orange", "tab:blue", "tab:green", "tab:red", "tab:purple", "tab:brown"])
ax.set_ylabel("F1 (validation)")
ax.set_ylim(0, 1)
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q2_2_f1_per_class")

print("\nWhich labels are the objective and background sentences given? (%)")
for name in ["sentence RNN", "context: before", "context: before + after"]:
    shares = pd.crosstab(val["label"], table[name], normalize = "index").reindex(columns = LABELS, fill_value = 0) * 100
    print(f"\n{name}")
    print(shares.loc[["background", "objective"]].round(1).to_string())

# The cost
final_21 = json.loads((RESULTS / "q2_1_final.json").read_text())
seconds_21 = final_21.get("results", final_21.get("result"))["seconds"]
parameters_21 = tf.keras.models.load_model(MODELS / "q2_1_sentence_rnn.keras").count_params()
cost = [{"model": "sentence RNN", "parameters": parameters_21, "training (s)": seconds_21}]

for name, (before, after) in [("context: before", (BEFORE, 0)), ("context: before + after", (BEFORE, AFTER))]:
    result = run_experiment(before, after)["result"]
    cost.append({"model": name, "parameters": encoder.count_params() + result["new parameters"], "training (s)": seconds_21 + result["seconds"]})

print("\nThe cost, including the sentence-level RNN that the context models build on")
print(pd.DataFrame(cost).to_string(index = False, float_format = "{:,.0f}".format))

#-------------------------------------------
# 6. (b) Examples where the context changes the prediction
#-------------------------------------------
heading("6. (b) Examples where the context changes the prediction")

truth, alone = val["label"], table["sentence RNN"]
back, full = table["context: before"], table["context: before + after"]
cases = {
    "The context corrects the sentence-level RNN": (alone != truth) & (back == truth) & (full == truth),
    "Only correct when the model also looks ahead": (alone != truth) & (back != truth) & (full == truth),
    "The context makes a correct prediction wrong": (alone == truth) & (full != truth),
}

for title, selected in cases.items():
    print(f"\n--- {title}: {selected.sum()} sentences ({selected.mean():.1%}) ---")
    print("By true label:", truth[selected].value_counts().reindex(LABELS, fill_value = 0).to_dict())
    for row in val[selected].sample(min(3, int(selected.sum())), random_state = SEED).index:
        print(f"\nAbstract {val.loc[row, 'abstract_id']}, sentence_id {val.loc[row, 'sentence_id']}. True label: {truth[row]}")
        print(f"Sentence RNN: {alone[row]} | before: {back[row]} | before + after: {full[row]}")
        for r in range(row - 2, row + 3):
            if r in val.index and val.loc[r, "abstract_id"] == val.loc[row, "abstract_id"]:
                mark = ">>" if r == row else "  "
                print(f" {mark} [{val.loc[r, 'sentence_id']}, {truth[r]}] {val.loc[r, 'text'][:230]}")

# Save the final models a fixed name for question 2.3. and 3.2.
for name, (before, after) in {"before": (BEFORE, 0), "both": (BEFORE, AFTER)}.items():
    run = RUNS / f"before{before}_after{after}_seed{SEED}.keras"
    tf.keras.models.load_model(run).save(MODELS / f"q2_2_context_{name}.keras")
(RESULTS / "q2_2_final.json").write_text(json.dumps({"before": BEFORE, "after": AFTER, "units": UNITS, "seed": SEED}))