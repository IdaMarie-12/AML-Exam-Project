""" Problem 2: Question 2.1. Sentence-level RNN. """

from tools import (COLORS, LABELS, MODELS, RESULTS, SEED, SENTENCE_LEN, STEP4_HIGHLIGHT_COLOR, VOCAB_SIZE, class_scores, compare_models, f1_per_class, fit_model, heading, label_numbers, load_split, make_encoder, overall_scores, plot_f1_per_class, plot_histories, predict_labels, save_figure, save_vocabulary, to_numbers)

import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

N_ABSTRACTS = 5000               # the experiments use 5,000 of the 15,000 training abstracts, to save time
BATCH_SIZE = 128
RUNS = RESULTS + "q2_1_runs/"
os.makedirs(RUNS, exist_ok = True)

#-------------------------------------------
# 1. Data preparation
#-------------------------------------------
heading("1. Data preparation")

train = load_split("train")
val = load_split("validation")

encoder = make_encoder(train["text"])
save_vocabulary(encoder)
x_train, y_train = to_numbers(encoder, train["text"]), label_numbers(train["label"])
x_val, y_val = to_numbers(encoder, val["text"]), label_numbers(val["label"])

# Choose whole abstracts at random, not single sentences
ids = train["abstract_id"].drop_duplicates().sample(N_ABSTRACTS, random_state = SEED)
small = train["abstract_id"].isin(ids).to_numpy()
x_small, y_small = x_train[small], y_train[small]

print(f"Vocabulary size {VOCAB_SIZE:,}, sequence length {SENTENCE_LEN}")
print("All training sentences:          ", x_train.shape)
print("Sentences in the experiment:     ", x_small.shape)
print("Validation sentences:            ", x_val.shape)
print("First sentence as word numbers:  ", x_train[0][:20])

#-------------------------------------------
# 2. Functions
#-------------------------------------------
def build_model(s):
    """ Embedding -> LSTM or GRU -> softmax, with the settings in the dictionary s. """
    tf.keras.utils.set_random_seed(s["seed"])

    if s["cell"] == "LSTM":
        rnn = tf.keras.layers.LSTM(s["units"], dropout = s["dropout"], recurrent_dropout = s["recurrent_dropout"])
    else:
        rnn = tf.keras.layers.GRU(s["units"], dropout = s["dropout"], recurrent_dropout = s["recurrent_dropout"])
    if s["bidirectional"]:
        rnn = tf.keras.layers.Bidirectional(rnn)

    if s["optimizer"] == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate = s["learning_rate"])
    else:
        optimizer = tf.keras.optimizers.RMSprop(learning_rate = s["learning_rate"])

    model = tf.keras.models.Sequential([
        tf.keras.Input(shape = (SENTENCE_LEN,)),
        # mask_zero: the RNN skips the padding, so it does not end a short sentence by reading zeros
        tf.keras.layers.Embedding(input_dim = VOCAB_SIZE, output_dim = s["embedding"], mask_zero = True),
        rnn,
        tf.keras.layers.Dense(len(LABELS), activation = "softmax"),
    ])
    model.compile(loss = "sparse_categorical_crossentropy", optimizer = optimizer, metrics = ["accuracy"])
    return model

def train_and_score(s, x, y):
    """ Train a model with the settings s. Returns the model and everything we want to save about the run. """
    model = build_model(s)
    history, seconds = fit_model(model, x, y, x_val, y_val, BATCH_SIZE)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    results = {
        **overall_scores(val["label"], predict_labels(model, x_val)),
        "val loss": min(history["val_loss"]),
        "training accuracy": history["accuracy"][best_epoch - 1],
        "best epoch": best_epoch,
        "seconds per epoch": seconds / len(history["loss"]),
        "seconds": seconds,
    }
    return model, {"settings": s, "history": history, "results": results}

def run_experiment(s):
    """ Train on the 5,000 abstracts and save the result. If the result already exists, it is loaded instead. """
    name = "_".join(str(value) for value in s.values())
    file = RUNS + f"{name}_n{N_ABSTRACTS}.json"
    if not os.path.exists(file):
        model, run = train_and_score(s, x_small, y_small)
        with open(file, "w") as f:
            json.dump(run, f)
    with open(file) as f:
        return json.load(f)

all_results = []

def compare(step, title, options, best):
    """ Try each option with the best settings so far. Returns the settings with the highest macro F1. """
    heading(f"{step}. {title}")
    histories, rows = {}, []
    for option, change in options.items():
        s = {**best, **change}                           # the best settings, with one change
        run = run_experiment(s)
        histories[option] = run["history"]
        rows.append({"option": option, **run["results"]})
        all_results.append({"step": step, "option": option, **s, **run["results"]})
        print(f"{option:28s} macro F1 {run['results']['macro F1']:.4f} ({run['results']['seconds']:.0f} s)")

    table = pd.DataFrame(rows)
    print("\n" + table.round(4).to_string(index = False))
    color_overrides = {6: STEP4_HIGHLIGHT_COLOR} if step == "Step 4" else None
    plot_histories(histories, "q2_1_" + step.replace(" ", "_").lower(), color_overrides = color_overrides)

    winner = table.loc[table["macro F1"].idxmax(), "option"]
    print(f"Kept for the next step: {winner}")
    return {**best, **options[winner]}

#-------------------------------------------
# 3. Experiments: one hyperparameter at a time
#-------------------------------------------
best = {
    "cell": "LSTM",
    "bidirectional": False,
    "units": 64,
    "embedding": 100,
    "dropout": 0.0,
    "recurrent_dropout": 0.0,
    "optimizer": "adam",
    "learning_rate": 0.001,
    "seed": SEED,
}

best = compare("Step 1", "LSTM or GRU, one or two directions", {
    "LSTM": {"cell": "LSTM", "bidirectional": False},
    "GRU": {"cell": "GRU", "bidirectional": False},
    "Bidirectional LSTM": {"cell": "LSTM", "bidirectional": True},
    "Bidirectional GRU": {"cell": "GRU", "bidirectional": True},
}, best)

best = compare("Step 2", "number of units", {
    "32 units": {"units": 32},
    "64 units": {"units": 64},
    "128 units": {"units": 128},
}, best)

best = compare("Step 3", "embedding size", {
    "Embedding 50": {"embedding": 50},
    "Embedding 100": {"embedding": 100},
    "Embedding 200": {"embedding": 200},
}, best)

best = compare("Step 4", "dropout and recurrent dropout", {
    "No dropout": {"dropout": 0.0, "recurrent_dropout": 0.0},
    "Dropout 0.3": {"dropout": 0.3, "recurrent_dropout": 0.0},
    "Dropout 0.5": {"dropout": 0.5, "recurrent_dropout": 0.0},
    "Recurrent dropout 0.3": {"dropout": 0.0, "recurrent_dropout": 0.3},
    "Recurrent dropout 0.5": {"dropout": 0.0, "recurrent_dropout": 0.5},
    "Both 0.3": {"dropout": 0.3, "recurrent_dropout": 0.3},
    "Both 0.5": {"dropout": 0.5, "recurrent_dropout": 0.5},
}, best)

best = compare("Step 5", "optimizer and learning rate", {
    "Adam 0.0003": {"optimizer": "adam", "learning_rate": 0.0003},
    "Adam 0.001": {"optimizer": "adam", "learning_rate": 0.001},
    "Adam 0.003": {"optimizer": "adam", "learning_rate": 0.003},
    "RMSprop 0.001": {"optimizer": "rmsprop", "learning_rate": 0.001},
}, best)

#-------------------------------------------
# 4. How large are random differences?
#-------------------------------------------
heading("4. How large are random differences?")

# The same settings with three random seeds
seeds = []
for seed in [SEED, 1, 2]:
    run = run_experiment({**best, "seed": seed})
    seeds.append(run["results"]["macro F1"])
print("Macro F1:", np.round(seeds, 4))
print(f"Mean {np.mean(seeds):.4f}, difference between highest and lowest {max(seeds) - min(seeds):.4f}")

# The best option of one step is tested again in the next step, so the same run can appear more than once
experiments = pd.DataFrame(all_results)
different = experiments.sort_values("macro F1", ascending = False).drop_duplicates(subset = ["macro F1", "seconds"])
different.to_csv(RESULTS + "q2_1_experiments.csv", index = False)
print(f"\nAll {len(different)} settings took {different['seconds'].sum() / 60:.0f} minutes to train. ")

# All experiments in one figure, with the first at the top
experiments = experiments.iloc[::-1]
fig, ax = plt.subplots(figsize = (8, 6))
ax.barh(experiments["step"] + ": " + experiments["option"], experiments["macro F1"], color = COLORS["sentence RNN"])
ax.set_xlabel("Macro F1 (validation)")
ax.set_xlim(0, 1)
ax.set_axisbelow(True)
ax.grid(axis = "x", alpha = 0.4)
save_figure("q2_1_all_experiments")

#-------------------------------------------
# 5. The final sentence-level RNN
#-------------------------------------------
heading("5. The final sentence-level RNN")

# Train on all 15,000 abstracts. If the final model already exists, it is loaded, because later questions build on it
print("Settings:", best)
model_file, run_file = MODELS + "q2_1_sentence_rnn.keras", RESULTS + "q2_1_final.json"
if not (os.path.exists(model_file) and os.path.exists(run_file)):
    model, run = train_and_score(best, x_train, y_train)
    model.save(model_file)
    with open(run_file, "w") as f:
        json.dump(run, f)
model = tf.keras.models.load_model(model_file)
with open(run_file) as f:
    run = json.load(f)

model.summary()
plot_histories({"Final RNN": run["history"]}, "q2_1_final_model", color_overrides = {0: COLORS["sentence RNN"]})

predictions = predict_labels(model, x_val)
table = val[["abstract_id", "sentence_id", "label"]].copy()
table["sentence_rnn"] = predictions
table.to_csv(RESULTS + "q2_1_predictions.csv", index = False)

print()
for name, value in run["results"].items():
    print(f"{name:20s} {value:9,.4f}")
print("\n" + class_scores(val["label"], predictions).round(3).to_string())

#-------------------------------------------
# 6. Comparison with the baseline (from q1_2)
#-------------------------------------------
heading("6. Comparison with the baseline (from q1_2)")

everyone = pd.read_csv(RESULTS + "q1_2_predictions.csv")[["position", "words", "combined"]]
everyone["sentence RNN"] = predictions
print(compare_models(val["label"], everyone).round(4))

f1 = f1_per_class(val["label"], everyone)
print("\nF1 per class")
print(f1.round(3))
plot_f1_per_class(f1, "q2_1_f1_per_class")