""" Problem 2: Question 2.1. Sentence-Level RNN. """

from common import FOLDER, LABELS, RESULTS, SEED, heading, load_split, save_figure, start_log
from model_tools import class_scores, overall_scores
from rnn_tools import SENTENCE_LEN, VOCAB_SIZE, label_numbers, make_vectorizer, plot_histories, predict_labels, to_numbers

import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

N_ABSTRACTS = 5000
MAX_EPOCHS = 15
BATCH_SIZE = 128

MODELS = FOLDER / "models"
RUNS = RESULTS / "q2_1_runs"
MODELS.mkdir(exist_ok = True)
RUNS.mkdir(exist_ok = True)
start_log("q2_1")

#-------------------------------------------
# 1. Data preparation
#-------------------------------------------
heading("1. Data preparation")

train = load_split("train")
val = load_split("validation")

# The vocabulary is built from the training data only
vectorizer = make_vectorizer(train["text"])
x_train = to_numbers(vectorizer, train["text"])
x_val = to_numbers(vectorizer, val["text"])
y_train, y_val = label_numbers(train["label"]), label_numbers(val["label"])

# Choose whole abstracts at random, not single sentences
ids = train["abstract_id"].drop_duplicates()
small = train["abstract_id"].isin(ids.sample(min(N_ABSTRACTS, len(ids)), random_state = SEED)).to_numpy()
x_small, y_small = x_train[small], y_train[small]

print(f"Vocabulary size {VOCAB_SIZE:,}, sequence length {SENTENCE_LEN}")
print("All training sentences:          ", x_train.shape)
print("Sentences in the experiment:     ", x_small.shape)
print("Validation sentences:            ", x_val.shape)
print("First sentence as word numbers:  ", x_train[0][:20])

#-------------------------------------------
# 2. Functions
#-------------------------------------------
START = {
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

def build_models(s):
    """ Embedding -> LSTM or GRU -> softmax, with the settings in s. """
    tf.keras.utils.set_random_seed(s["seed"])
    layer_type = {"LSTM": tf.keras.layers.LSTM, "GRU": tf.keras.layers.GRU}[s["cell"]]
    rnn = layer_type(s["units"], dropout = s["dropout"], recurrent_dropout = s["recurrent_dropout"])

    if s["bidirectional"]:
        rnn = tf.keras.layers.Bidirectional(rnn)

    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape = (SENTENCE_LEN,)),
        tf.keras.layers.Embedding(input_dim = VOCAB_SIZE, output_dim = s["embedding"], mask_zero = True),
        rnn,
        tf.keras.layers.Dense(len(LABELS), activation = "softmax"),
    ])

    optimizer_type = {
        "adam": tf.keras.optimizers.Adam,
        "rmsprop": tf.keras.optimizers.RMSprop,
    }[s["optimizer"]]

    model.compile(
        loss = "sparse_categorical_crossentropy",
        optimizer = optimizer_type(learning_rate = s["learning_rate"]),
        metrics = ["accuracy"],
    )

    return model

def train_model(s, x, y):
    """ Train a model. Early stopping goes back to the epoch with the lowest validation loss. """
    tf.keras.backend.clear_session()
    model = build_models(s)
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor = "val_loss", patience = 2, restore_best_weights = True)
    start = time.time()
    history = model.fit(x, y, validation_data = (x_val, y_val), epochs = MAX_EPOCHS, batch_size = BATCH_SIZE, callbacks = [early_stopping], verbose = 0).history
    seconds = time.time() - start
    predictions = predict_labels(model, x_val)
    best_epoch = int(np.argmin(history["val_loss"])) + 1

    results = {
        **overall_scores(val["label"], predictions),
        "val loss": min(history["val_loss"]),
        "training accuracy": history["accuracy"][best_epoch - 1],
        "best epoch": best_epoch,
        "seconds per epoch": seconds / len(history["loss"]),
        "seconds": seconds
    }

    return model, history, results, predictions

def run_experiment(s):
    """ Train with the settings s on the small training data, or load the result if it already exists. """
    name = "_".join(str(value) for value in s.values()) + f"_n{N_ABSTRACTS}"
    file = RUNS / f"{name}.json"
    if not file.exists():
        _, history, results, _ = train_model(s, x_small, y_small)
        file.write_text(json.dumps({"settings": s, "history": history, "results": results}))

    return json.loads(file.read_text())

all_results = {}

def compare(step, title, options, best):
    """ Test the options (change to the best settings so far), plot them and rerun the new best settings. """
    heading(f"{step}. {title}")
    histories, rows = {}, []
    for label, change in options.items():
        s = {**best, **change}
        run = run_experiment(s)
        histories[label] = run["history"]
        rows.append({"option": label, **run["results"]})
        all_results[json.dumps(s)] = {"step": step, "option": label, **s, **run["results"]}
        print(f"{label:28s} macro F1 {run["results"]["macro F1"]:.4f} ({run["results"]["seconds"]:.0f} s)", flush = True)

    table = pd.DataFrame(rows)
    print("\n" + table.round(4).to_string(index = False))
    plot_histories(histories, f"q2_1_{step.replace(" ", "_").lower()}")
    winner = table.loc[table["macro F1"].idxmax(), "option"]
    print(f"Kept for the next step: {winner}")

    return {**best, **options[winner]}

#-------------------------------------------
# 3. Experiments: one hyperparameter at a time
#-------------------------------------------
best = START

best = compare("Step 1", "LSTM or GRU, one or two directions", {
    "LSTM": {"cell": "LSTM", "bidirectional": False},
    "GRU": {"cell": "GRU", "bidirectional": False},
    "LSTM (bidirectional)": {"cell": "LSTM", "bidirectional": False},
    "GRU (bidirectional)": {"cell": "GRU", "bidirectional": False},
    "Biderectional LSTM": {"cell": "LSTM", "bidirectional": True},
    "Biderectional GRU": {"cell": "GRU", "bidirectional": True},
}, best)

best = compare("Step 2", "number of units", {
    f"{units} units": {"units": units} for units in [32, 64, 128]
}, best)

best = compare("Step 3", "embedding size", {
    f"Embedding {size}": {"embedding": size} for size in [50, 100, 200]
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

seeds = [run_experiment({**best, "seed": seed})["results"]["macro F1"] for seed in [SEED, 1, 2]]
print("Macro F1:", np.round(seeds, 4))
print(f"Mean {np.mean(seeds):.4f}, difference between highest and lowest {max(seeds) - min(seeds):.4f}")

experiments = pd.DataFrame(all_results.values()).sort_values("macro F1", ascending = False)
experiments.to_csv(RESULTS / "q2_1_experiments.csv", index = False)
print(f"\nAll {len(experiments)} settings took {experiments["seconds"].sum() / 60:.0f} minutes to train. ")

# All experiments in one figure, in order thet were run
ordered = pd.DataFrame(all_results.values()).iloc[::-1]
fig, ax = plt.subplots(figsize = (8, 6))
ax.plot(ordered["macro F1"], ordered["step"] + ": " + ordered["option"], "o")
ax.set_xlabel("Macro F1 (validation)")
ax.grid(axis = "x", alpha = 0.4)
save_figure("q2_1_all_experiments")

#-------------------------------------------
# 5. The final sentence-level RNN
#-------------------------------------------
heading("5. The final sentence-level RNN")

print("Settings:", best)
model, history, results, predictions = train_model(best, x_train, y_train)
model.summary()
model.save(MODELS / "q2_1_sentence_rnn.keras")
(RESULTS / "q2_1_final.json").write_text(json.dumps({"settings": best, "history": history, "results": results}))
plot_histories({"Final RNN": history}, "q2_1_final_model")

table = val[["abstract_id", "sentence_id", "label"]].copy()
table["sentence_rnn"] = predictions
table.to_csv(RESULTS / "q2_1_predictions.csv", index = False)

print("\n" + pd.DataFrame([results]).round(4).T.to_string(header = False, float_format = "{:,.4f}".format))
print("\n" + class_scores(val["label"], predictions).round(3).to_string())

#-------------------------------------------
# 6. Comparison with the baseline (from q1_2)
#-------------------------------------------
heading("6. Comparison with the baseline (from q1_2)")

baselines = pd.read_csv(RESULTS / "q1_2_predictions.csv")
everyone = {name: baselines[name] for name in ["position", "words", "combined"]}
everyone["sentence RNN"] = predictions
print(pd.DataFrame({name: overall_scores(val["label"], p) for name, p in everyone.items()}).T.round(4))

f1 = pd.DataFrame({name: class_scores(val["label"], p)["F1"] for name, p in everyone.items()})
print("\nF1 per class")
print(f1.round(3))
ax = f1.plot.bar(figsize = (9, 3.8), rot = 0, width = 0.8, color = ["tab:orange", "tab:blue", "tab:green", "tab:red"])
ax.set_ylabel("F1 (validation)")
ax.set_ylim(0, 1)
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q2_1_f1_per_class")