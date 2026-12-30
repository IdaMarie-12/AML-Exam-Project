""" Problem 2: Helper functions. """

import os
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

from scipy.sparse import hstack
from sklearn import svm, tree
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

#-------------------------------------------
# 1. Settings
#-------------------------------------------
LABELS = ["background", "objective", "methods", "results", "conclusions"]
SEED = 42

# Folders (All scripts are run from the folder "AML Exam Project")
DATA = "data/"
FIGURES = "problem2/figures/"
RESULTS = "problem2/results/"
MODELS = "problem2/models/"
for folder in [FIGURES, RESULTS, MODELS]:
    os.makedirs(folder, exist_ok = True)

# The six models of problem 2, and their colours in the figures
COLORS = {
    "position": "#3674C5",
    "words": "#E58A2B",
    "combined": "#D94F52",
    "sentence RNN": "#D6B32D",
    "context: before": "#25A5A5",
    "context: before + after": "#9460C8",
}
STEP4_HIGHLIGHT_COLOR = "#369653"
NAMES = list(COLORS)

# Make room for wide tables in the terminal 
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 90)

#-------------------------------------------
# 2. Load data and add positions
#-------------------------------------------
def load_split(split):
    """ Load one split as a table with one row per sentence. "test" is only used in Question 3.2. """
    files = {"train": "train.jsonl", "validation": "dev.jsonl", "test": "test.jsonl"}
    df = pd.read_json(DATA + "pubmed-rct20k/" + files[split], lines = True, convert_dates = False,
                      dtype = {"abstract_id": str, "text": str, "label": str})

    # Keep the sentences of each abstract together and in the right order
    return df.sort_values(["abstract_id", "sentence_id"], kind = "stable").reset_index(drop = True)

MAX_POSITION = 15

def add_position(df):
    """ Add three position features. They only use the order of the sentences in each abstract. """
    df = df.copy()
    groups = df.groupby("abstract_id", sort = False)
    number = groups.cumcount()                           # 0 = the first sentence
    last = groups["text"].transform("size") - 1          # the number of the last sentence

    df["position"] = number.clip(upper = MAX_POSITION)
    df["from_end"] = (last - number).clip(upper = MAX_POSITION)
    df["relative"] = number / last.clip(lower = 1)       # 0 = first, 1 = last
    return df

#-------------------------------------------
# 3. Performance measures
#-------------------------------------------
def overall_scores(y, y_hat):
    """ Macro F1 (used to choose the models), accuracy, macro precision and macro recall. """
    return {
        "macro F1": f1_score(y, y_hat, labels = LABELS, average = "macro"),
        "accuracy": accuracy_score(y, y_hat),
        "macro precision": precision_score(y, y_hat, labels = LABELS, average = "macro", zero_division = 0),
        "macro recall": recall_score(y, y_hat, labels = LABELS, average = "macro", zero_division = 0),
    }

def class_scores(y, y_hat):
    """ Precision, recall and F1 for each label. """
    return pd.DataFrame({
        "precision": precision_score(y, y_hat, labels = LABELS, average = None, zero_division = 0),
        "recall": recall_score(y, y_hat, labels = LABELS, average = None, zero_division = 0),
        "F1": f1_score(y, y_hat, labels = LABELS, average = None, zero_division = 0),
        "sentences": [(y == label).sum() for label in LABELS],
    }, index = LABELS)

def compare_models(y, predictions):
    """ Overall scores, one row for each model in the table predictions. """
    return pd.DataFrame({name: overall_scores(y, predictions[name]) for name in predictions}).T

def f1_per_class(y, predictions):
    """ F1 for each label, one column for each model in the table predictions. """
    return pd.DataFrame({name: class_scores(y, predictions[name])["F1"] for name in predictions})

#-------------------------------------------
# 4. How uncertain is a macro F1 score? (bootstrap)
#-------------------------------------------
def matrix_per_abstract(df, name):
    """ One confusion matrix for each abstract. Their sum is the confusion matrix of all the sentences. """
    matrices = []
    for abstract_id, part in df.groupby("abstract_id", sort = False):
        matrices.append(confusion_matrix(part["label"], part[name], labels = LABELS))
    return np.array(matrices)

def f1_from_matrix(matrix):
    """ Macro F1 of a confusion matrix. For each label, F1 = 2 * correct / (true + predicted). """
    return np.mean(2 * np.diag(matrix) / (matrix.sum(axis = 0) + matrix.sum(axis = 1)))

def random_f1(matrices, n_abstracts, rng):
    """ Draw abstracts at random with replacement and calculate macro F1. Repeat 1,000 times. """
    scores = []
    for i in range(1000):
        chosen = rng.integers(0, len(matrices), n_abstracts)
        scores.append(f1_from_matrix(matrices[chosen].sum(axis = 0)))
    return np.array(scores)

#-------------------------------------------
# 5. The three baselines (the settings were chosen in Question 1.2)
#-------------------------------------------
POSITION_FEATURES = ["position", "from_end", "relative"]
MAX_LEAF_NODES = 100
TOKENS = r"\S+"                  # split at spaces only, so @ and punctuation are kept
NGRAMS = 2                       # single words and pairs of words
C = 0.3

def make_tfidf(tokens = TOKENS, ngrams = NGRAMS):
    """ Turns sentences into weighted word counts. Words that only occur in one sentence are left out. """
    return TfidfVectorizer(token_pattern = tokens, ngram_range = (1, ngrams), min_df = 2, sublinear_tf = True)

def one_hot_positions(df, features = ["position", "from_end"]):
    """ One column with 0 or 1 for each position, because the effect of the position is not linear. """
    columns = [tf.keras.utils.to_categorical(df[feature], MAX_POSITION + 1) for feature in features]
    return np.hstack(columns)

def fit_baselines(train):
    """ Train the three final baselines. """
    train = add_position(train)
    y_train = train["label"]

    # (i) Position only: a decision tree
    position_model = tree.DecisionTreeClassifier(max_leaf_nodes = MAX_LEAF_NODES, random_state = SEED)
    position_model.fit(train[POSITION_FEATURES], y_train)

    # (ii) Words only: a linear SVM
    tfidf = make_tfidf()
    X_words = tfidf.fit_transform(train["text"])
    words_model = svm.LinearSVC(C = C, random_state = SEED)
    words_model.fit(X_words, y_train)

    # (iii) Combined: a linear SVM on the words and the positions
    X_both = hstack([X_words, one_hot_positions(train)]).tocsr()
    combined_model = svm.LinearSVC(C = C, random_state = SEED)
    combined_model.fit(X_both, y_train)

    return {"tfidf": tfidf, "position": position_model, "words": words_model, "combined": combined_model}

def save_baselines(baselines):
    """ Save the fitted baselines and the word vectorizer needed for later predictions. """
    joblib.dump(baselines["position"], MODELS + "q1_2_position.joblib")
    joblib.dump({"tfidf": baselines["tfidf"], "model": baselines["words"]}, MODELS + "q1_2_words.joblib")
    joblib.dump(baselines["combined"], MODELS + "q1_2_combined.joblib")

def load_baselines(train):
    """ Load saved baselines, or train and save them if they are missing. """
    position_file = MODELS + "q1_2_position.joblib"
    words_file = MODELS + "q1_2_words.joblib"
    combined_file = MODELS + "q1_2_combined.joblib"

    if all(os.path.exists(path) for path in [position_file, words_file, combined_file]):
        words = joblib.load(words_file)
        return {
            "tfidf": words["tfidf"],
            "position": joblib.load(position_file),
            "words": words["model"],
            "combined": joblib.load(combined_file),
        }

    baselines = fit_baselines(train)
    save_baselines(baselines)
    return baselines

def predict_baselines(baselines, df):
    """ The predictions of the three baselines, one row for each sentence in df. """
    df = add_position(df)
    X_words = baselines["tfidf"].transform(df["text"])
    X_both = hstack([X_words, one_hot_positions(df)]).tocsr()
    return pd.DataFrame({
        "position": baselines["position"].predict(df[POSITION_FEATURES]),
        "words": baselines["words"].predict(X_words),
        "combined": baselines["combined"].predict(X_both),
    }, index = df.index)

#-------------------------------------------
# 6. Functions for all RNN models
#-------------------------------------------
VOCAB_SIZE = 20000
SENTENCE_LEN = 60

def make_encoder(train_text):
    """
    Turns sentences into word numbers. The vocabulary is built from the training data only.
        0 = padding
        1 = unknown word
    """
    encoder = tf.keras.layers.TextVectorization(max_tokens = VOCAB_SIZE, standardize = "lower", split = "whitespace", output_sequence_length = SENTENCE_LEN)
    encoder.adapt(np.array(train_text, dtype = object))
    return encoder

def save_vocabulary(encoder):
    with open(MODELS + "q2_1_vocabulary.txt", "w", encoding = "utf-8") as file:
        file.write("\n".join(encoder.get_vocabulary()[2:]))

def to_numbers(encoder, text):
    """ All sentences as one array with the shape (number of sentences, SENTENCE_LEN). """
    return encoder(np.array(text, dtype = object)).numpy()

def label_numbers(labels):
    """ background = 0, objective = 1, methods = 2, results = 3, conclusions = 4. """
    return np.array([LABELS.index(label) for label in labels])

def fit_model(model, x_train, y_train, x_val, y_val, batch_size):
    """ Train until the validation loss has not improved for 2 epochs. Keep the weights from the best epoch. """
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor = "val_loss", patience = 2, restore_best_weights = True)
    start = time.time()
    history = model.fit(x_train, y_train, validation_data = (x_val, y_val), epochs = 15, batch_size = batch_size,
                        callbacks = [early_stopping], verbose = 0)
    return history.history, time.time() - start

def predict_labels(model, x):
    """ The label with the highest probability for each sentence. """
    probabilities = model.predict(x, batch_size = 512, verbose = 0)
    return np.array(LABELS)[probabilities.argmax(axis = 1)]

#-------------------------------------------
# 7. The context model from Question 2.2
#-------------------------------------------
VECTOR_SIZE = 64                 # the output of the bidirectional LSTM in Question 2.1 (2 x 32 units)
UNITS = 64

def sentence_vectors(sentence_rnn, x):
    """ The output of the RNN from Question 2.1 just before its last layer: one vector for each sentence. """
    vector_model = tf.keras.Model(inputs = sentence_rnn.inputs, outputs = sentence_rnn.layers[-2].output)
    return vector_model.predict(x, batch_size = 512, verbose = 0)

def neighbours(df, vectors, before, after):
    """
    The input of the context model: the vector of each sentence and the vectors of its neighbours.
    The closest neighbour is always last. A neighbour that does not exist is a vector of zeros.
    """
    abstract = df["abstract_id"].to_numpy()
    x_before = np.zeros((len(df), before, VECTOR_SIZE), dtype = "float32")
    x_after = np.zeros((len(df), after, VECTOR_SIZE), dtype = "float32")

    # The neighbour k rows away is only used if it belongs to the same abstract
    for k in range(1, before + 1):
        same = abstract[k:] == abstract[:-k]
        x_before[k:, before - k][same] = vectors[:-k][same]
    for k in range(1, after + 1):
        same = abstract[k:] == abstract[:-k]
        x_after[:-k, after - k][same] = vectors[k:][same]

    inputs = {"sentence": vectors}
    if before > 0:
        inputs["before"] = x_before
    if after > 0:
        inputs["after"] = x_after
    return inputs

def build_context_model(before, after, seed):
    """
    One LSTM reads the sentences before, and another LSTM reads the sentences after.
    Their outputs are put together with the vector of the sentence itself.
    """
    tf.keras.utils.set_random_seed(seed)
    sentence = tf.keras.Input(shape = (VECTOR_SIZE,), name = "sentence")
    inputs, parts = [sentence], [sentence]

    for name, length in [("before", before), ("after", after)]:
        if length > 0:
            group = tf.keras.Input(shape = (length, VECTOR_SIZE), name = name)
            x = tf.keras.layers.Masking()(group)         # skip the neighbours that do not exist
            x = tf.keras.layers.LSTM(UNITS)(x)
            inputs.append(group)
            parts.append(x)

    x = tf.keras.layers.Concatenate()(parts) if len(parts) > 1 else sentence
    x = tf.keras.layers.Dense(UNITS, activation = "relu")(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation = "softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(loss = "sparse_categorical_crossentropy", optimizer = "adam", metrics = ["accuracy"])
    return model

#-------------------------------------------
# 8. The six final models (used in Question 2.3 and 3.2)
#-------------------------------------------
BEFORE = 4                       # chosen in Question 2.2
AFTER = 4

def load_models(train):
    """ Load the saved baselines and RNNs. """
    models = load_baselines(train)
    models["encoder"] = make_encoder(train["text"])
    models["sentence RNN"] = tf.keras.models.load_model(MODELS + "q2_1_sentence_rnn.keras")
    models["context: before"] = tf.keras.models.load_model(MODELS + "q2_2_context_before.keras")
    models["context: before + after"] = tf.keras.models.load_model(MODELS + "q2_2_context_both.keras")
    return models

def predict_all(models, df):
    """ The predictions of all six models, one row for each sentence in df. """
    predictions = predict_baselines(models, df)
    x = to_numbers(models["encoder"], df["text"])
    vectors = sentence_vectors(models["sentence RNN"], x)
    predictions["sentence RNN"] = predict_labels(models["sentence RNN"], x)
    predictions["context: before"] = predict_labels(models["context: before"], neighbours(df, vectors, BEFORE, 0))
    predictions["context: before + after"] = predict_labels(models["context: before + after"], neighbours(df, vectors, BEFORE, AFTER))
    return predictions

#-------------------------------------------
# 9. Headings and figures
#-------------------------------------------
def heading(text):
    """ Print a heading, so the output is easy to navigate. """
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)

def save_figure(name):
    """ Save the current figure in the folder figures. """
    plt.tight_layout()
    plt.savefig(FIGURES + name + ".png", dpi = 200)
    plt.close()
    print(f"[figure saved: figures/{name}.png]")

def plot_histories(histories, name, color_overrides = None):
    """ Loss and accuracy per epoch: training dashed, validation solid. """
    fig, axes = plt.subplots(1, 2, figsize = (12, 4))
    longest = max(len(h["loss"]) for h in histories.values())
    for i, (label, h) in enumerate(histories.items()):
        color = color_overrides.get(i, f"C{i}") if color_overrides else f"C{i}"
        epochs = range(1, len(h["loss"]) + 1)
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            ax.plot(epochs, h[metric], "--", color = color, alpha = 0.6)
            ax.plot(epochs, h["val_" + metric], "-o", markersize = 3, color = color, label = label)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(metric.capitalize())
            ax.set_xticks(range(1, longest + 1))
    axes[0].set_title("Dashed = training, solid = validation")
    axes[1].legend(loc = "center left", bbox_to_anchor = (1, 0.5))
    save_figure(name)

def plot_f1_per_class(f1, name):
    """ Bar chart of the F1 score for each label and model. """
    ax = f1.plot.bar(figsize = (6 + 0.8 * len(f1.columns), 4), rot = 0, width = 0.85, color = [COLORS[model] for model in f1.columns])
    ax.set_ylabel("F1 (validation)")
    ax.set_ylim(0, 1)
    ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
    save_figure(name)

def draw_table(ax, table, cmap, low, high, decimals, white_above):
    """ Draw a table with coloured cells. """
    image = ax.imshow(table, cmap = cmap, vmin = low, vmax = high, aspect = "auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            text = f"{value:.{decimals}f}"
            if float(text) == 0:
                text = text.replace("-", "")             # write 0.00 and not -0.00
            ax.text(j, i, text, ha = "center", va = "center", color = "white" if abs(value) > white_above else "black")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    return image