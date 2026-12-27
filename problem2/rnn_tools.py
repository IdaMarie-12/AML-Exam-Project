""" Problem 2 - functions shared by the RNN models in question 2.1. and 2.2. """

from common import FOLDER, LABELS, save_figure

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

VOCAB_SIZE = 20000
SENTENCE_LEN = 60
VOCAB_FILE = FOLDER / "models" / "q2_1_vocabulary.txt"

def make_vectorizer(train_text = None):
    """ 
    Turn sentences into word numbers:
        0 = padding
        1 = unknown word
    """
    settings = dict(max_tokens = VOCAB_SIZE, standardize = "lower", split = "whitespace", output_sequence_length = SENTENCE_LEN)
    if train_text is not None:
        vectorizer = tf.keras.layers.TextVectorization(**settings)
        vectorizer.adapt(np.array(train_text, dtype = object))
        words = [str(word) for word in vectorizer.get_vocabulary()[2:]]
        VOCAB_FILE.parent.mkdir(exist_ok = True)
        VOCAB_FILE.write_text("\n".join(words), encoding = "utf-8")
    
    words = VOCAB_FILE.read_text(encoding = "utf-8").split("\n")
    return tf.keras.layers.TextVectorization(**settings, vocabulary = words)

def to_numbers(vectorizer, texts):
    """ All sentences as one array with the shape (number of sentences, SENTENCE_LEN). """
    return vectorizer(np.array(texts, dtype = object)).numpy()

def label_numbers(labels):
    """
    bacground = 0
    objective = 1
    methods = 2
    results = 3
    conclusions = 4
    """
    return labels.map({label: i for i, label in enumerate(LABELS)}).to_numpy()

def predict_labels(model, x):
    """ The label with the highest probability for each sentence. """
    probabilities = model.predict(x, batch_size = 512, verbose = 0)
    return np.array(LABELS)[probabilities.argmax(axis = 1)]

def plot_histories(histories, name):
    """ Loss and accuracy per epoch: training dashed, validation solid. """
    fig, axes = plt.subplots(1, 2, figsize = (12, 4))
    for i, (label, h) in enumerate(histories.items()):
        epochs = range(1, len(h["loss"]) + 1)
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            ax.plot(epochs, h[metric], "--", color = f"C{i}", alpha = 0.6)
            ax.plot(epochs, h[f"val_{metric}"], "-o", markersize = 3, color = f"C{i}", label = label)
    for ax, metric in zip(axes, ["Loss", "Accuracy"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.xaxis.get_major_locator().set_params(integer = True)
    axes[0].set_title("Dashed = training, solid = validation")
    axes[1].legend(loc = "center left", bbox_to_anchor = (1, 0.5))
    save_figure(name)