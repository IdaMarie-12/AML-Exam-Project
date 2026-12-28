""" Problem 2 - Functions for the context-level RNN model. """

from common import FOLDER, LABELS

import numpy as np
import tensorflow as tf

def load_sentence_encoder():
    """ The final sentence-level RNN model from question 2.1. without its last layer. """
    model = tf.keras.models.load_model(FOLDER / "models" / "q2_1_sentence_rnn.keras", compile = False)

    return tf.keras.Model(inputs = model.inputs, outputs = model.layers[-2].output)

def neighbours(df, vectors, before, after):
    """
    The model input is a sentence vector of each sentence and the vectors of its neighbours.
    Uses only the order of the rows within each abstract. A neighbour that does not exist is a vector of zeros.
    """
    groups = df.groupby("abstract_id", sort = False)
    number = groups.cumcount().to_numpy()
    n_left = groups["text"].transform("size").to_numpy() - 1 - number
    rows = np.arange(len(df))
    with_zeros = np.vstack([vectors, np.zeros((1, vectors.shape[1]), dtype = vectors.dtype)])
    missing = len(df)
    inputs = {"sentence": vectors}
    if before:
        index = [np.where(number >= k, rows - k, missing) for k in range(before, 0, -1)]
        inputs["before"] = with_zeros[np.stack(index, axis = 1)]
    if after:
        index = [np.where(n_left >= k, rows + k, missing) for k in range(after, 0, -1)]
        inputs["after"] = with_zeros[np.stack(index, axis = 1)]

    return inputs

def build_context_model(before, after, units, seed, size = 128):
    """ One LSTM reads the sentence before, another the sentence after. Their results are combined with the current sentence vector. """
    tf.keras.utils.set_random_seed(seed)
    sentence = tf.keras.Input(shape = (size,), name = "sentence")
    inputs, parts = [sentence], [sentence]

    for name, length in [("before", before), ("after", after)]:
        if length:
            group = tf.keras.Input(shape = (length, size), name = name)
            masked = tf.keras.layers.Masking()(group)
            parts.append(tf.keras.layers.LSTM(units, name = f"lstm_{name}")(masked))
            inputs.append(group)

    x = tf.keras.layers.Concatenate()(parts) if len(parts) > 1 else sentence
    x = tf.keras.layers.Dense(units, activation = "relu")(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation = "softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(loss = "sparse_categorical_crossentropy", optimizer = "adam", metrics = ["accuracy"])

    return model
