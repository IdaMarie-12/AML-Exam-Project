""" Problem 2: Question 1.1. Data Exploration. """

from tools import LABELS, SEED, heading, load_split, save_figure

from collections import Counter

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

SPLIT_COLORS = {"training": "tab:gray", "validation": "tab:cyan"}
LABEL_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

# Load the data
train = load_split("train")
val = load_split("validation")
splits = {"training": train, "validation": val}

heading("Data")
print("Training:", train.shape)
print("Validation:", val.shape)
print(train.head(12))

#-------------------------------------------
# 1. Is the data complete and consistent?
#-------------------------------------------
heading("1. Is the data complete and consistent?")

rows = []
for name, df in splits.items():
    # If no sentence is missing, the numbers in an abstract go from 0 to (number of sentences - 1)
    numbers = df.groupby("abstract_id")["sentence_id"].agg(["count", "min", "max"])
    gaps = numbers["max"] - numbers["min"] + 1 != numbers["count"]
    rows.append({
        "split": name,
        "sentences": len(df),
        "abstracts": df["abstract_id"].nunique(),
        "missing_values": df.isna().sum().sum(),
        "labels": df["label"].nunique(),
        "repeated_positions": df.duplicated(["abstract_id", "sentence_id"]).sum(),
        "abstract_not_starting_at_0": (numbers["min"] != 0).sum(),
        "abstract_with_gaps": gaps.sum(),
    })
print(pd.DataFrame(rows).set_index("split").T)

shared_ids = set(train["abstract_id"]) & set(val["abstract_id"])
print(f"\nAbstracts in both training and validation: {len(shared_ids)}")

#-------------------------------------------
# 2. Label distribution
#-------------------------------------------
heading("2. Label distribution")

counts = pd.DataFrame({name: df["label"].value_counts().reindex(LABELS) for name, df in splits.items()})
shares = counts / counts.sum() * 100
print(counts, "\n")
print(shares.round(1))

ax = shares.plot.bar(figsize = (7, 3.5), rot = 0, color = list(SPLIT_COLORS.values()))
ax.set_xlabel("")
ax.set_ylabel("Share of sentences (%)")
ax.set_title("Label distribution")
save_figure("q1_1_label_distribution")

# The simplest possible model: always predict the largest class
largest = shares["training"].idxmax()
print(f"Always predicting \"{largest}\" gives {shares.loc[largest, 'validation']:.1f}% validation accuracy.")

#-------------------------------------------
# 3. Length of sentences and abstracts
#-------------------------------------------
heading("3. Length of sentences and abstracts")

abstract_lengths = {}
for name, df in splits.items():
    df["n_tokens"] = df["text"].str.split().str.len()
    abstract_lengths[name] = df.groupby("abstract_id").size()

quantiles = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
print("Tokens per sentence")
print(pd.DataFrame({name: df["n_tokens"].quantile(quantiles) for name, df in splits.items()}))

print("\nSentences per abstract")
print(pd.DataFrame({name: lengths.quantile(quantiles) for name, lengths in abstract_lengths.items()}))

print("\nTokens per sentence by label (training)")
print(train.groupby("label")["n_tokens"].describe(percentiles = [0.5, 0.95]).loc[LABELS].round(1))

fig, axes = plt.subplots(1, 2, figsize = (11, 3.8))
for name, df in splits.items():
    style = {"density": True, "histtype": "step", "linewidth": 1.8, "color": SPLIT_COLORS[name], "label": name}
    axes[0].hist(df["n_tokens"].clip(upper = 100), bins = np.arange(0, 102, 2), **style)
    axes[1].hist(abstract_lengths[name], bins = np.arange(0.5, 32.5), **style)
axes[0].set_xlabel("Tokens per sentence (longer than 100 shown as 100)")
axes[1].set_xlabel("Sentences per abstract")
for ax in axes:
    ax.set_ylabel("Density")
    ax.legend()
save_figure("q1_1_length")

# Candidates for the sequence length in Question 2.1
for length in [20, 30, 40, 50, 60, 80, 100]:
    share = (train["n_tokens"] <= length).mean()
    print(f"Sequence length {length:3d}: {share:.1%} of the training sentences are not cut.")

#-------------------------------------------
# 4. How does the label depend on the position?
#-------------------------------------------
heading("4. how does the label depend on the position?")

# Absolute position: 0, 1, 2, ... Relative position: 0 = the first tenth of the abstract, 9 = the last tenth
MAX_POSITION = 15
last_id = train.groupby("abstract_id")["sentence_id"].transform("max")
absolute_position = train["sentence_id"].clip(upper = MAX_POSITION)
relative_position = train["sentence_id"] / last_id.clip(lower = 1)
relative_position = (relative_position * 10).astype(int).clip(upper = 9).rename("relative_position")

# The share of each label at each position
absolute = pd.crosstab(absolute_position, train["label"], normalize = "index")[LABELS] * 100
relative = pd.crosstab(relative_position, train["label"], normalize = "index")[LABELS] * 100

fig, axes = plt.subplots(1, 2, figsize = (12, 4), sharey = True)
absolute.plot.bar(ax = axes[0], stacked = True, width = 0.9, rot = 0, legend = False, color = LABEL_COLORS)
relative.plot.bar(ax = axes[1], stacked = True, width = 0.9, rot = 0, legend = False, color = LABEL_COLORS)
axes[0].set_xlabel(f"Absolute position ({MAX_POSITION} = {MAX_POSITION} or later)")
axes[0].set_ylabel("Share of sentences (%)")
axes[1].set_xlabel("Relative position (0 = first tenth, 9 = last tenth)")
axes[1].legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q1_1_label_by_position")

print("Label shares by relative position (%)")
print(relative.round(1))

# The order of the labels: which label follows which?
next_label = train.groupby("abstract_id")["label"].shift(-1).fillna("(end)")
transition = pd.crosstab(train["label"], next_label, normalize = "index") * 100
print("Label of the next sentence (columns), given the label of this sentence (rows), in %")
print(transition.loc[LABELS, LABELS + ["(end)"]].round(1))

first = train.groupby("abstract_id")["label"].first().value_counts(normalize = True) * 100
last = train.groupby("abstract_id")["label"].last().value_counts(normalize = True) * 100
print("\nLabel of the first and the last sentence of an abstract (%)")
print(pd.DataFrame({"first": first, "last": last}).reindex(LABELS).fillna(0).round(1))

#-------------------------------------------
# 5. Which preprocessing has already been applied?
#-------------------------------------------
heading("5. Which preprocessing has already been applied?")

# In these search patterns, ^ is the start and $ is the end of the sentence
text = train["text"]
checks = {
    "contains a digit (0-9)": text.str.contains(r"[0-9]"),
    "contains @": text.str.contains("@"),
    "contains an upper-case letter": text.str.contains(r"[A-Z]"),
    "contains a non-ASCII character": ~text.map(str.isascii),
    "space before the final full stop": text.str.endswith(" ."),
    "no space before the final full stop": text.str.contains(r"[^ ]\.$"),
    "space after an opening bracket": text.str.contains(r"\( "),
    "no space after an opening bracket": text.str.contains(r"\([^ ]"),
    "does not end with . ? or !": ~text.str.contains(r"[.?!]$"),
    "starts with a lower-case letter": text.str.contains(r"^[a-z]"),
    "fewer than 3 tokens": train["n_tokens"] < 3,
}
for name, check in checks.items():
    print(f"{name:37s} {check.mean() * 100:6.2f}")
print("(% of the training sentences)")

# What does @ stand for?
at_tokens = Counter()
for sentence in text:
    at_tokens.update(token for token in sentence.split() if "@" in token)
print("Most frequent tokens containing @:", at_tokens.most_common(20))

print("\nVery short 'sentences':")
print(text[checks["fewer than 3 tokens"]].value_counts().head(10).to_string())

print("\nSentences that start with a lower-case letter:")
for sentence in text[checks["starts with a lower-case letter"]].sample(5, random_state = SEED):
    print(" -", sentence[:140])

# WARNING: the default settings of the tools change this text once more
example = "Pain fell by @ % ( p < @ ) in @ patients ."
print("Text              :", example.split())

keras_default = tf.keras.layers.TextVectorization()
keras_default.adapt([example])
print("Keras default     :", [str(word) for word in keras_default.get_vocabulary()[2:]])

keras_split = tf.keras.layers.TextVectorization(standardize = "lower", split = "whitespace")
keras_split.adapt([example])
print("Keras 'lower'     :", [str(word) for word in keras_split.get_vocabulary()[2:]])

sklearn_default = TfidfVectorizer().fit([example])
print("sklearn default   :", list(sklearn_default.get_feature_names_out()))

sklearn_split = TfidfVectorizer(token_pattern = r"\S+").fit([example])
print(r"sklearn \S+       :", list(sklearn_split.get_feature_names_out()))

#-------------------------------------------
# 6. Vocabulary
#-------------------------------------------
heading("6. Vocabulary")

def count_words(sentences):
    """ How many times each word occurs. """
    words = Counter()
    for sentence in sentences:
        words.update(sentence.lower().split())
    return words

train_words = count_words(train["text"])
val_words = count_words(val["text"])
ranked = [word for word, count in train_words.most_common()]
once = [word for word, count in train_words.items() if count == 1]
print(f"Different words in the training data: {len(ranked):,} ({len(once) / len(ranked):.1%} occur only once)")

def unknown_share(words, vocabulary):
    """ The share of all words in a text that are not in the vocabulary (%). """
    known = sum(count for word, count in words.items() if word in vocabulary)
    return 100 * (1 - known / sum(words.values()))

# Candidates for the vocabulary size in Question 2.1
rows = []
for size in [1000, 2000, 5000, 10000, 20000, 30000, len(ranked)]:
    vocabulary = set(ranked[:size])
    rows.append({
        "vocabulary_size": size,
        "training unknown words (%)": unknown_share(train_words, vocabulary),
        "validation unknown words (%)": unknown_share(val_words, vocabulary),
    })
print(pd.DataFrame(rows).round(2).to_string(index = False))

#-------------------------------------------
# 7. Sentences that appear verbatim in both training and validation
#-------------------------------------------
heading("7. Sentences that appear verbatim in both training and validation")

in_train = val["text"].isin(set(train["text"]))
found = val[in_train]
print(f"Validation sentences that also appear in the training data: {len(found)} of {len(val)} ({in_train.mean():.2%})")
print(f"Abstracts affected: {found['abstract_id'].nunique()} of {val['abstract_id'].nunique()}")

print("\nThe most frequent ones:")
print(found["text"].value_counts().head(10).to_string())

print("\nShare of the validation sentences of each label that are in the training data (%):")
print((in_train.groupby(val["label"]).mean().reindex(LABELS) * 100).round(2).to_string())

print("\nTheir length in tokens:")
print(found["n_tokens"].describe().round(1).to_string())

# Does the same sentence always have the same label? Look up its most frequent training label
shared = train[train["text"].isin(set(val["text"]))]
lookup = shared.groupby("text")["label"].agg(lambda labels: labels.value_counts().index[0])
correct = found["text"].map(lookup) == found["label"]
print(f"Copying the training label is right for {correct.mean():.1%} of these sentences.")

n_labels = shared.groupby("text")["label"].nunique()
several = n_labels[n_labels > 1]
print(f"{len(several)} of these {len(n_labels)} sentences have more than one label in the training data, e.g.:")
examples = shared[shared["text"].isin(several.index[:5])]
print(pd.crosstab(examples["text"], examples["label"]).to_string())