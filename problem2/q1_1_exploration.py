""" Problem 2: Question 1.1. Data Exploration. """

from common import (LABELS, COLORS, SEED, load_split, save_figure, start_log, heading)

from collections import Counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

SPLIT_COLORS = {"training": "tab:gray", "validation": "tab:cyan"}
start_log("q1_1")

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
    per_abstract = df.groupby("abstract_id")["sentence_id"].agg(["count", "min", "max"])
    gaps = per_abstract["max"] - per_abstract["min"] + 1 != per_abstract["count"]

    rows.append({
        "split": name,
        "sentences": len(df),
        "abstracts": df["abstract_id"].nunique(),
        "missing_values": int(df.isna().sum().sum()),
        "labels": df["label"].nunique(),
        "repeated_positions": int(df.duplicated(["abstract_id", "sentence_id"]).sum()),
        "abstract_not_starting_at_0": int((per_abstract["min"] != 0).sum()),
        "abstract_with_gaps": int(gaps.sum()),
    })

print(pd.DataFrame(rows).set_index("split").T)

shared_ids = set(train["abstract_id"]) & set(val["abstract_id"])
print(f"\nAbstracts in both training and validation: {len(shared_ids)}")

#-------------------------------------------
# 2. Label distribution
#-------------------------------------------
heading("2. Label distribution")

counts = pd.DataFrame({name: df["label"].value_counts().reindex(LABELS) for name, df in splits.items()})
shares = counts / counts.sum()
print(counts, "\n")
print((shares * 100).round(1))

ax = (shares * 100).plot.bar(figsize = (7, 3.5), rot = 0, color = list(SPLIT_COLORS.values()))
ax.set_xlabel("")
ax.set_ylabel("Share of sentences (%)")
ax.set_title("Label distribution")
save_figure("q1_1_label_distribution")

majority = shares["training"].idxmax()
print(f"Always predicting \"{majority}\" gives {shares.loc[majority, 'validation']:.1%} validation accuracy.")

#-------------------------------------------
# 3. Length of sentences and abstracts
#-------------------------------------------
heading("3. Length of sentences and abstracts")

for df in splits.values():
    df["n_tokens"] = df["text"].str.split().str.len()

quantiles = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
print ("Tokens per sentence")
print(pd.DataFrame({name: df["n_tokens"].quantile(quantiles) for name, df in splits.items()}))

abstract_lengths = {name: df.groupby("abstract_id").size() for name, df in splits.items()}
print("\nSentences per abstract")
print(pd.DataFrame({name: s.quantile(quantiles) for name, s in abstract_lengths.items()}))

print("\nTokens per sentence by label (training)")
print(train.groupby("label")["n_tokens"].describe(percentiles = [0.5, 0.95]).loc[LABELS].round(1))

fig, axes = plt.subplots(1, 2, figsize = (11, 3.8))
for name, df in splits.items():
    axes[0].hist(df["n_tokens"].clip(upper = 100), bins = np.arange(0, 102, 2), density = True, histtype = "step", linewidth = 1.8, color = SPLIT_COLORS[name], label = name)
    axes[1].hist(abstract_lengths[name], bins = np.arange(0.5, 32.5), density = True, histtype = "step", linewidth = 1.8, color = SPLIT_COLORS[name], label = name)
# Capping the plotted tail makes the main sentence-length distribution easier to compare.
axes[0].set_xlabel("Tokens per sentence (longer than 100 shown as 100)")
axes[1].set_xlabel("Sentences per abstract")
for ax in axes: 
    ax.set_ylabel("Density")
    ax.legend()
save_figure("q1_1_length")

# candidates for the sequence length in q2_1
for length in [20, 30, 40, 50, 60, 80, 100]:
    share = (train["n_tokens"] <= length).mean()
    print(f"Sequence length {length:3d}: {share:.1%} of the training sentences are not cut.")
    
#-------------------------------------------
# 4. How does the label depend on the position?
#-------------------------------------------
heading("4. how does the label depend on the position?")

for df in splits.values():
    last_id = df.groupby("abstract_id")["sentence_id"].transform("max")
    df["relative_position"] = df["sentence_id"] / last_id.clip(lower = 1)

MAX_POSITION = 15
absolute = pd.crosstab(train["sentence_id"].clip(upper = MAX_POSITION), train["label"], normalize = "index")[LABELS]
bins = np.minimum((train["relative_position"] * 10).astype(int), 9)
relative = pd.crosstab(bins, train["label"], normalize = "index")[LABELS]

fig, axes = plt.subplots(1, 2, figsize = (12, 4), sharey = True)
for ax, table in zip(axes, [absolute, relative]):
    (table * 100).plot.bar(stacked = True, width = 0.9, rot = 0, ax = ax, legend = False, color = [COLORS[label] for label in LABELS])
axes[0].set_xlabel(f"Absolute position ({MAX_POSITION} = {MAX_POSITION} or later)")
axes[0].set_ylabel("Share of sentences (%)")
axes[1].set_xlabel(f"Relative position (0 = first tenth, 9 = last tenth)")
axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
save_figure("q1_1_label_by_position")

print("Label shares by relative position (%)")
print((relative * 100).round(1))

# The order of the labels, which label follows which?
next_label = train.groupby("abstract_id")["label"].shift(-1).fillna("(end)")
transition = pd.crosstab(train["label"], next_label, normalize = "index")
print("Label of the next sentence (columns), given the label of this sentence (rows), in %")
print((transition.loc[LABELS, LABELS + ["(end)"]] * 100).round(1))

first = train.groupby("abstract_id")["label"].first().value_counts(normalize=True)
last = train.groupby("abstract_id")["label"].last().value_counts(normalize=True)
print("\nLabel of the first and the last sentence of an abstract (%)")
print((pd.DataFrame({"first": first, "last": last}).reindex(LABELS).fillna(0) * 100).round(1))

#-------------------------------------------
# 5. Which preprocessing has already been applied? 
#-------------------------------------------
heading("5. Which preprocessing has already been applied?")

text = train["text"]
checks = {
    "contains a digit (0-9)": text.str.contains(r"[0-9]"),
    "contains @": text.str.contains("@", regex = False),
    "contains an upper-case letter": text.str.contains(r"[A-Z]"),
    "contains a non-ASCII character": ~text.map(str.isascii),
    "space before the final full stop": text.str.endswith(" ."),
    "no space before the final full stop": text.str.contains(r"[^ ]\.$"),
    "space after an opening bracket": text.str.contains(r"\( ", regex = True),
    "no space after an opening bracket": text.str.contains(r"\([^ ]", regex = True),
    "does not end with . ? or !": ~text.str.contains(r"[.?!]$"),
    "starts with a lower-case letter": text.str.contains(r"^[a-z]"),
    "fewer than 3 tokens": train["n_tokens"] < 3,
}
print((pd.Series({name: 100 * check.mean() for name, check in checks.items()}).round(2).to_string()))
print("(% of the training sentences)")

# what does @ stand for? 
at_tokens = Counter(token for sentence in text for token in sentence.split() if "@" in token)
print("Most frequent tokens containing @:", at_tokens.most_common(20))

print("\nVery short 'sentences':")
print(train.loc[train["n_tokens"] < 3, "text"].value_counts().head(10).to_string())

print("\nSentences that start with a lower-case letter:")
for sentence in text[checks["starts with a lower-case letter"]].sample(5, random_state = SEED):
    print(" -", sentence[:140])

# WARNING: the default settings of the tools change this text once more
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer

example = "Pain fell by @ % ( p < @ ) in @ patients ."
print("Text              :", example.split())

keras_default = tf.keras.layers.TextVectorization()
keras_default.adapt([example])
print("Keras default     :", [str(w) for w in keras_default.get_vocabulary()[2:]])

keras_split = tf.keras.layers.TextVectorization(standardize = "lower", split = "whitespace")
keras_split.adapt([example])
print("Keras 'lower'     :", [str(w) for w in keras_split.get_vocabulary()[2:]])

sklearn_default = TfidfVectorizer().fit([example])
print("sklearn default   :", list(sklearn_default.get_feature_names_out()))

sklearn_split = TfidfVectorizer(token_pattern=r"\S+").fit([example])
print(r"sklearn \S+       :", list(sklearn_split.get_feature_names_out()))

#-------------------------------------------
# 6. Vocabulary 
#-------------------------------------------
heading("6. Vocabulary")

train_words = Counter(token for sentence in train["text"].str.lower() for token in sentence.split())
val_words = Counter(token for sentence in val["text"].str.lower() for token in sentence.split())
ranked = [word for word, count in train_words.most_common()]
once = sum(count == 1 for count in train_words.values())
print(f"Different words in the training data: {len(ranked):,} " f"({once / len(ranked):.1%} occur only once)")

rows = []
for size in [1000, 2000, 5000, 10000, 20000, 30000, len(ranked)]:
    vocabulary = set(ranked[:size])
    row = {"vocabulary_size": size}
    for name, words in [("training", train_words), ("validation", val_words)]:
        known = sum(count for word, count in words.items() if word in vocabulary)
        row[f"{name} unknown words (%)"] = 100 * (1 - known / sum(words.values()))
    rows.append(row)
print(pd.DataFrame(rows).round(2).to_string(index = False))

#-------------------------------------------
# 7. Sentences that appear verbatim in both training and validation 
#-------------------------------------------
heading("7. Sentences that appear verbatim in both training and validation")

in_train = val["text"].isin(set(train["text"]))
print(f"Validation sentences that also appear in the training data: {in_train.sum()} "
      f"of {len(val)} ({in_train.mean():.2%})")
print(f"Abstracts affected: {val.loc[in_train, 'abstract_id'].nunique()} "
      f"of {val['abstract_id'].nunique()}")

print("\nThe most frequent ones:")
print(val.loc[in_train, "text"].value_counts().head(10).to_string())

print("\nShare of the validation sentences of each label that are in the training data (%):")
print((in_train.groupby(val["label"]).mean().reindex(LABELS) * 100).round(2).to_string())

print("\nTheir length in tokens:")
print(val.loc[in_train, "n_tokens"].describe().round(1).to_string())

# Does the same sentence always have the same label? Look up the most frequent training label
shared = train[train["text"].isin(set(val["text"]))]
lookup = shared.groupby("text")["label"].agg(lambda labels: labels.value_counts().index[0])
found = val[in_train]
correct = found["text"].map(lookup) == found["label"]
print(f"Copying the training label is right for {correct.mean():.1%} of these sentences.")

n_labels = shared.groupby("text")["label"].nunique()
print(f"{(n_labels > 1).sum()} of these {len(n_labels)} sentences have more than one label "
      f"in the training data, e.g.:")
examples = n_labels[n_labels > 1].index[:5]
print(pd.crosstab(shared.loc[shared["text"].isin(examples), "text"], shared["label"]).to_string())