""" Problem 2: Question 3.1. My own 2026 test set. """


from tools import (DATA, LABELS, RESULTS, SEED, heading, load_split, matrix_per_abstract, random_f1, save_figure)
from preprocess_2026 import add_labels, keep_sections, make_sentences, preprocess, split_sentences, tokenize, undo_tokenize

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

#-------------------------------------------
# (i) The medical area: mental health
#-------------------------------------------
heading("(i) The medical area: Mental health")

# The file has one row per section of an abstract
sections = pd.read_csv(DATA + "pubmed_rct_2026_sections.csv.gz", dtype = str, keep_default_na = False)
sections["section_no"] = sections["section_no"].astype(int)
sections = sections.sort_values(["pmid", "section_no"], kind = "stable")
print(f"The whole file: {sections['pmid'].nunique():,} abstracts, {len(sections):,} sections")

# An abstract is included if at least one of these is a MAJOR topic (a MeSH term)
AREA = [
    "Mental Health", "Mental Disorders", "Psychological Distress", "Stress, Psychological",
    "Depression", "Depression, Postpartum", "Depressive Disorder", "Depressive Disorder, Major", "Major Depressive Disorder",
    "Depressive Disorder, Treatment-Resistant", "Mood Disorders", "Bipolar Disorder",
    "Anxiety", "Anxiety Disorders", "Generalized Anxiety Disorder", "Panic Disorder", "Phobic Disorders", "Phobia, Social",
    "Stress Disorders, Post-Traumatic", "Stress Disorders, Traumatic", "Obsessive-Compulsive Disorder",
    "Schizophrenia", "Schizophrenia, Treatment-Resistant", "Psychotic Disorders",
    "Feeding and Eating Disorders", "Anorexia Nervosa", "Bulimia Nervosa", "Binge-Eating Disorder",
    "Suicide", "Suicidal Ideation", "Suicide Prevention", "Suicide, Attempted",
]

def in_area(terms):
    """ True if at least one of the topics is in my list. """
    return any(term in AREA for term in terms.split("; "))

area = sections[sections["mesh_major"].map(in_area)]
n_area = area["pmid"].nunique()
print(f"Mental health: {n_area:,} abstracts, {len(area):,} sections")

topics = area.drop_duplicates("pmid")["mesh_major"].str.split("; ").explode()
print("\nThe most frequent topics from my list (an abstract can have several)")
print(topics[topics.isin(AREA)].value_counts().head(12).to_string())

#-------------------------------------------
# (ii) How many abstracts?
#-------------------------------------------
heading("(ii) How many abstracts?")

# How much does macro F1 vary when the test set has n abstracts? Use the validation predictions of the best model
predictions = pd.read_csv(RESULTS + "q2_2_predictions.csv")
matrices = matrix_per_abstract(predictions, "context: before + after")

rng = np.random.default_rng(SEED)
rows = []
for n in [250, 500, 1000, 1500, 2000]:
    low, high = np.percentile(random_f1(matrices, n, rng), [2.5, 97.5])
    rows.append({"abstracts": n, "95% interval +/-": (high - low) / 2})
print(pd.DataFrame(rows).round(4).to_string(index = False))
print("I use all suitable abstracts in the area, because predictions are fast and more abstracts give a more precise result.")

#-------------------------------------------
# (iii) From headings to labels
#-------------------------------------------
heading("(iii) From headings to labels")

# The rules are in preprocess_2026.py
area = add_labels(area)
counts = area["label"].value_counts().reindex(LABELS + ["outside", "unclear"])
print(pd.DataFrame({"sections": counts, "share (%)": (counts / len(area) * 100).round(1)}).to_string())
print(f"\nDifferent headings in the area: {area['heading'].nunique()}")

mapped = area[area["label"].isin(LABELS)]
print(f"Sections with one of the five labels: {len(mapped):,} of {len(area):,} ({len(mapped) / len(area):.1%})")

for group in ["outside", "unclear"]:
    print(f"\nThe most frequent headings in '{group}':")
    print(area.loc[area["label"] == group, "heading"].value_counts().head(12).to_string())

# All headings and their labels, for the appendix
table = area.groupby(["label", "heading"]).size().rename("sections").reset_index()
table = table.sort_values(["label", "sections"], ascending = [True, False])
table.to_csv(RESULTS + "q3_1_headings.csv", index = False)

# Check my labels against the categories from the National Library of Medicine (NLM), where they have given one
nlm = mapped[mapped["nlm_category"].str.lower().isin(LABELS)]
agree = nlm["nlm_category"].str.lower() == nlm["label"]
print(f"\nNLM has a category for {len(nlm):,} of my mapped sections. It agrees with my label for {agree.mean():.1%}.")
print("The most frequent disagreements (heading, my label, NLM):")
print(nlm[~agree].groupby(["heading", "label", "nlm_category"]).size().sort_values(ascending = False).head(8).to_string())

# Leave out the whole abstract if one of its headings is unclear
kept = keep_sections(area)
n_unclear = area.loc[area["label"] == "unclear", "pmid"].nunique()
print(f"\nAbstracts left out because of an unclear section: {n_unclear} of {n_area:,} ({n_unclear / n_area:.1%})")
print(f"Final share of the sections that is kept: {len(kept):,} of {len(area):,} ({len(kept) / len(area):.1%})")

#-------------------------------------------
# (iv) Sentences in the format of the training data
#-------------------------------------------
heading("(iv) Sentences in the format of the training data")

# Test 1: undo the spaces in the validation data, and see if tokenize() gives the original sentences back
val = load_split("validation")
val["raw"] = val["text"].map(undo_tokenize)
print(f"Test on the validation data: {(val['raw'].map(tokenize) == val['text']).mean():.1%} of the sentences get exactly the same tokens")

# Test 2: put the sentences of each section together, and see if split_sentences() splits them in the right places
def sentence_ends(sentences):
    """ Where the sentences end, counted in letters. The last sentence is left out, because its end is always right. """
    lengths = [len(sentence.replace(" ", "")) for sentence in sentences]
    return set(np.cumsum(lengths)[:-1])

new_section = val["label"] != val.groupby("abstract_id")["label"].shift()
correct, found, expected = 0, 0, 0
for number, sentences in val["raw"].groupby(new_section.cumsum()):
    truth = sentence_ends(sentences)
    guess = sentence_ends(split_sentences(" ".join(sentences)))
    correct += len(truth & guess)
    found += len(guess)
    expected += len(truth)
print(f"Sentence splitting: {correct / found:.1%} of my splits are correct, and {correct / expected:.1%} of the true splits are found")

# Build and save the test set
test_2026 = make_sentences(kept)
test_2026.to_csv(DATA + "pubmed_2026_test.csv", index = False)
print(f"\nMy 2026 test set: {test_2026['abstract_id'].nunique():,} abstracts, {len(test_2026):,} sentences")

example = kept[kept["pmid"] == kept["pmid"].iloc[0]].iloc[1]
print(f"\nExample, abstract {example['pmid']}, {example['heading']}")
print("Before:", example["text"][:220])
print("After :", " || ".join(preprocess(example["text"]))[:220])

#-------------------------------------------
# (v) Does it look like the training data?
#-------------------------------------------
heading("(v) Does it look like the training data?")

data = {"training": load_split("train"), "2026": test_2026}

def describe(df):
    """ The most important numbers from Question 1.1. """
    text = df["text"]
    tokens = text.str.split().str.len()
    first = df.groupby("abstract_id")["label"].first()
    last = df.groupby("abstract_id")["label"].last()
    return {
        "sentences per abstract, median": df.groupby("abstract_id").size().median(),
        "tokens per sentence, median": tokens.median(),
        "tokens per sentence, 95%": tokens.quantile(0.95),
        "sentences with a digit (%)": text.str.contains(r"[0-9]").mean() * 100,
        "sentences with @ (%)": text.str.contains("@").mean() * 100,
        "sentences with non-ASCII (%)": (~text.map(str.isascii)).mean() * 100,
        "ends with a space and a full stop (%)": text.str.endswith(" .").mean() * 100,
        "fewer than 3 tokens (%)": (tokens < 3).mean() * 100,
        "first sentence is background or objective (%)": first.isin(["background", "objective"]).mean() * 100,
        "last sentence is conclusions (%)": (last == "conclusions").mean() * 100,
    }

print(pd.DataFrame({name: describe(df) for name, df in data.items()}).round(1).to_string())

shares = pd.DataFrame({name: df["label"].value_counts(normalize = True).reindex(LABELS) * 100 for name, df in data.items()})
print("\nLabel distribution (%)")
print(shares.round(1).to_string())

# The order of the sections in each abstract, for example background > methods > results
starts = test_2026[test_2026["label"] != test_2026.groupby("abstract_id")["label"].shift()]
order = starts.groupby("abstract_id")["label"].agg(" > ".join)
print("\nThe most frequent orders of labels in 2026")
print((order.value_counts(normalize = True).head(6) * 100).round(1).to_string())

print("\nThe shortest sentences (possible splitting errors)")
short = test_2026[test_2026["text"].str.split().str.len() < 3]
print(short["text"].value_counts().head(8).to_string())

fig, axes = plt.subplots(1, 2, figsize = (12, 3.8))
colors = ["tab:gray", "tab:red"]
shares.plot.bar(ax = axes[0], rot = 0, color = colors)
axes[0].set_xlabel("")
axes[0].set_ylabel("Share of sentences (%)")
for (name, df), color in zip(data.items(), colors):
    axes[1].hist(df.groupby("abstract_id").size(), bins = np.arange(0.5, 40.5), density = True, histtype = "step",
                 linewidth = 1.8, color = color, label = name)
axes[1].set_xlabel("Sentences per abstract")
axes[1].set_ylabel("Density")
axes[1].legend()
save_figure("q3_1_comparison")