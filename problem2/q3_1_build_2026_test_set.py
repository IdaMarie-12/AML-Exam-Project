""" Problem 2 Question 3.1. My own 2026 Test Set. """

from common import DATA, LABELS, RESULTS, SEED, heading, load_split, save_figure, start_log
from preprocess_2026 import preprocess, split_sentences, tokenize, undo_tokenize

import re

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

start_log("q3_1")

#-------------------------------------------
# (i) The medical area: Mental health
#-------------------------------------------
heading("(i) The medical area: Mental health")

sections = pd.read_csv(DATA / "pubmed_rct_2026_sections.csv.gz", dtype = str, keep_default_na = False)
sections["section_no"] = sections["section_no"].astype(int)
sections = sections.sort_values(["pmid", "section_no"], kind = "stable")
print(f"The whole file: {sections["pmid"].nunique():,} abstracts, {len(sections):,} sections")

# An abstract is included if at least one of these is a MAJOR topic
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
topics = sections.drop_duplicates("pmid").set_index("pmid")["mesh_major"].str.split("; ")
in_area = topics.map(lambda terms: any(term in AREA for term in terms))
area = sections[sections["pmid"].isin(in_area[in_area].index)].copy()
n_area = area["pmid"].nunique()
print(f"Mental health: {n_area:,} abstracts, {len(area):,} sections")

counts = topics[in_area].explode()
print("\nThe most frequent topics from my list (an abstract can have several)")
print(counts[counts.isin(AREA)].value_counts().head(12).to_string())

#-------------------------------------------
# (ii) How many abstracts?
#-------------------------------------------
heading("(ii) How many abstracts?")

predictions = pd.read_csv(RESULTS / "q2_2_predictions.csv")
number = pd.factorize(predictions["abstract_id"])[0]
true = predictions["label"].map(LABELS.index).to_numpy()
predicted = predictions["context: before + after"].map(LABELS.index).to_numpy()
matrices = np.zeros((number.max() + 1, 5, 5))
np.add.at(matrices, (number, true, predicted), 1)

rng = np.random.default_rng(SEED)
rows = []
for n in [250, 500, 1000, 1500, 2000]:
    scores = []
    for _ in range(1000):
        m = matrices[rng.integers(0, len(matrices), n)].sum(axis = 0)
        scores.append(np.mean(2 * np.diag(m) / (m.sum(axis = 0) + m.sum(axis = 1))))
    low, high = np.percentile(scores, [2.5, 97.5])
    rows.append({"abstracts": n, "95% interval +/-": (high - low) / 2})
print(pd.DataFrame(rows).round(4).to_string(index = False))
print("I use all suitable abstracts in the area, because predictions are fast and more abstracts give a more precise result.")

#-------------------------------------------
# (iii) From headings to labels
#-------------------------------------------
heading("(iii) From headings to labels")

MAPPING = {
    "background": r"BACKGROUND|INTRODUCTION|IMPORTANCE|CONTEXT|RATIONALE|KNOWN|ETHNOPHARMACOLOGICAL",
    "objective": r"OBJECTIVE|\bAIMS?\b|PURPOSE|GOAL|HYPOTHES|QUESTION",
    "methods": r"METHOD|DESIGN|SETTING|PARTICIPANT|PATIENTS|SUBJECTS|INTERVENTION|MEASURE|PROCEDURE|ANALYSIS",
    "results": r"RESULT|FINDING",
    "conclusions": r"CONCLUSION|DISCUSSION|INTERPRETATION|IMPLICATION|LIMITATION|RELEVANCE|SIGNIFICANCE",
}

OUTSIDE = r"REGIST|CLINICAL ?TRIAL|TRIAL NUMBER|FUNDING|ETHIC|KEYWORD|PLAIN LANGUAGE|CONTRIBUTION|LEVEL OF EVIDENCE|REPORTING|PROTOCOL"

def map_heading(name):
    """ One of the five labels, "outside", or "unclear" if the heading fits no label or more than one. """
    if re.search(OUTSIDE, name):
        return "outside"
    labels = [label for label, words in MAPPING.items() if re.search(words, name)]

    return labels[0] if len(labels) == 1 else "unclear"

area["heading"] = area["label_raw"].str.upper().str.replace(r"\s+", " ", regex = True).str.strip(" :.")
area["label"] = area["heading"].map(map_heading)

shares = area["label"].value_counts().reindex(LABELS + ["outside", "unclear"])
print(pd.DataFrame({"sections": shares, "share (%)": (shares / len(area) * 100).round(1)}).to_string())
print(f"\nDifferent headings in the area: {area['heading'].nunique()}")

mapped = area["label"].isin(LABELS)
print(f"Sections with one of the five labels: {mapped.sum():,} of {len(area):,} ({mapped.mean():.1%})")

for group in ["outside", "unclear"]:
    print(f"\nThe most frequent headings in '{group}':")
    print(area.loc[area["label"] == group, "heading"].value_counts().head(12).to_string())

table = area.groupby(["label", "heading"]).size().rename("sections").reset_index()
table.sort_values(["label", "sections"], ascending = [True, False]).to_csv(RESULTS / "q3_1_headings.csv", index = False)

# Check the mapping against NLMs own categories, where NLM has given one
nlm = area[mapped & area["nlm_category"].str.lower().isin(LABELS)]
agree = nlm["nlm_category"].str.lower() == nlm["label"]
print(f"\nNLM has a category for {len(nlm):,} of my mapped sections. It agrees with my label for {agree.mean():.1%}.")
print("The most frequent disagreements (heading, my label, NLM):")
print(nlm[~agree].groupby(["heading", "label", "nlm_category"]).size().sort_values(ascending = False).head(8).to_string())

# Remove unclear
unclear = area.loc[area["label"] == "unclear", "pmid"].unique()
kept = area[mapped & ~area["pmid"].isin(unclear)].copy()
print(f"\nAbstracts left out because of an unclear section: {len(unclear)} of {n_area:,} ({len(unclear) / n_area:.1%})")
print(f"Final share of the sections that is kept: {len(kept):,} of {len(area):,} ({len(kept) / len(area):.1%})")

#-------------------------------------------
# (iv) Sentences in the format of the training data
#-------------------------------------------
heading("(iv) Sentences in the format of the training data")

# Test the functions on the original validation data, where the correct is known
val = load_split("validation")
raw = val["text"].map(undo_tokenize)
print(f"Test on the validation data: {(raw.map(tokenize) == val['text']).mean():.1%} of the sentences get exactly the same tokens")
block = (val["label"] != val.groupby("abstract_id")["label"].shift()).cumsum()
correct = found = expected = 0
for _, sentences in raw.groupby(block):
    def ends(parts):      # where the sentences end, counted in letters, without the last end
        return set(np.cumsum([len(part.replace(" ", "")) for part in parts])[:-1])
    truth, guess = ends(sentences), ends(split_sentences(" ".join(sentences)))
    correct, found, expected = correct + len(truth & guess), found + len(guess), expected + len(truth)
print(f"Sentence splitting: {correct / found:.1%} of my splits are correct, and {correct / expected:.1%} of the true splits are found")

rows = []
for pmid, label, text in zip(kept["pmid"], kept["label"], kept["text"]):
    rows += [{"abstract_id": pmid, "label": label, "text": sentence} for sentence in preprocess(text)]
test_2026 = pd.DataFrame(rows)
test_2026["sentence_id"] = test_2026.groupby("abstract_id").cumcount()
test_2026.to_csv(DATA / "pubmed_2026_test.csv", index = False)
print(f"\nMy 2026 test set: {test_2026['abstract_id'].nunique():,} abstracts, {len(test_2026):,} sentences")

example = kept[kept["pmid"] == kept["pmid"].iloc[0]].iloc[1]
print(f"\nExample, abstract {example['pmid']}, {example['heading']}")
print("Before:", example["text"][:220])
print("After :", " || ".join(preprocess(example["text"]))[:220])

#-------------------------------------------
# (v) Does it look like the training data?
#-------------------------------------------
heading("(v) Does it look like the training data?")

train = load_split("train")
data = {"training": train, "2026": test_2026}
rows = {}
for name, df in data.items():
    tokens, per_abstract = df["text"].str.split().str.len(), df.groupby("abstract_id").size()
    first, last = df.groupby("abstract_id")["label"].first(), df.groupby("abstract_id")["label"].last()
    rows[name] = {
        "sentences per abstract, median": per_abstract.median(), "tokens per sentence, median": tokens.median(),
        "tokens per sentence, 95%": tokens.quantile(0.95), "sentences with a digit (%)": df["text"].str.contains(r"[0-9]").mean() * 100,
        "sentences with @ (%)": df["text"].str.contains("@").mean() * 100,
        "sentences with non-ASCII (%)": (~df["text"].map(str.isascii)).mean() * 100,
        "ends with a space and a full stop (%)": df["text"].str.endswith(" .").mean() * 100,
        "fewer than 3 tokens (%)": (tokens < 3).mean() * 100,
        "first sentence is background or objective (%)": first.isin(["background", "objective"]).mean() * 100,
        "last sentence is conclusions (%)": (last == "conclusions").mean() * 100,
    }
print(pd.DataFrame(rows).round(1).to_string())

shares = pd.DataFrame({name: df["label"].value_counts(normalize = True).reindex(LABELS) * 100 for name, df in data.items()})
print("\nLabel distribution (%)")
print(shares.round(1).to_string())
print("\nThe most frequent orders of labels in 2026")
order = test_2026[test_2026["label"] != test_2026.groupby("abstract_id")["label"].shift()].groupby("abstract_id")["label"].agg(" > ".join)
print((order.value_counts(normalize = True).head(6) * 100).round(1).to_string())
print("\nThe shortest sentences (possible splitting errors)")
short = test_2026[test_2026["text"].str.split().str.len() < 3]
print(short["text"].value_counts().head(8).to_string())

fig, axes = plt.subplots(1, 2, figsize = (12, 3.8))
shares.plot.bar(ax = axes[0], rot = 0, color = ["tab:gray", "tab:red"])
axes[0].set_xlabel("")
axes[0].set_ylabel("Share of sentences (%)")
for (name, df), color in zip(data.items(), ["tab:gray", "tab:red"]):
    axes[1].hist(df.groupby("abstract_id").size(), bins = np.arange(0.5, 40.5), density = True, histtype = "step", linewidth = 1.8, color = color, label = name)
axes[1].set_xlabel("Sentences per abstract")
axes[1].set_ylabel("Density")
axes[1].legend()
save_figure("q3_1_comparison")