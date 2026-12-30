""" Problem 2: Question 3.2. The generalization gap. """

from tools import (COLORS, DATA, NAMES, RESULTS, SEED, class_scores, compare_models, draw_table, f1_from_matrix, f1_per_class, heading, load_models, load_split, matrix_per_abstract, overall_scores, predict_all, random_f1, save_figure)
from preprocess_2026 import add_labels, keep_sections, make_sentences

from collections import Counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score

BEST = "context: before + after"

#-------------------------------------------
# 1. The test sets
#-------------------------------------------
heading("1. The test sets")

train = load_split("train")
test = load_split("test")        # the original test set. This is the only script that uses it
mine = pd.read_csv(DATA + "pubmed_2026_test.csv", dtype = {"abstract_id": str}, keep_default_na = False)

sections = pd.read_csv(DATA + "pubmed_rct_2026_sections.csv.gz", dtype = str, keep_default_na = False)
sections["section_no"] = sections["section_no"].astype(int)
sections = sections.sort_values(["pmid", "section_no"], kind = "stable")
sections = add_labels(sections)

# Check that the rules still give exactly the test set that was saved in Question 3.1
again = make_sentences(keep_sections(sections[sections["pmid"].isin(mine["abstract_id"])]))
same = again[["abstract_id", "label", "text"]].equals(mine[["abstract_id", "label", "text"]])
print("The rules give the same 2026 test set as in Question 3.1:", same)

# 2026 abstracts from other medical areas: no word about mental health in the topics, keywords or title
MENTAL = r"mental|depress|anxi|psych|schizo|bipolar|suicid|stress disorder|eating disorder|anorexia nervosa|bulimia|phobi|obsessive"
abstracts = sections.drop_duplicates("pmid")
words = (abstracts["mesh_all"] + "; " + abstracts["keywords"] + "; " + abstracts["title"]).str.lower()
candidates = abstracts.loc[~words.str.contains(MENTAL), "pmid"].sample(3000, random_state = SEED)
other = make_sentences(keep_sections(sections[sections["pmid"].isin(candidates)]))
chosen = other["abstract_id"].drop_duplicates().sample(2500, random_state = SEED)
other = other[other["abstract_id"].isin(chosen)].reset_index(drop = True)

# Mental health in the original test set. It has no topics, so an abstract counts as mental health if at least two of its sentences contain one of these words
MENTAL_WORDS = r"\bdepressi|\banxiety|schizophren|bipolar disorder|psychiatr|psychotherap|mental health|posttraumatic stress|suicid"
mentions = test["text"].str.lower().str.contains(MENTAL_WORDS)
test["mental"] = mentions.groupby(test["abstract_id"]).transform("sum") >= 2

sets = {"original test": test, "2026 mental health": mine, "2026 other areas": other}
for name, df in sets.items():
    print(f"{name:20s} {df['abstract_id'].nunique():6,} abstracts {len(df):7,} sentences")
print(f"Mental health in the original test set: {test.loc[test['mental'], 'abstract_id'].nunique()} abstracts")

# Add the predictions of the six models as columns
models = load_models(train)
for name, df in sets.items():
    df[NAMES] = predict_all(models, df)

#-------------------------------------------
# 2. The same measures as in Question 1.2 on both test sets
#-------------------------------------------
heading("2. All models on both test sets")

val = pd.read_csv(RESULTS + "q2_2_predictions.csv")
scores_val = compare_models(val["label"], val[NAMES])
scores_old = compare_models(test["label"], test[NAMES])
scores_new = compare_models(mine["label"], mine[NAMES])

scores = pd.DataFrame({
    "validation": scores_val["macro F1"],
    "original test": scores_old["macro F1"],
    "2026": scores_new["macro F1"],
    "difference": scores_new["macro F1"] - scores_old["macro F1"],
})
# 95% interval for the difference: draw new abstracts from both test sets 1,000 times
for name in NAMES:
    old, new = matrix_per_abstract(test, name), matrix_per_abstract(mine, name)
    random_old = random_f1(old, len(old), np.random.default_rng(1))
    random_new = random_f1(new, len(new), np.random.default_rng(2))
    scores.loc[name, ["95% low", "95% high"]] = np.percentile(random_new - random_old, [2.5, 97.5])
scores["accuracy, original"] = scores_old["accuracy"]
scores["accuracy, 2026"] = scores_new["accuracy"]
for measure in ["macro precision", "macro recall"]:
    scores[measure + ", original"] = scores_old[measure]
    scores[measure + ", 2026"] = scores_new[measure]
scores = scores.rename_axis("model")
scores.to_csv(RESULTS + "q3_2_scores.csv")
print("Macro F1, accuracy, macro precision and macro recall. The 95% interval is for the difference in macro F1")
print(scores.round(3).to_string())

f1_old = f1_per_class(test["label"], test[NAMES])
f1_new = f1_per_class(mine["label"], mine[NAMES])
f1_difference = f1_new - f1_old
print("\nF1 per class, original test set\n" + f1_old.round(3).to_string())
print("\nF1 per class, 2026\n" + f1_new.round(3).to_string())
print("\nDifference in F1 per class\n" + f1_difference.round(3).to_string())
f1_difference.to_csv(RESULTS + "q3_2_difference_per_class.csv")

for name, df in [("original test", test), ("2026", mine)]:
    print(f"\nPrecision, recall and F1 of the context model, {name}")
    print(class_scores(df["label"], df[BEST]).round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize = (13, 4.3))
axes[0].axhline(0, color = "#858585", linewidth = 1)
for position, name in enumerate(scores.index):
    low, high = scores.loc[name, ["95% low", "95% high"]]
    difference = scores.loc[name, "difference"]
    color = COLORS[name]
    axes[0].vlines(position, low, high, color = color)
    axes[0].hlines([low, high], position - 0.06, position + 0.06, color = color)
    axes[0].plot(position, difference, "o", color = color)
axes[0].set_xticks(range(len(scores)), scores.index)
axes[0].tick_params(axis = "x", rotation = 25)
axes[0].set_xlabel("")
axes[0].set_ylabel("Macro F1 difference (2026 - original test)")
draw_table(axes[1], f1_difference.T, "RdBu", low = -0.15, high = 0.15, decimals = 3, white_above = 0.09)
axes[1].set_title("Difference in F1 per class (2026 - original test)")
save_figure("q3_2_gap")

#-------------------------------------------
# 3. Cause 1: vocabulary drift
#-------------------------------------------
heading("3. Vocabulary drift")

vocabulary = set(models["encoder"].get_vocabulary())     # the 20,000 words that the RNN knows
train_words = set()                                      # all words in the training data
for text in train["text"]:
    train_words.update(text.lower().split())

def new_word_share(text, known):
    """ The share of the words in a text that are not in the set known. """
    words = text.lower().split()
    return np.mean([word not in known for word in words])

rows = []
for name, df in sets.items():
    df["unknown"] = [new_word_share(text, vocabulary) for text in df["text"]]
    all_text = " ".join(df["text"])
    rows.append({
        "test set": name,
        "unknown to the RNN (%)": new_word_share(all_text, vocabulary) * 100,
        "never in the training data (%)": new_word_share(all_text, train_words) * 100,
    })
print(pd.DataFrame(rows).round(2).to_string(index = False))

print("\nThe most frequent words in 2026 that never occur in the training data (number of abstracts)")
for name, df in [("mental health", mine), ("other areas", other)]:
    counts = Counter()
    for abstract_id, text in df.groupby("abstract_id")["text"]:
        words = set(" ".join(text).lower().split())      # a set, so each word counts once per abstract
        counts.update(sorted(words - train_words))
    print(f"{name:14s}", ", ".join(f"{word} ({n})" for word, n in counts.most_common(25)))

# If unknown words cause the gap, sentences WITHOUT unknown words should have no gap
print(f"\nAccuracy of the {BEST} model, by the share of unknown words in the sentence")
rows = []
for group, low, high in [("none", -1, 0), ("0-5%", 0, 0.05), ("5-10%", 0.05, 0.10), ("over 10%", 0.10, 1)]:
    row = {"unknown words": group}
    for name, df in [("original test", test), ("2026", mine)]:
        part = df[(df["unknown"] > low) & (df["unknown"] <= high)]
        row[f"share, {name} (%)"] = len(part) / len(df) * 100
        row[f"accuracy, {name} (%)"] = (part["label"] == part[BEST]).mean() * 100
    rows.append(row)
print(pd.DataFrame(rows).round(1).to_string(index = False))

#-------------------------------------------
# 4. Cause 2: structure and length
#-------------------------------------------
heading("4. Structure and length")

def sections_in(df):
    """ The set of labels that each abstract contains. """
    return df.groupby("abstract_id")["label"].agg(set)

columns = {}
for name, df in sets.items():
    found = sections_in(df)
    columns[name] = {
        "sentences per abstract, mean": df.groupby("abstract_id").size().mean(),
        "tokens per sentence, mean": df["text"].str.split().str.len().mean(),
        "has a background section (%)": found.map(lambda labels: "background" in labels).mean() * 100,
        "has an objective section (%)": found.map(lambda labels: "objective" in labels).mean() * 100,
        "macro F1, position only": overall_scores(df["label"], df["position"])["macro F1"],
    }
print(pd.DataFrame(columns).round(3).to_string())
print("The position model only sees the structure, so its score shows how much the structure has changed.")

print(f"\nMacro F1 of the {BEST} model, by the length of the abstract (sentences)")
rows = []
for low, high in [(1, 9), (10, 12), (13, 15), (16, 100)]:
    row = {"sentences": f"{low}-{high}"}
    for name, df in [("original test", test), ("2026", mine)]:
        length = df.groupby("abstract_id")["label"].transform("size")
        part = df[(length >= low) & (length <= high)]
        row[f"abstracts, {name}"] = part["abstract_id"].nunique()
        row[f"macro F1, {name}"] = overall_scores(part["label"], part[BEST])["macro F1"]
    rows.append(row)
print(pd.DataFrame(rows).round(3).to_string(index = False))

#-------------------------------------------
# 5. Cause 3: time or medical area?
#-------------------------------------------
heading("5. Time or medical area?")

groups = [
    ("before 2017", "other areas", test[~test["mental"]]),
    ("before 2017", "mental health", test[test["mental"]]),
    ("2026", "other areas", other),
    ("2026", "mental health", mine),
]

rows, classes = [], {}
for time, area, df in groups:
    row = {"time": time, "area": area, "abstracts": df["abstract_id"].nunique()}
    for name in ["words", "combined", "sentence RNN", BEST]:
        matrices = matrix_per_abstract(df, name)
        low, high = np.percentile(random_f1(matrices, len(matrices), np.random.default_rng(SEED)), [2.5, 97.5])
        row[name] = f1_from_matrix(matrices.sum(axis = 0))
        row["+/- " + name] = (high - low) / 2
    rows.append(row)
    classes[f"{area}, {time}"] = class_scores(df["label"], df[BEST])["F1"]

areas = pd.DataFrame(rows)
areas.to_csv(RESULTS + "q3_2_time_and_area.csv", index = False)
print("Macro F1 with the 95% uncertainty")
print(areas.round(3).to_string(index = False))
print(f"\nF1 per class of the {BEST} model")
print(pd.DataFrame(classes).round(3).to_string())

# One line for each area and model. The points are moved a little to the side, so they do not cover each other
fig, ax = plt.subplots(figsize = (8, 4))
lines = [("other areas", BEST, "#858585", "-o", -0.02), ("other areas", "words", "#858585", "--s", 0.0),
         ("mental health", BEST, "#D94F52", "-o", 0.02), ("mental health", "words", "#D94F52", "--s", 0.04)]
for area, name, color, style, move in lines:
    part = areas[areas["area"] == area]
    ax.errorbar([0 + move, 1 + move], part[name], yerr = part["+/- " + name], fmt = style, color = color, capsize = 3,
                label = f"{area}, {name}")
ax.set_xticks([0, 1], ["before 2017", "2026"])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel("Macro F1")
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q3_2_time_and_area")

#-------------------------------------------
# 6. Cause 4: noise from my label mapping
#-------------------------------------------
heading("6. Noise from the label mapping")

START = ["background", "objective"]

# (a) If the gap disappears when background and objective are one class, the border between them is the cause
def merged_f1(df, name):
    """ Macro F1 with four classes: background and objective are both called "start". """
    y = df["label"].replace(START, "start")
    y_hat = df[name].replace(START, "start")
    return f1_score(y, y_hat, average = "macro")

rows = []
for name in NAMES:
    old, new = merged_f1(test, name), merged_f1(mine, name)
    rows.append({"model": name, "original test": old, "2026": new, "difference": new - old,
                 "difference with five labels": scores.loc[name, "difference"]})
print("(a) Macro F1 when background and objective are one class")
print(pd.DataFrame(rows).round(3).to_string(index = False))

# (b) Aims that are written under a background heading, for example "we aimed to compare ..."
AIM = r"\b(?:we|this (?:study|trial|paper|work)|the (?:present|current) (?:study|trial))\b.*\b(?:aim|sought|investigat|evaluat|examin|assess|compar|test|explor|determin)|\b(?:aim|objective|purpose) of (?:this|the|our)"
print("\n(b) Background sentences that read like an aim")
for name, df in sets.items():
    background = df[df["label"] == "background"]
    aims = background["text"].str.lower().str.contains(AIM)
    as_objective = (background.loc[aims, BEST] == "objective").mean()
    print(f"{name:20s} {aims.mean():.1%} of the background sentences. The context model calls {as_objective:.1%} of these objective")

# (c) Abstracts with only standard headings, where my mapping needs no judgement
STANDARD = ["BACKGROUND", "OBJECTIVE", "OBJECTIVES", "METHOD", "METHODS", "RESULT", "RESULTS", "CONCLUSION", "CONCLUSIONS"]
names = sections["label_raw"].str.upper().str.strip(" :.")
special = sections[~names.isin(STANDARD) & ~names.str.contains("REGIST|FUNDING")]
has_special = mine["abstract_id"].isin(special["pmid"])

rows = []
for name, part in [("only standard headings", mine[~has_special]), ("other headings", mine[has_special])]:
    macro_f1 = compare_models(part["label"], part[NAMES])["macro F1"]
    rows.append({"headings": name, "abstracts": part["abstract_id"].nunique(), **macro_f1})
print("\n(c) Macro F1 in 2026 for abstracts with only standard headings, and for the others")
print(pd.DataFrame(rows).round(3).to_string(index = False))

# (d) Which abstracts have the errors? "Start" sentences are the background and objective sentences
def kind_of_abstract(labels):
    """ Which of the two start sections the abstract has. """
    if "background" in labels and "objective" in labels:
        return "both"
    if "background" in labels:
        return "only background"
    if "objective" in labels:
        return "only objective"
    return "none"

print(f"\n(d) Start sentences the {BEST} model gets right (%), by the sections of the abstract")
rows = []
for name, df in sets.items():
    kinds = sections_in(df).map(kind_of_abstract)        # one for each abstract
    kind = df["abstract_id"].map(kinds)                  # one for each sentence
    for group in ["only background", "only objective", "both"]:
        part = df[(kind == group) & df["label"].isin(START)]
        rows.append({"test set": name, "sections": group, "share of abstracts (%)": (kinds == group).mean() * 100,
                     "right (%)": (part["label"] == part[BEST]).mean() * 100})
    wrong = (df[BEST] == "objective") & (df["label"] != "objective")
    share = (kind[wrong] == "only background").mean()
    print(f"{name:20s} {share:.1%} of the wrong objective predictions are in abstracts without an objective section")
print(pd.DataFrame(rows).round(1).to_string(index = False))

# (e) Confusions between background and objective
print("\n(e) Confusions between background and objective, context model")
for name, df in [("original test", test), ("2026", mine)]:
    errors = df[df[BEST] != df["label"]]
    between = (errors["label"].isin(START) & errors[BEST].isin(START)).mean()
    objective = df[df["label"] == "objective"]
    as_background = (objective[BEST] == "background").mean()
    print(f"{name}: {between:.1%} of all errors, and {as_background:.1%} of the objective sentences are called background")

# Save the predictions, so every number can be checked later
columns = ["abstract_id", "sentence_id", "label"] + NAMES
test[columns].to_csv(RESULTS + "q3_2_predictions_test.csv", index = False)
mine[columns].to_csv(RESULTS + "q3_2_predictions_2026.csv", index = False)
