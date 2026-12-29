""" Problem 2 Question 3.2. The Generalization Gap. """

from common import DATA, LABELS, RESULTS, SEED, heading, load_split, save_figure, start_log
from final_tools import NAMES, build_2026, confusion_per_abstract, load_models, macro_f1_of, predict_all, random_macro_f1
from model_tools import class_scores, overall_scores
from rnn_tools import VOCAB_FILE

from collections import Counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

BEST = "context: before + after"
start_log("q3_2")

#-------------------------------------------
# 1. The test sets
#-------------------------------------------
heading("1. The test sets")

test = pd.read_json(DATA / "pubmed-rct20k" / "test.jsonl", lines = True, dtype = {"abstract_id": str, "text": str, "label": str}, convert_dates = False)
test = test.sort_values(["abstract_id", "sentence_id"], kind = "stable").reset_index(drop = True)
mine = pd.read_csv(DATA / "pubmed_2026_test.csv", dtype = {"abstract_id": str, "text": str, "label": str}, keep_default_na = False)

sections = pd.read_csv(DATA / "pubmed_rct_2026_sections.csv.gz", dtype = str, keep_default_na = False)
sections["section_no"] = sections["section_no"].astype(int)
sections = sections.sort_values(["pmid", "section_no"], kind = "stable")

# Check that the rules here give exactly the same sentence and labels as in question 3.1.
again = build_2026(sections[sections["pmid"].isin(mine["abstract_id"])])
same = again[["abstract_id", "label", "text"]].equals(mine[["abstract_id", "label", "text"]])
print("The rules give the same 2026 test set as in Question 3.1:", same)

# Other areas in 2026: no mental health topic at all.
MENTAL = r"mental|depress|anxi|psych|schizo|bipolar|suicid|stress disorder|eating disorder|anorexia nervosa|bulimia|phobi|obsessive"
topics = sections.drop_duplicates("pmid").set_index("pmid")
words = (topics["mesh_all"] + "; " + topics["keywords"] + "; " + topics["title"]).str.lower()
candidates = words.index[~words.str.contains(MENTAL)].to_series()
other = build_2026(sections[sections["pmid"].isin(candidates.sample(min(3000, len(candidates)), random_state = SEED))])
chosen = other["abstract_id"].drop_duplicates().sample(2500, random_state = SEED)
other = other[other["abstract_id"].isin(chosen)].reset_index(drop = True)

# Mental health in the original test set. It has no MeSH terms, so an abstract counts as mental health if at least two of its sentences contain one of these words
mentions = test["text"].str.lower().str.contains(r"\bdepressi|\banxiety|schizophren|bipolar disorder|psychiatr|psychotherap|mental health|posttraumatic stress|suicid")
test["mental"] = mentions.groupby(test["abstract_id"]).transform("sum") >= 2

sets = {"original test": test, "2026 mental health": mine, "2026 other areas": other}
for name, df in sets.items():
    print(f"{name:20s} {df['abstract_id'].nunique():6,} abstracts {len(df):7,} sentences")
print(f"Mental health in the original test set: {test.loc[test['mental'], 'abstract_id'].nunique()} abstracts")

models = load_models()
for name, df in sets.items():
    sets[name] = pd.concat([df, predict_all(models, df)], axis = 1)
test, mine, other = sets.values()

#-------------------------------------------
# 2. The same measures as in question 1.2. on both test sets
#-------------------------------------------
heading("2. All models on both test sets")

val = pd.read_csv(RESULTS / "q2_2_predictions.csv")
rows = []
for name in NAMES:
    old, new = random_macro_f1(confusion_per_abstract(test, name), 1), random_macro_f1(confusion_per_abstract(mine, name), 2)
    a, b = overall_scores(test["label"], test[name]), overall_scores(mine["label"], mine[name])
    low, high = np.percentile(new - old, [2.5, 97.5])
    rows.append({"model": name, "validation": overall_scores(val["label"], val[name])["macro F1"], "original test": a["macro F1"],
                 "2026": b["macro F1"], "difference": b["macro F1"] - a["macro F1"], "95% low": low, "95% high": high,
                 "accuracy, original": a["accuracy"], "accuracy, 2026": b["accuracy"]})
scores = pd.DataFrame(rows).set_index("model")
scores.to_csv(RESULTS / "q3_2_scores.csv")
print("Macro F1 and accuracy. The 95% interval is for the difference in macro F1")
print(scores.round(3).to_string())

f1_old = pd.DataFrame({name: class_scores(test["label"], test[name])["F1"] for name in NAMES})
f1_new = pd.DataFrame({name: class_scores(mine["label"], mine[name])["F1"] for name in NAMES})
print("\nF1 per class, original test set\n" + f1_old.round(3).to_string())
print("\nF1 per class, 2026\n" + f1_new.round(3).to_string())
print("\nDifference in F1 per class\n" + (f1_new - f1_old).round(3).to_string())
(f1_new - f1_old).to_csv(RESULTS / "q3_2_difference_per_class.csv")

for name, df in [("original test", test), ("2026", mine)]:
    precision_recall = class_scores(df["label"], df[BEST])
    print(f"\nPrecision, recall and F1 of the context model, {name}\n" + precision_recall.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize = (13, 4.3))
x = np.arange(len(NAMES))
axes[0].bar(x - 0.2, scores["original test"], 0.4, color = "tab:gray", label = "original test")
axes[0].bar(x + 0.2, scores["2026"], 0.4, color = "tab:red", label = "2026")
axes[0].set_xticks(x, NAMES, rotation = 25, ha = "right")
axes[0].set_ylabel("Macro F1")
axes[0].set_ylim(0, 1)
axes[0].legend(loc = "upper left")
table = (f1_new - f1_old).T
axes[1].imshow(table, cmap = "RdBu", vmin = -0.15, vmax = 0.15, aspect = "auto")
for i in range(len(NAMES)):
    for j in range(len(LABELS)):
        axes[1].text(j, i, f"{table.iloc[i, j]:+.3f}", ha = "center", va = "center", color = "white" if abs(table.iloc[i, j]) > 0.09 else "black")
axes[1].set_xticks(range(len(LABELS)), LABELS)
axes[1].set_yticks(range(len(NAMES)), NAMES)
axes[1].set_title("Difference in F1 per class (2026 - original test)")
save_figure("q3_2_gap")

#-------------------------------------------
# 3. Cause 1: vocabulary drift
#-------------------------------------------
heading("3. Vocabulary drift")

train = load_split("train")
vocabulary = set(VOCAB_FILE.read_text(encoding = "utf-8").split("\n"))
train_words = Counter(word for text in train["text"].str.lower() for word in text.split())
rows = []
for name, df in sets.items():
    tokens = df["text"].str.lower().str.split()
    df["unknown"] = tokens.map(lambda words: np.mean([word not in vocabulary for word in words]))
    everything = [word for words in tokens for word in words]
    rows.append({"test set": name, "unknown to the RNN (%)": np.mean([word not in vocabulary for word in everything]) * 100,
                 "never in the training data (%)": np.mean([word not in train_words for word in everything]) * 100})
print(pd.DataFrame(rows).round(2).to_string(index = False))

print("\nThe most frequent words in 2026 that never occur in the training data (number of abstracts)")
for name, df in [("mental health", mine), ("other areas", other)]:
    per_abstract = df["text"].str.lower().str.split().groupby(df["abstract_id"]).agg(lambda texts: {word for words in texts for word in words})
    new_words = Counter(word for words in per_abstract for word in words if word not in train_words)
    print(f"{name:14s}", ", ".join(f"{word} ({n})" for word, n in new_words.most_common(25)))

# If unknown words cause the gap, sentences WITHOUT unknown words should have no gap
print(f"\nAccuracy of the {BEST} model, by the share of unknown words in the sentence")
groups = [("none", -1, 0), ("0-5%", 0, 0.05), ("5-10%", 0.05, 0.10), ("over 10%", 0.10, 1)]
rows = []
for label, low, high in groups:
    row = {"unknown words": label}
    for name, df in [("original test", test), ("2026", mine)]:
        part = df[(df["unknown"] > low) & (df["unknown"] <= high)]
        row[f"share, {name} (%)"], row[f"accuracy, {name} (%)"] = len(part) / len(df) * 100, (part["label"] == part[BEST]).mean() * 100
    rows.append(row)
print(pd.DataFrame(rows).round(1).to_string(index = False))

#-------------------------------------------
# 4. Cause 2: structure and length
#-------------------------------------------
heading("4. Structure and length")

rows = {}
for name, df in sets.items():
    sizes, groups_ = df.groupby("abstract_id").size(), df.groupby("abstract_id")["label"]
    rows[name] = {"sentences per abstract, mean": sizes.mean(), "tokens per sentence, mean": df["text"].str.split().str.len().mean(),
                  "has a background section (%)": groups_.agg(lambda labels: "background" in set(labels)).mean() * 100,
                  "has an objective section (%)": groups_.agg(lambda labels: "objective" in set(labels)).mean() * 100,
                  "macro F1, position only": overall_scores(df["label"], df["position"])["macro F1"]}
print(pd.DataFrame(rows).round(3).to_string())
print("The position model only sees the structure, so its score shows how much the structure has changed.")

print(f"\nMacro F1 of the {BEST} model, by the length of the abstract (sentences)")
rows = []
for low, high in [(1, 9), (10, 12), (13, 15), (16, 100)]:
    row = {"sentences": f"{low}-{high}"}
    for name, df in [("original test", test), ("2026", mine)]:
        size = df.groupby("abstract_id")["label"].transform("size")
        part = df[size.between(low, high)]
        row[f"abstracts, {name}"], row[f"macro F1, {name}"] = part["abstract_id"].nunique(), overall_scores(part["label"], part[BEST])["macro F1"]
    rows.append(row)
print(pd.DataFrame(rows).round(3).to_string(index = False))

#-------------------------------------------
# 5. Cause 3: time or medical area?
#-------------------------------------------
heading("5. Time or medical area?")

groups = {("before 2017", "other areas"): test[~test["mental"]], ("before 2017", "mental health"): test[test["mental"]],
          ("2026", "other areas"): other, ("2026", "mental health"): mine}
rows = []
for (time, area), df in groups.items():
    row = {"time": time, "area": area, "abstracts": df["abstract_id"].nunique()}
    for name in ["words", "combined", "sentence RNN", BEST]:
        matrices = confusion_per_abstract(df, name)
        draws = random_macro_f1(matrices, SEED)
        row[name], row[f"+/- {name}"] = macro_f1_of(matrices.sum(axis = 0)), (np.percentile(draws, 97.5) - np.percentile(draws, 2.5)) / 2
    rows.append(row)
areas = pd.DataFrame(rows)
areas.to_csv(RESULTS / "q3_2_time_and_area.csv", index = False)
print("Macro F1 with the 95% uncertainty")
print(areas.round(3).to_string(index = False))
print(f"\nF1 per class of the {BEST} model")
print(pd.DataFrame({f"{area}, {time}": class_scores(df["label"], df[BEST])["F1"] for (time, area), df in groups.items()}).round(3).to_string())

fig, ax = plt.subplots(figsize = (8, 4))
for i, (area, color) in enumerate([("other areas", "tab:gray"), ("mental health", "tab:red")]):
    part = areas[areas["area"] == area]
    for j, (name, marker) in enumerate([(BEST, "o"), ("words", "s")]):
        ax.errorbar(np.arange(2) + 0.04 * (i - 0.5) + 0.02 * j, part[name], yerr = part[f"+/- {name}"], marker = marker, color = color,
                    linestyle = "-" if j == 0 else "--", capsize = 3, label = f"{area}, {name}")
ax.set_xticks([0, 1], ["before 2017", "2026"])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel("Macro F1")
ax.legend(loc = "center left", bbox_to_anchor = (1, 0.5))
save_figure("q3_2_time_and_area")

#-------------------------------------------
# 6. Cause 4: noise from my label mapping
#-------------------------------------------
heading("6. Noise from the label mapping")

# (a) The border between background and objective. If the gap disappears when the two are one class, this border is the cause
def merge(labels):
    return labels.replace({"background": "start", "objective": "start"})

FOUR = ["start", "methods", "results", "conclusions"]
rows = []
for name in NAMES:
    row = {"model": name}
    for set_name, df in [("original test", test), ("2026", mine)]:
        merged = pd.DataFrame({"abstract_id": df["abstract_id"], "label": merge(df["label"]), name: merge(df[name])})
        row[set_name] = macro_f1_of(confusion_per_abstract(merged, name, FOUR).sum(axis = 0))
    rows.append({**row, "difference": row["2026"] - row["original test"], "difference with five labels": scores.loc[name, "difference"]})
print("(a) Macro F1 when background and objective are one class")
print(pd.DataFrame(rows).round(3).to_string(index = False))

# (b) Aims that are written under a background heading
AIM = r"\b(?:we|this (?:study|trial|paper|work)|the (?:present|current) (?:study|trial))\b.*\b(?:aim|sought|investigat|evaluat|examin|assess|compar|test|explor|determin)|\b(?:aim|objective|purpose) of (?:this|the|our)"
print("\n(b) Background sentences that read like an aim")
for name, df in sets.items():
    part = df[df["label"] == "background"]
    aims = part["text"].str.lower().str.contains(AIM)
    as_objective = (part.loc[aims, BEST] == "objective").mean()
    print(f"{name:20s} {aims.mean():.1%} of the background sentences. The context model calls {as_objective:.1%} of these objective")

# (c) Abstracts with only standard headings, where my mapping needs no judgement
standard = {"BACKGROUND", "OBJECTIVE", "OBJECTIVES", "METHOD", "METHODS", "RESULT", "RESULTS", "CONCLUSION", "CONCLUSIONS"}
names_ = sections["label_raw"].str.upper().str.strip(" :.")
used = names_[names_.map(lambda name: name not in standard and not any(word in name for word in ["REGIST", "FUNDING"]))]
special = set(sections.loc[used.index, "pmid"])
print("\n(c) Macro F1 in 2026 for abstracts with only standard headings, and for the others")
rows = []
for label, part in [("only standard headings", mine[~mine["abstract_id"].isin(special)]), ("other headings", mine[mine["abstract_id"].isin(special)])]:
    rows.append({"headings": label, "abstracts": part["abstract_id"].nunique(), **{name: overall_scores(part["label"], part[name])["macro F1"] for name in NAMES}})
print(pd.DataFrame(rows).round(3).to_string(index = False))

# (d) Which abstracts have the errors? "Start" sentences are the background and objective sentences
print(f"\n(d) Start sentences the {BEST} model gets right (%), by the sections of the abstract")
rows = []
for name, df in sets.items():
    labels = df.groupby("abstract_id")["label"].agg(set)
    kind = labels.map(lambda found: "both" if {"background", "objective"} <= found else "only background" if "background" in found else
                      "only objective" if "objective" in found else "none")
    where = df["abstract_id"].map(kind)
    for section in ["only background", "only objective", "both"]:
        part = df[(where == section) & df["label"].isin(["background", "objective"])]
        rows.append({"test set": name, "sections": section, "share of abstracts (%)": (kind == section).mean() * 100,
                     "right (%)": (part["label"] == part[BEST]).mean() * 100})
    wrong = df[(df[BEST] == "objective") & (df["label"] != "objective")]
    print(f"{name:20s} {(where[wrong.index] == 'only background').mean():.1%} of the wrong objective predictions are in abstracts without an objective section")
print(pd.DataFrame(rows).round(1).to_string(index = False))

# (e) Confusions between background and objective
start = ["background", "objective"]
print("\n(e) Confusions between background and objective, context model")
for name, df in [("original test", test), ("2026", mine)]:
    errors = df[df[BEST] != df["label"]]
    between = (errors["label"].isin(start) & errors[BEST].isin(start)).mean()
    as_background = (df.loc[df["label"] == "objective", BEST] == "background").mean()
    print(f"{name}: {between:.1%} of all errors, and {as_background:.1%} of the objective sentences are called background")

columns = ["abstract_id", "sentence_id", "label", *NAMES]
test[columns].to_csv(RESULTS / "q3_2_predictions_test.csv", index = False)
mine[columns].to_csv(RESULTS / "q3_2_predictions_2026.csv", index = False)