""" Problem 2: From the raw 2026 abstracts to sentences with labels, in the format of the training data. """

from tools import LABELS

import re

import pandas as pd

#-------------------------------------------
# 1. From section headings to labels
#-------------------------------------------
# A heading gets a label if it contains one of these words. \b means the start or end of a word
MAPPING = {
    "background": r"BACKGROUND|INTRODUCTION|IMPORTANCE|CONTEXT|RATIONALE|KNOWN|ETHNOPHARMACOLOGICAL",
    "objective": r"OBJECTIVE|\bAIMS?\b|PURPOSE|GOAL|HYPOTHES|QUESTION",
    "methods": r"METHOD|DESIGN|SETTING|PARTICIPANT|PATIENTS|SUBJECTS|INTERVENTION|MEASURE|PROCEDURE|ANALYSIS",
    "results": r"RESULT|FINDING",
    "conclusions": r"CONCLUSION|DISCUSSION|INTERPRETATION|IMPLICATION|LIMITATION|RELEVANCE|SIGNIFICANCE",
}

# These sections are not a part of the abstract itself, so they are left out
OUTSIDE = r"REGIST|CLINICAL ?TRIAL|TRIAL NUMBER|FUNDING|ETHIC|KEYWORD|PLAIN LANGUAGE|CONTRIBUTION|LEVEL OF EVIDENCE|REPORTING|PROTOCOL"

def map_heading(heading):
    """ Returns one of the five labels, "outside", or "unclear" if the heading fits no label or more than one. """
    if re.search(OUTSIDE, heading):
        return "outside"

    found = [label for label in LABELS if re.search(MAPPING[label], heading)]
    if len(found) == 1:
        return found[0]
    return "unclear"

def add_labels(sections):
    """ Write all headings in the same way (upper case, no extra spaces or colons) and add their labels. """
    sections = sections.copy()
    sections["heading"] = sections["label_raw"].str.upper().str.replace(r"\s+", " ", regex = True).str.strip(" :.")
    sections["label"] = sections["heading"].map(map_heading)
    return sections

#-------------------------------------------
# 2. Clean the text
#-------------------------------------------
# Hyphens, decimal points and spaces that are written with special characters in 2026
REPLACE = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00b7": ".",
    "\u2009": " ", "\u202f": " ", "\u00a0": " ", "\u2002": " ", "\u2005": " ",
}

def clean(text):
    """ Special characters and numbers, before the text is split into sentences. """
    for old, new in REPLACE.items():
        text = text.replace(old, new)

    # The training text has no special letters. They were deleted, not translated
    text = text.encode("ascii", "ignore").decode()

    # Numbers become @, also decimals such as 0.05 and .05. In 1,234 both parts become @
    text = re.sub(r"\d+(?:\.\d+)*|(?<![\w.])\.\d+", "@", text)
    return re.sub(r"\s+", " ", text).strip()

#-------------------------------------------
# 3. Split the text into sentences
#-------------------------------------------
# A full stop after these does not end a sentence
ABBREVIATIONS = ["vs", "e.g", "i.e", "etc", "al", "Dr", "Mr", "Mrs", "Prof", "St", "No", "no", "approx", "ca", "cf",
                 "Fig", "resp", "Inc", "Ltd", "U.S", "U.K"]

def split_sentences(text):
    """ A new sentence starts after . ? or ! when the next word starts with a capital letter, a number or a bracket. """
    sentences = []
    start = 0
    for match in re.finditer(r"[.?!][\"')\]]*\s+(?=[\"'(\[]*[A-Z@])", text):
        # The word before the full stop
        word = text[start:match.start()].split(" ")[-1].lstrip("(['\"")
        abbreviation = word in ABBREVIATIONS or re.fullmatch(r"[A-Z]", word)
        if text[match.start()] == "." and abbreviation:
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()

    sentences.append(text[start:].strip())               # the last sentence
    return [sentence for sentence in sentences if sentence != ""]

#-------------------------------------------
# 4. Put spaces between words and punctuation, as in the training data
#-------------------------------------------
BRACKETS = {"[": "-LSB-", "]": "-RSB-", "{": "-LCB-", "}": "-RCB-"}

def tokenize(sentence):
    """ "Pain fell (p<@)." becomes "Pain fell ( p < @ ) ." """
    s = sentence
    s = re.sub(r"(^|[\s(\[])\"", r"\1 `` ", s)           # a quotation mark at the start of a word
    s = s.replace('"', " '' ")                           # the other quotation marks
    s = re.sub(r"([()%=<>])", r" \1 ", s)                # brackets and signs
    s = re.sub(r"([,;:])(?=\s|$)", r" \1", s)            # commas, but @,@ and @:@ stay together
    s = re.sub(r"\+\s?/\s?-\s*", "+ / - ", s)            # +/-
    s = re.sub(r"([$~])", r" \1 ", s)
    s = re.sub(r"(?<=\w)-(?=\s|$)", " -", s)             # "pre- and" becomes "pre - and"
    s = re.sub(r"(?<=\w)'s\b", " 's", s)                 # "patient's" becomes "patient 's"
    s = re.sub(r"(?<=\w)n't\b", " n't", s)               # "didn't" becomes "did n't"
    s = re.sub(r"\b([Cc])annot\b", r"\1an not", s)       # "cannot" becomes "can not"
    s = re.sub(r"(?<=\w)'(?=\s|$)", " '", s)
    for bracket, name in BRACKETS.items():               # square and curly brackets have special names
        s = s.replace(bracket, f" {name} ")
    s = re.sub(r"(?<!\b[A-Z])([.?!])(\s*(?:''|'|\)|-RSB-)?\s*)$", r" \1\2", s)       # the last full stop
    return re.sub(r"\s+", " ", s).strip()

def undo_tokenize(sentence):
    """ Remove the extra spaces again. Only used in Question 3.1 to test the functions on the original data. """
    s = sentence
    for bracket, name in BRACKETS.items():
        s = s.replace(name, bracket)
    s = re.sub(r"`` ", '"', s)
    s = re.sub(r" ''", '"', s)
    s = re.sub(r"([(\[{]) ", r"\1", s)
    s = re.sub(r" ([)\]},;:%.?!])", r"\1", s)
    s = re.sub(r" ('s|n't)\b", r"\1", s)
    return re.sub(r"(?<=\w) - (?=and\b|or\b|to\b)", "- ", s)

#-------------------------------------------
# 5. All steps together
#-------------------------------------------
def preprocess(text):
    """ From the raw text of a section to a list of sentences. """
    return [tokenize(sentence) for sentence in split_sentences(clean(text))]

def keep_sections(sections):
    """ Keep the sections with one of the five labels. Leave out the whole abstract if one of its headings is unclear. """
    unclear = sections.loc[sections["label"] == "unclear", "pmid"].unique()
    return sections[sections["label"].isin(LABELS) & ~sections["pmid"].isin(unclear)]

def make_sentences(sections):
    """ From sections with labels to one row per sentence. Each sentence gets the label of its section. """
    rows = []
    for pmid, label, text in zip(sections["pmid"], sections["label"], sections["text"]):
        for sentence in preprocess(text):
            rows.append({"abstract_id": pmid, "label": label, "text": sentence})
    df = pd.DataFrame(rows)
    df["sentence_id"] = df.groupby("abstract_id").cumcount()
    return df