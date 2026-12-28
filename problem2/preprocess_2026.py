""" Problem 2 Question 3.1. Preprocessing """

import re

# Hyphens, decimal points and spaces that are written with special characters in 2026
REPLACE = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
           "\u00b7": ".", "\u2009": " ", "\u202f": " ", "\u00a0": " ", "\u2002": " ", "\u2005": " "}

# A full stop after these does not end a sentence
ABBREVIATIONS = ["vs", "e.g", "i.e", "etc", "al", "Dr", "Mr", "Mrs", "Prof", "St", "No", "no", "approx", "ca", "cf", "Fig", "resp", "Inc", "Ltd", "U.S", "U.K"]

def clean(text):
    """ Special characters and numbers, before the text is split into sentences. """
    for old, new in REPLACE.items():
        text = text.replace(old, new)
    # The training text has no non-ASCII characters. They were deleted, not translated ("naive" with two dots became "nave")
    text = text.encode("ascii", "ignore").decode()
    # Numbers, also decimals such as 0.05 and .05, become @. In 1,234 both parts become @, as in the training text
    text = re.sub(r"\d+(?:\.\d+)*|(?<![\w.])\.\d+", "@", text)
    return re.sub(r"\s+", " ", text).strip()

def split_sentences(text):
    """ New sentence after . ? or ! when the next word starts with a capital letter, a number or a bracket. """
    sentences, start = [], 0
    for match in re.finditer(r"[.?!][\"')\]]*\s+(?=[\"'(\[]*[A-Z@])", text):
        word = text[start:match.start()].split(" ")[-1].lstrip("(['\"")
        if text[match.start()] == "." and (word in ABBREVIATIONS or re.fullmatch(r"[A-Z]", word)):
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    sentences.append(text[start:].strip())
    return [sentence for sentence in sentences if sentence]

def tokenize(sentence):
    """ Put spaces between words and punctuation in the same way as in the training text. """
    s = sentence
    s = re.sub(r"(^|[\s(\[])\"", r"\1 `` ", s).replace('"', " '' ")
    s = re.sub(r"([()%=<>])", r" \1 ", s)
    s = re.sub(r"([,;:])(?=\s|$)", r" \1", s)              # but @,@ and @:@ stay together
    s = re.sub(r"\+\s?/\s?-\s*", "+ / - ", s)
    s = re.sub(r"([$~])", r" \1 ", s)
    s = re.sub(r"(?<=\w)-(?=\s|$)", " -", s)               # "pre- and" becomes "pre - and"
    s = re.sub(r"(?<=\w)'s\b", " 's", s)
    s = re.sub(r"(?<=\w)n't\b", " n't", s)
    s = re.sub(r"\b([Cc])annot\b", r"\1an not", s)
    s = re.sub(r"(?<=\w)'(?=\s|$)", " '", s)
    # Square and curly brackets have special names in the training text
    for bracket, name in {"[": "-LSB-", "]": "-RSB-", "{": "-LCB-", "}": "-RCB-"}.items():
        s = s.replace(bracket, f" {name} ")
    s = re.sub(r"(?<!\b[A-Z])([.?!])(\s*(?:''|'|\)|-RSB-)?\s*)$", r" \1\2", s)     # the last full stop
    return re.sub(r"\s+", " ", s).strip()

def preprocess(text):
    """ From the raw text of a section to a list of sentences in the format of the training data. """
    return [tokenize(sentence) for sentence in split_sentences(clean(text))]

def undo_tokenize(sentence):
    """ Remove the extra spaces again. Only used to test the functions above on the original data. """
    s = sentence
    for name, bracket in {"-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}"}.items():
        s = s.replace(name, bracket)
    s = re.sub(r"`` ", '"', s)
    s = re.sub(r" ''", '"', s)
    s = re.sub(r"([(\[{]) ", r"\1", s)
    s = re.sub(r" ([)\]},;:%.?!])", r"\1", s)
    s = re.sub(r" ('s|n't)\b", r"\1", s)
    return re.sub(r"(?<=\w) - (?=and\b|or\b|to\b)", "- ", s)