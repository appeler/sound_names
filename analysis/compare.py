"""A fresh paired comparison on the notebook's 100,000 comparison rows."""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from metaphone import doublemetaphone
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

LABELS = ["asian", "hispanic", "nh_black", "nh_white"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "source", help="2017 Florida name_last,name_first,race CSV or CSV.GZ"
)
args = parser.parse_args()
raw = pd.read_csv(
    args.source,
    usecols=["name_last", "name_first", "race"],
    nrows=150000,
    keep_default_na=False,
)
eligible = raw.loc[
    raw.name_last.ne("") & raw.race.isin(LABELS)
].drop_duplicates()
df = eligible.sample(100000, random_state=10)
df = df.loc[df.name_first.ne("")].copy()


@lru_cache(maxsize=None)
def primary(name):
    return doublemetaphone(name.title())[0]


def sound_text(last, first):
    return primary(last) + " " + primary(first)


def normalized(s):
    return " ".join(s.casefold().split())


groups = [
    (normalized(last), normalized(f))
    for last, f in zip(df.name_last, df.name_first)
]
letters = np.array(["^" + last + "|" + f + "$" for last, f in groups])
sound = np.array(
    ["^" + sound_text(last, f).replace(" ", "|") + "$" for last, f in groups]
)
y = df.race.to_numpy()
splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=21).split(
    letters, y, letters
)


def features(text, train, test):
    v = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 3), min_df=2, lowercase=False
    )
    return v.fit_transform(text[train]), v.transform(text[test])


predictions = {
    k: np.full(len(y), "", dtype=object)
    for k in ("letters", "sound", "both", "majority")
}
visits = np.zeros(len(y), dtype=int)
for train, test in splits:
    assert set(letters[train]).isdisjoint(letters[test])
    visits[test] += 1
    predictions["majority"][test] = df.iloc[train].race.mode().iat[0]
    a, b = features(letters, train, test)
    c, d = features(sound, train, test)
    print(
        "train",
        len(train),
        "test",
        len(test),
        "separate spellings",
        len(set(letters[test])),
        "categories",
        LABELS,
        flush=True,
    )
    print("majority baseline", sum(y[test] == "nh_white"), flush=True)
    with threadpool_limits(limits=2):
        for method, (x, z) in {
            "letters": (a, b),
            "sound": (c, d),
            "both": (hstack([a, c]), hstack([b, d])),
        }.items():
            model = LogisticRegression(C=1, max_iter=300, tol=1e-5).fit(
                x, y[train]
            )
            predictions[method][test] = model.predict(z)
            cm = confusion_matrix(
                y[test], predictions[method][test], labels=LABELS
            )
            print(
                method,
                cm.trace(),
                cm.trace() / cm.sum(),
                cm.tolist(),
                "iterations",
                model.n_iter_,
                flush=True,
            )

assert np.all(visits == 1)
for method, p in predictions.items():
    cm = confusion_matrix(y, p, labels=LABELS)
    print("ALL", method, cm.trace(), len(y), cm.tolist())
before = predictions["letters"] == y
after = predictions["both"] == y
print(
    "additional correct",
    sum(after & ~before),
    "additional incorrect",
    sum(before & ~after),
)
