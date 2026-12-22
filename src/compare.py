from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"


def load_data():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ["ratings.csv", "books.csv"]:
        path = RAW / name
        if not path.exists():
            temp = path.with_suffix(".part")
            urlretrieve(URL + name, temp)
            temp.replace(path)
    books = pd.read_csv(RAW / "books.csv").set_index("book_id").sort_index()
    data = pd.read_csv(RAW / "ratings.csv", dtype="int32")
    assert len(data) == 5976479 and data.rating.between(1, 5).all()
    assert np.array_equal(books.index, np.arange(1, 10001))
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    groups = data.groupby("user_id")
    mask = groups.cumcount() < (groups.rating.transform("size") * 0.2).round()

    def matrix(rows):
        return csr_matrix((rows.rating.to_numpy(dtype=np.float32),
                           (rows.user_id - 1, rows.book_id - 1)), shape=(53424, len(books)))

    train, test = matrix(data[~mask]), matrix(data[mask])
    assert train.nnz + test.nnz == len(data) and train.multiply(test).nnz == 0
    return books, train, test


def compare(train, test):
    likes = (train >= 4).astype(np.float32)
    count = train.getnnz(axis=0)
    eligible = np.flatnonzero((train.getnnz(axis=1) >= 10) & ((test >= 4).getnnz(axis=1) > 0))
    users = np.random.default_rng(42).choice(eligible, 1500, replace=False)
    rows = []
    for start in range(0, len(users), 30):
        batch = users[start:start + 30]
        sim = cosine_similarity(likes[batch], likes)
        sim[np.arange(len(batch)), batch] = 0
        nearest = np.argsort(-sim, axis=1, kind="stable")[:, :50]
        weights = np.take_along_axis(sim, nearest, axis=1)
        votes = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(batch)), 50),
                            nearest.ravel())), shape=sim.shape)
        scores = (votes @ likes).toarray()
        for i, user in enumerate(batch):
            seen = train[user].indices
            actual = test[user].toarray().ravel()
            relevant = np.flatnonzero(actual >= 4)
            valid = count > 0
            valid[seen] = False
            for method, score in [("Popularity", count), ("CF", scores[i])]:
                order = np.lexsort((np.arange(len(count)), -count, -score))
                top = order[valid[order]][:5]
                assert len(top) == 5 and not np.intersect1d(top, seen).size
                rows.append(dict(run=start // 300 + 1, method=method, top=top,
                                 ratings=actual[top], relevant=relevant, history=len(seen)))
    return pd.DataFrame(rows), count


def evaluate(rows, count):
    results = []
    for (run, method), group in rows.groupby(["run", "method"]):
        hits = np.array([(r >= 4).sum() for r in group.ratings])
        ids = np.concatenate(group.top.values)
        results.append([run, method, hits.sum(), hits.mean()/5,
                        (hits / group.relevant.map(len).to_numpy()).mean(),
                        len(np.unique(ids)) / (count > 0).sum(), count[ids].mean()])
    return pd.DataFrame(results, columns=["run", "method", "hits", "precision", "recall",
                                          "coverage", "mean_count"])
