"""
ml_core.py — деректерді дайындау, модельдер және бағалау логикасы.
Streamlit-ке тәуелсіз, сондықтан бөлек тексеруге болады.
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

UNKNOWN = "unknown"
NO_GENRE = "—"


# ============================================================ 1. DATA CLEANING
def clean_text(s) -> str:
    s = str(s).lower()
    s = re.sub(r"[^a-zа-яәіңғүұқөһ0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_dataframe(df, track_col, artist_col, genre_col, text_cols,
                    use_genre=True, genre_strategy="unknown", num_strategy="median"):
    """Деректерді тазалау. Қайтарады: (таза DataFrame, есеп dict)."""
    d = df.copy()
    rep = {"rows_before": len(d), "missing_before": d.isna().sum()}

    # 1) бос жолдарды / бос орындарды NaN-ға айналдыру
    for c in d.columns:
        if d[c].dtype == object or str(d[c].dtype) == "string":
            s = d[c].astype("string").str.strip()
            s = s.mask(s.fillna("x") == "", pd.NA)
            d[c] = s.astype(object).where(s.notna(), np.nan)

    # 2) ән атауы жоқ жолдарды алып тастау
    n = len(d)
    d = d.dropna(subset=[track_col]).copy()
    rep["dropped_no_track"] = n - len(d)
    d[track_col] = d[track_col].astype(str)

    # 3) дубликаттар
    n = len(d)
    subset = list(dict.fromkeys([track_col, artist_col]))
    d = d.drop_duplicates(subset=subset).copy()
    rep["dropped_duplicates"] = n - len(d)

    filled = {}
    # 4) орындаушы
    if artist_col != track_col:
        filled[artist_col] = (int(d[artist_col].isna().sum()), "«Unknown» деп толтыру")
        d[artist_col] = d[artist_col].fillna("Unknown").astype(str)

    # 5) жанр
    rep["dropped_no_genre"] = 0
    if genre_col != NO_GENRE:
        if genre_strategy == "drop":
            n = len(d)
            d = d.dropna(subset=[genre_col]).copy()
            rep["dropped_no_genre"] = n - len(d)
            filled[genre_col] = (rep["dropped_no_genre"], "жолды алып тастау")
        else:
            filled[genre_col] = (int(d[genre_col].isna().sum()), f"«{UNKNOWN}» деп белгілеу")
            d[genre_col] = d[genre_col].fillna(UNKNOWN)
        d[genre_col] = d[genre_col].astype(str).str.strip().str.lower()   # Pop == pop

    # 6) мәтіндік бағандар
    for c in text_cols:
        filled[c] = (int(d[c].isna().sum()), "бос мәтінмен толтыру")
        d[c] = d[c].fillna("")

    # 7) сандық бағандар
    num_cols = [c for c in d.select_dtypes(include="number").columns if c not in (track_col,)]
    rep["dropped_numeric"] = 0
    for c in num_cols:
        k = int(d[c].isna().sum())
        if k == 0:
            continue
        if num_strategy == "drop":
            d = d.dropna(subset=[c]).copy()
            rep["dropped_numeric"] += k
            filled[c] = (k, "жолды алып тастау")
        else:
            val = d[c].median() if num_strategy == "median" else d[c].mean()
            d[c] = d[c].fillna(val)
            filled[c] = (k, "медиана" if num_strategy == "median" else "орташа мән")

    # 8) модель құжаттары
    if text_cols:
        txt = pd.concat([d[c].astype(str) for c in text_cols], axis=1).agg(" ".join, axis=1)
    else:
        txt = pd.Series("", index=d.index)
    d["_doc_eval"] = txt.map(clean_text)          # жанрсыз (ағып кетуден сақтау)
    if use_genre and genre_col != NO_GENRE:
        g = d[genre_col].where(d[genre_col] != UNKNOWN, "")
        d["_doc"] = (d["_doc_eval"] + " " + g).map(clean_text)
    else:
        d["_doc"] = d["_doc_eval"]

    n = len(d)
    d = d[d["_doc"] != ""].reset_index(drop=True)
    rep["dropped_empty_doc"] = n - len(d)

    d["n_words"] = d["_doc_eval"].str.split().str.len()
    d["n_chars"] = d["_doc_eval"].str.len()

    rep["rows_after"] = len(d)
    rep["filled"] = filled
    rep["missing_after"] = d[[c for c in df.columns if c in d.columns]].isna().sum()
    return d, rep


# ============================================================ 2. EMBEDDINGS
class Embedder:
    """Мәтін -> L2-нормаланған вектор. method: 'BoW' | 'TF-IDF' | 'LSA'."""

    def __init__(self, method="TF-IDF", max_features=5000, ngram_max=1, n_components=100, seed=42):
        self.method, self.max_features, self.ngram_max = method, max_features, ngram_max
        self.n_components, self.seed = n_components, seed

    def fit(self, docs):
        kw = dict(stop_words="english", max_features=self.max_features,
                  ngram_range=(1, self.ngram_max))
        self.vec = CountVectorizer(**kw) if self.method == "BoW" else TfidfVectorizer(**kw)
        X = self.vec.fit_transform(docs)
        self.svd = None
        if self.method == "LSA":
            n = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(n_components=n, random_state=self.seed)
            X = self.svd.fit_transform(X)
        return normalize(X)

    def transform(self, docs):
        X = self.vec.transform(docs)
        if self.svd is not None:
            X = self.svd.transform(X)
        return normalize(X)


def recommend(X, idx, n):
    """Таңдалған ән (idx) бойынша Top-N ұқсас ән: [(индекс, ұқсастық)]."""
    s = cosine_similarity(X[idx], X).ravel()
    s[idx] = -1
    top = np.argsort(-s)[:n]
    return [(int(i), float(s[i])) for i in top]


def recommend_query(embedder, X, query, n):
    qv = embedder.transform([clean_text(query)])
    s = cosine_similarity(qv, X).ravel()
    top = np.argsort(-s)[:n]
    return [(int(i), float(s[i])) for i in top if s[i] > 0]


# ============================================================ 3. EVALUATION
def split_indices(y, test_size, seed):
    y = np.asarray(y)
    idx = np.arange(len(y))
    counts = pd.Series(y).value_counts()
    n_test = int(np.ceil(len(y) * test_size))
    strat = y if (counts.min() >= 2 and n_test >= len(counts)
                  and len(y) - n_test >= len(counts)) else None
    try:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        return train_test_split(idx, test_size=test_size, random_state=seed)


def eval_retrieval(Xq, Xc, yq, yc, k, random_baseline=False, seed=42, chunk=500):
    """Тест әндері (сұраныс) -> train әндері (каталог). Релевантты = жанры бірдей."""
    yq, yc = np.asarray(yq, dtype=object), np.asarray(yc, dtype=object)
    counts = pd.Series(yc).value_counts()
    n_rel = np.array([counts.get(g, 0) for g in yq])
    kk = min(k, len(yc))
    rng = np.random.default_rng(seed)
    P, R, H, RR, TOP = [], [], [], [], []
    for s in range(0, len(yq), chunk):
        e = min(s + chunk, len(yq))
        sims = rng.random((e - s, len(yc))) if random_baseline else cosine_similarity(Xq[s:e], Xc)
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        row = np.arange(e - s)[:, None]
        top = part[row, np.argsort(-sims[row, part], axis=1)]
        rel = yc[top] == yq[s:e, None]
        hit = rel.any(1)
        P.append(rel.mean(1))
        R.append(rel.sum(1) / np.maximum(n_rel[s:e], 1))
        H.append(hit.astype(float))
        RR.append(np.where(hit, 1.0 / (rel.argmax(1) + 1), 0.0))
        TOP.append(top)
    P, R, H, RR, TOP = map(np.concatenate, (P, R, H, RR, TOP))
    valid = n_rel > 0
    m = {f"Precision@{k}": P[valid].mean(), f"Recall@{k}": R[valid].mean(),
         f"HitRate@{k}": H[valid].mean(), "MRR": RR[valid].mean()}
    return m, {"prec": P, "top": TOP, "valid": valid}


RET_MODELS = ["Random (базалық)", "BoW + cosine", "TF-IDF + cosine", "TF-IDF + SVD (LSA) + cosine"]
CLF_MODELS = ["Majority class (базалық)", "Logistic Regression", "Linear SVM", "Naive Bayes"]


def run_evaluation(docs, genres, test_size=0.2, seed=42, k=5, max_features=5000, ngram_max=1):
    """Train/test бөлу, ұсыныс және жіктеу модельдерін салыстыру."""
    docs = np.array(docs, dtype=object)
    y = np.array(genres, dtype=object)
    tr, te = split_indices(y, test_size, seed)
    out = {"tr": tr, "te": te, "k": k}

    # ---- A. ұсыныс модельдері (retrieval)
    rows, detail = [], {}
    for name in RET_MODELS:
        t0 = time.perf_counter()
        if name.startswith("Random"):
            m, det = eval_retrieval(np.zeros((len(te), 1)), np.zeros((len(tr), 1)),
                                    y[te], y[tr], k, random_baseline=True, seed=seed)
        else:
            method = {"BoW + cosine": "BoW", "TF-IDF + cosine": "TF-IDF"}.get(name, "LSA")
            emb = Embedder(method, max_features, ngram_max, seed=seed)
            Xc = emb.fit(docs[tr])
            Xq = emb.transform(docs[te])
            m, det = eval_retrieval(Xq, Xc, y[te], y[tr], k, seed=seed)
        m["Time, s"] = time.perf_counter() - t0
        rows.append({"Model": name, **m})
        detail[name] = det
    out["ret_table"], out["ret_detail"] = pd.DataFrame(rows), detail

    # ---- B. жанрды болжау (classification)
    vec = TfidfVectorizer(stop_words="english", max_features=max_features, ngram_range=(1, ngram_max))
    Xtr, Xte = vec.fit_transform(docs[tr]), vec.transform(docs[te])
    models = {
        CLF_MODELS[0]: DummyClassifier(strategy="most_frequent"),
        CLF_MODELS[1]: LogisticRegression(max_iter=1000, random_state=seed),
        CLF_MODELS[2]: LinearSVC(random_state=seed),
        CLF_MODELS[3]: MultinomialNB(),
    }
    rows, preds = [], {}
    for name, mdl in models.items():
        t0 = time.perf_counter()
        mdl.fit(Xtr, y[tr])
        pred = mdl.predict(Xte)
        dt = time.perf_counter() - t0
        p, r, f, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        fw = precision_recall_fscore_support(y[te], pred, average="weighted", zero_division=0)[2]
        rows.append({"Model": name, "Accuracy": float((pred == y[te]).mean()),
                     "Precision (macro)": p, "Recall (macro)": r,
                     "F1 (macro)": f, "F1 (weighted)": fw, "Time, s": dt})
        preds[name] = pred
    out["clf_table"], out["clf_pred"] = pd.DataFrame(rows), preds
    out["classes"] = sorted(set(y[tr]) | set(y[te]))
    out["y_te"] = y[te]
    return out


def error_analysis(y_true, y_pred, classes):
    """Шатасу матрицасы, класс бойынша есеп, жиі қателесулер."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    rep = pd.DataFrame(classification_report(y_true, y_pred, labels=classes,
                                             output_dict=True, zero_division=0)).T
    rep = rep.loc[classes].reset_index().rename(columns={"index": "Genre"})
    wrong = pd.DataFrame({"true": y_true, "pred": y_pred})
    wrong = wrong[wrong.true != wrong.pred]
    conf = (wrong.groupby(["true", "pred"]).size().reset_index(name="count")
            .sort_values("count", ascending=False).reset_index(drop=True))
    return cm, rep, conf
