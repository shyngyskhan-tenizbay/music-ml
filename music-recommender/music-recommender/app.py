"""
Music Recommendation System Using Machine Learning
Streamlit prototype: рекомендации + EDA + сравнение моделей + анализ ошибок.
Запуск:  python -m streamlit run app.py
"""
import io
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics.pairwise import cosine_similarity

import ml_core as ml
import ui_kit as ui

BASE = Path(__file__).parent
MAX_ROWS = 20000

st.set_page_config(page_title="Music Recommender", page_icon="🎵", layout="wide")


# ------------------------------------------------------------------ theme (light / dark)
def _sync_theme():
    st.query_params["theme"] = "dark" if st.session_state.dark else "light"


if "dark" not in st.session_state:
    st.session_state.dark = st.query_params.get("theme") == "dark"
dark = bool(st.session_state.dark)
T = ui.THEMES[ui.theme_name(dark)]
st.markdown(ui.build_css(dark), unsafe_allow_html=True)
ui.apply_mpl_theme(dark)

h1, h2 = st.columns([5, 1])
with h1:
    st.markdown(ui.hero("Музыкалық ұсыныс жүйесі",
                        "Music Recommendation System Using Machine Learning · TF-IDF · cosine similarity"),
                unsafe_allow_html=True)
with h2:
    st.toggle("🌙 Dark mode", key="dark", on_change=_sync_theme)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def card(col, label, value, hint=""):
    col.markdown(ui.metric_card(label, value, hint), unsafe_allow_html=True)


# ------------------------------------------------------------------ cached helpers
@st.cache_data(show_spinner=False)
def load_default():
    return pd.read_csv(BASE / "sample_music.csv")


@st.cache_data(show_spinner=False)
def read_upload(data: bytes):
    try:
        return pd.read_csv(io.BytesIO(data))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="latin-1")


@st.cache_data(show_spinner=False)
def cached_clean(df, track, artist, genre, text_cols, use_genre, gs, ns):
    return ml.clean_dataframe(df, track, artist, genre, list(text_cols), use_genre, gs, ns)


@st.cache_resource(show_spinner=False)
def cached_embed(docs: tuple, method, max_features, ngram_max):
    emb = ml.Embedder(method, max_features, ngram_max)
    return emb, emb.fit(list(docs))


@st.cache_data(show_spinner="Модельдер оқытылып, бағаланып жатыр…")
def cached_eval(docs: tuple, genres: tuple, test_size, seed, k, max_features, ngram_max):
    return ml.run_evaluation(list(docs), list(genres), test_size, seed, k, max_features, ngram_max)


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("### 🎵 Music Recommender")
up = st.sidebar.file_uploader("Dataset (CSV) — TCC CEDs Music Dataset немесе өз файлыңыз", type="csv")
if up:
    df_raw = read_upload(up.getvalue())
else:
    df_raw = load_default()
    st.sidebar.info("Demo-dataset қолданылуда (sample_music.csv). Өз CSV-ді жүктеңіз.")
if len(df_raw) > MAX_ROWS:
    st.sidebar.warning(f"Деректер үлкен: алғашқы {MAX_ROWS} жол алынды.")
    df_raw = df_raw.head(MAX_ROWS)

cols = list(df_raw.columns)


def guess(keys, default=0):
    for i, c in enumerate(cols):
        if any(k in str(c).lower() for k in keys):
            return i
    return default


with st.sidebar.expander("⚙️ Баған таңдау / Column mapping", expanded=bool(up)):
    track_col = st.selectbox("Track (ән атауы)", cols, index=guess(["track", "song", "title", "name"]))
    artist_col = st.selectbox("Artist", cols, index=guess(["artist", "singer"], 1 if len(cols) > 1 else 0))
    gi = guess(["genre"], -1)
    genre_col = st.selectbox("Genre (бағалау үшін қажет)", [ml.NO_GENRE] + cols,
                             index=(gi + 1) if gi >= 0 else 0)
    default_text = [c for c in cols if any(k in str(c).lower() for k in ["text", "lyric", "tag", "descr", "mood"])]
    if not default_text:
        default_text = [c for c in cols if c not in (track_col, artist_col, genre_col)][:1]
    text_cols = st.multiselect("Мәтіндік бағандар (TF-IDF үшін)", cols, default=default_text)
    use_genre = st.checkbox("Жанрды ұсыныс құжатына қосу", value=True,
                            help="Бағалау кезінде жанр мәтінге қосылмайды (data leakage болдырмау үшін).")

with st.sidebar.expander("🧹 Деректерді тазалау"):
    gs_label = st.selectbox("Жанры жоқ жолдар", ["«unknown» деп белгілеу", "Жолды алып тастау"])
    ns_label = st.selectbox("Сандық бос мәндер", ["Медиана", "Орташа мән", "Жолды алып тастау"])
    gs = "drop" if gs_label.startswith("Жолды") else "unknown"
    ns = {"Медиана": "median", "Орташа мән": "mean"}.get(ns_label, "drop")

with st.sidebar.expander("🧪 Модель параметрлері"):
    method = st.selectbox("Ұсыныс моделі", ["TF-IDF", "BoW", "LSA"], index=0,
                          help="TF-IDF — негізгі; BoW — сөздерді санау; LSA — TF-IDF + SVD.")
    max_features = st.slider("max_features", 500, 20000, 5000, 500)
    ngram_max = st.selectbox("n-gram max", [1, 2], index=0)

with st.sidebar.expander("✅ Бағалау параметрлері"):
    test_pct = st.slider("Тест жиыны, %", 10, 40, 20, 5)
    k_eval = st.slider("K (Precision@K)", 1, 15, 5)
    seed = st.number_input("random_state", 0, 9999, 42)

if not text_cols and not (use_genre and genre_col != ml.NO_GENRE):
    st.warning("Кемінде бір мәтіндік баған немесе жанр таңдаңыз.")
    st.stop()

# ------------------------------------------------------------------ data pipeline
df, rep = cached_clean(df_raw, track_col, artist_col, genre_col, tuple(text_cols), use_genre, gs, ns)
if len(df) < 3:
    st.error("Тазалаудан кейін деректер жеткіліксіз. Баған таңдауды тексеріңіз.")
    st.stop()
try:
    emb, X = cached_embed(tuple(df["_doc"]), method, max_features, ngram_max)
    emb_t, X_t = cached_embed(tuple(df["_doc"]), "TF-IDF", max_features, ngram_max)
except ValueError as e:
    st.error(f"Мәтіннен сөздік құру мүмкін болмады: {e}")
    st.stop()

has_genre = genre_col != ml.NO_GENRE
df = df.copy()
df["label"] = df[track_col].astype(str) + " — " + df[artist_col].astype(str)

ev = df[df["_doc_eval"] != ""]
if has_genre:
    ev = ev[ev[genre_col] != ml.UNKNOWN]
ev = ev.reset_index(drop=True)
eval_ok = has_genre and ev[genre_col].nunique() >= 2 and len(ev) >= 12


def get_eval():
    return cached_eval(tuple(ev["_doc_eval"]), tuple(ev[genre_col]), test_pct / 100, int(seed),
                       k_eval, max_features, ngram_max)


def grouped_bar(table, metrics, title):
    fig, ax = ui.new_fig(7.2, 3.6, title)
    n = len(table)
    w = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        ax.bar(np.arange(n) + i * w, table[m], w, label=m, color=ui.PALETTE[i % len(ui.PALETTE)])
    ax.set_xticks(np.arange(n) + w * (len(metrics) - 1) / 2)
    ax.set_xticklabels([textwrap.fill(s, 14) for s in table["Model"]], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.legend(ncol=len(metrics), fontsize=8, loc="upper left")
    return fig


def analysis_text(res, k):
    rt = res["ret_table"].set_index("Model")
    pk = f"Precision@{k}"
    base = rt.loc[ml.RET_MODELS[0], pk]
    cand = rt.drop(index=ml.RET_MODELS[0])
    best = cand[pk].idxmax()
    bv = cand.loc[best, pk]
    lift = f", ×{bv / base:.1f}" if base > 0 else ""

    def cmp(a, b, na, nb):
        d = rt.loc[a, pk] - rt.loc[b, pk]
        if abs(d) < 0.02:
            return f"{na} мен {nb} арасындағы айырмашылық шамалы ({d:+.3f})"
        return f"{na} {nb}-тен {'жоғары' if d > 0 else 'төмен'} ({d:+.3f})"

    s1 = (f"<b>Ұсыныс модельдері.</b> Ең жоғары {pk} — <b>{best}</b> ({bv:.3f}); "
          f"кездейсоқ базалық модельде {base:.3f} (+{bv - base:.3f}{lift}). "
          f"{cmp(ml.RET_MODELS[2], ml.RET_MODELS[1], 'TF-IDF', 'BoW')}; "
          f"{cmp(ml.RET_MODELS[3], ml.RET_MODELS[2], 'LSA', 'TF-IDF')}.")
    ct = res["clf_table"].set_index("Model")
    cc = ct.drop(index=ml.CLF_MODELS[0])
    cb = cc["F1 (macro)"].idxmax()
    s2 = (f"<b>Жанрды болжау.</b> Ең жақсы модель — <b>{cb}</b>: F1(macro) = {cc.loc[cb, 'F1 (macro)']:.3f}, "
          f"Accuracy = {cc.loc[cb, 'Accuracy']:.3f}. Базалық модельде (ең жиі класс) "
          f"Accuracy = {ct.loc[ml.CLF_MODELS[0], 'Accuracy']:.3f}, "
          f"F1(macro) = {ct.loc[ml.CLF_MODELS[0], 'F1 (macro)']:.3f}.")
    s3 = (f"Тест жиыны {len(res['te'])} әннен тұрады: аз айырмашылықтар кездейсоқ болуы мүмкін, "
          f"сондықтан нәтижені үлкен датасетте және әртүрлі random_state-пен қайталап тексерген дұрыс.")
    return "<br>".join([s1, s2, s3])


# ------------------------------------------------------------------ tabs
t_rec, t_eda, t_cmp, t_err, t_about = st.tabs(
    ["🔎 Ұсыныс", "🧹 Деректер және EDA", "⚖️ Модельдерді салыстыру", "📉 Бағалау және қателер", "ℹ️ Жоба туралы"])

# ============================================================ 1. RECOMMENDATIONS
with t_rec:
    c1, c2 = st.columns([2, 1])
    mode = c1.radio("Режим", ["Ән бойынша", "Сипаттама бойынша"], horizontal=True)
    n = c2.slider("Ұсыныс саны", 3, 20, 8)

    def to_items(recs):
        return [{"title": df.at[i, track_col], "artist": df.at[i, artist_col],
                 "genre": df.at[i, genre_col] if has_genre else "", "score": s, "rank": r + 1}
                for r, (i, s) in enumerate(recs)]

    recs = []
    if mode == "Ән бойынша":
        choice = st.selectbox("Әнді таңдаңыз", df["label"].tolist())
        idx = int(df.index[df["label"] == choice][0])
        recs = ml.recommend(X, idx, n)
        st.markdown(ui.section(f"«{choice}» әніне ұқсас"), unsafe_allow_html=True)
    else:
        q = st.text_input("Көңіл-күй / сипаттама (мәтін тілінде)", "sad slow piano romantic")
        if q.strip():
            recs = ml.recommend_query(emb, X, q, n)
            if not recs:
                st.info("Сәйкестік табылмады, басқа сөздер қолданып көріңіз.")
        st.markdown(ui.section("Сұранысқа сәйкес әндер"), unsafe_allow_html=True)
    if recs:
        st.markdown(ui.track_cards(to_items(recs)), unsafe_allow_html=True)
    st.caption(f"Қолданылған модель: {method} + cosine similarity")

# ============================================================ 2. DATA + EDA
with t_eda:
    st.markdown(ui.section("1 · Деректерді тазалау"), unsafe_allow_html=True)
    filled_total = sum(v[0] for v in rep["filled"].values())
    c = st.columns(4)
    card(c[0], "Бастапқы жолдар", rep["rows_before"])
    card(c[1], "Таза жолдар", rep["rows_after"], f"{rep['rows_before'] - rep['rows_after']} жол алынды")
    card(c[2], "Дубликаттар", rep["dropped_duplicates"], "track + artist бойынша")
    card(c[3], "Өңделген бос мәндер", filled_total)

    steps = [("Бастапқы деректер", rep["rows_before"]),
             ("Ән атауы жоқ жолдар алынды", rep["dropped_no_track"]),
             ("Дубликаттар алынды", rep["dropped_duplicates"]),
             ("Жанры жоқ жолдар алынды", rep["dropped_no_genre"]),
             ("Сандық бос мәнді жолдар алынды", rep["dropped_numeric"]),
             ("Бос құжат (мәтін де, жанр да жоқ) алынды", rep["dropped_empty_doc"])]
    steps = [(a, b) for j, (a, b) in enumerate(steps) if j == 0 or b > 0]
    steps.append(("Қалған жолдар", rep["rows_after"]))
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown(ui.html_table(pd.DataFrame(steps, columns=["Қадам", "Жолдар"])), unsafe_allow_html=True)

    st.markdown(ui.section("2 · Жетіспейтін мәндер (missing values)"), unsafe_allow_html=True)
    mb, ma = rep["missing_before"], rep["missing_after"]
    miss = pd.DataFrame({
        "Баған": [str(c_) for c_ in mb.index],
        "Бос мән (алдында)": mb.values,
        "Өңдеу тәсілі": [rep["filled"].get(c_, (0, "—"))[1] if mb[c_] > 0 else "—" for c_ in mb.index],
        "Бос мән (кейін)": [int(ma.get(c_, 0)) for c_ in mb.index],
    })
    st.markdown(ui.html_table(miss, max_rows=40), unsafe_allow_html=True)
    st.markdown(ui.note("<b>Ескерту.</b> Жанр атаулары кіші әріпке келтірілді (Pop = pop). "
                        "Бағалауда «unknown» жанрлы әндер қатыспайды."), unsafe_allow_html=True)

    st.markdown(ui.section("3 · Статистикалық талдау"), unsafe_allow_html=True)
    num_orig = [c_ for c_ in df.select_dtypes(include="number").columns
                if c_ not in ("n_words", "n_chars") and not str(c_).startswith("_")]
    stat_cols = ["n_words", "n_chars"] + num_orig
    desc = df[stat_cols].describe().T
    desc["skew"] = df[stat_cols].skew()
    desc = desc.reset_index().rename(columns={"index": "Белгі"})
    st.markdown(ui.html_table(desc[["Белгі", "count", "mean", "std", "min", "50%", "max", "skew"]], digits=2),
                unsafe_allow_html=True)
    q1, q3 = df["n_words"].quantile([.25, .75])
    iqr = q3 - q1
    n_out = int(((df["n_words"] < q1 - 1.5 * iqr) | (df["n_words"] > q3 + 1.5 * iqr)).sum())
    st.markdown(ui.note(f"<b>Шығарындылар (IQR):</b> сөз саны бойынша {n_out} ән; "
                        f"орташа сөз саны {df['n_words'].mean():.1f}, медиана {df['n_words'].median():.0f}."),
                unsafe_allow_html=True)

    if has_genre:
        gd = df[genre_col].value_counts().rename_axis("Жанр").reset_index(name="Әндер саны")
        gd["Үлесі, %"] = (gd["Әндер саны"] / gd["Әндер саны"].sum() * 100).round(1)
        ga, gb = st.columns(2)
        ga.markdown(ui.html_table(gd, max_rows=12, digits=1), unsafe_allow_html=True)
        top_art = df[artist_col].value_counts().head(8).rename_axis("Орындаушы").reset_index(name="Әндер саны")
        gb.markdown(ui.html_table(top_art), unsafe_allow_html=True)

    st.markdown(ui.section("4 · Визуализация"), unsafe_allow_html=True)
    va, vb = st.columns(2)
    if has_genre:
        with va:
            vc = df[genre_col].value_counts().head(12)
            fig, ax = ui.new_fig(title="Жанрлар бойынша таралуы")
            ax.bar(vc.index, vc.values, color=ui.mpl_colors(len(vc)))
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
            show(fig)
    with vb:
        fig, ax = ui.new_fig(title="Мәтін ұзындығы (сөз саны)")
        ax.hist(df["n_words"], bins=min(30, max(5, df["n_words"].nunique())), color=T["accent"])
        ax.axvline(df["n_words"].median(), color=T["accent2"], lw=2, label="медиана")
        ax.legend()
        show(fig)

    vc_, vd = st.columns(2)
    if has_genre:
        with vc_:
            top_g = df[genre_col].value_counts().head(8).index.tolist()
            data = [df.loc[df[genre_col] == g, "n_words"].values for g in top_g]
            fig, ax = ui.new_fig(title="Сөз саны · жанр бойынша (boxplot)")
            bp = ax.boxplot(data, patch_artist=True)
            ax.set_xticklabels(top_g)
            for patch, colr in zip(bp["boxes"], ui.mpl_colors(len(data))):
                patch.set_facecolor(colr)
                patch.set_alpha(.75)
            for med in bp["medians"]:
                med.set_color(T["text"])
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
            show(fig)
    with vd:
        w = np.asarray(X_t.mean(axis=0)).ravel()
        terms = emb_t.vec.get_feature_names_out()
        top = pd.Series(w, index=terms).nlargest(12)[::-1]
        fig, ax = ui.new_fig(title="Ең жоғары TF-IDF салмақты сөздер")
        ax.barh(top.index, top.values, color=T["accent"])
        show(fig)

    ve, vf = st.columns(2)
    with ve:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(df), min(300, len(df)), replace=False)
        S = cosine_similarity(X_t[sample])
        tri = S[np.triu_indices_from(S, k=1)]
        fig, ax = ui.new_fig(title="Әндер арасындағы ұқсастық үлестірімі")
        ax.hist(tri, bins=40, color=T["accent2"])
        ax.set_xlabel("cosine similarity")
        show(fig)
    if len(num_orig) >= 1:
        with vf:
            corr = df[stat_cols].corr()
            fig, ax = ui.new_fig(title="Корреляция матрицасы")
            cmap = LinearSegmentedColormap.from_list("t", [T["card"], T["accent"]])
            ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
            ax.set_xticks(range(len(stat_cols)))
            ax.set_xticklabels(stat_cols, rotation=40, ha="right")
            ax.set_yticks(range(len(stat_cols)))
            ax.set_yticklabels(stat_cols)
            ax.grid(False)
            for a in range(len(stat_cols)):
                for b in range(len(stat_cols)):
                    ax.text(b, a, f"{corr.values[a, b]:.2f}", ha="center", va="center", color=T["text"], fontsize=8)
            show(fig)

    st.markdown(ui.note(f"<b>Сөздік көлемі:</b> {len(emb_t.vec.get_feature_names_out())} сөз. "
                        f"<b>Әндер:</b> {len(df)}, <b>орындаушылар:</b> {df[artist_col].nunique()}."),
                unsafe_allow_html=True)

# ============================================================ 3. COMPARISON
with t_cmp:
    if not eval_ok:
        st.info("Бағалау үшін Genre бағанын таңдаңыз: кемінде 2 жанр және 12 ән (жанры белгілі) қажет.")
    else:
        res = get_eval()
        c = st.columns(4)
        card(c[0], "Train", len(res["tr"]), "каталог / оқыту")
        card(c[1], "Test", len(res["te"]), f"{test_pct}% · random_state={int(seed)}")
        card(c[2], "Жанрлар", ev[genre_col].nunique())
        card(c[3], "K", k_eval, "Precision@K")
        st.markdown(ui.note("<b>Қалай бағаланады.</b> Деректер train/test-ке бөлінеді (мүмкін болса stratified). "
                            "Векторлаушы тек train-де оқытылады. Ұсыныс үшін тест әні — сұраныс, train — каталог; "
                            "ұсынылған ән сұраныспен бір жанрда болса «релевантты» деп саналады. "
                            "Жанр мәтінге қосылмайды (data leakage жоқ)."), unsafe_allow_html=True)

        st.markdown(ui.section("A · Ұсыныс модельдерін салыстыру"), unsafe_allow_html=True)
        rt = res["ret_table"]
        rb = [c_ for c_ in rt.columns if c_ not in ("Model", "Time, s")]
        st.markdown(ui.html_table(rt, best_cols=rb), unsafe_allow_html=True)
        show(grouped_bar(rt, rb, f"Ұсыныс сапасы (K={k_eval})"))

        st.markdown(ui.section("B · Жанрды болжау (жіктеу) модельдерін салыстыру"), unsafe_allow_html=True)
        ct = res["clf_table"]
        cb = [c_ for c_ in ct.columns if c_ not in ("Model", "Time, s")]
        st.markdown(ui.html_table(ct, best_cols=cb), unsafe_allow_html=True)
        show(grouped_bar(ct, ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"],
                         "Жіктеу метрикалары (тест жиыны)"))

        st.markdown(ui.section("C · Салыстырмалы талдау"), unsafe_allow_html=True)
        st.markdown(ui.note(analysis_text(res, k_eval)), unsafe_allow_html=True)

# ============================================================ 4. EVALUATION + ERRORS
with t_err:
    if not eval_ok:
        st.info("Бағалау үшін Genre бағанын таңдаңыз.")
    else:
        res = get_eval()
        te = res["te"]
        st.markdown(ui.section("1 · Жіктеу моделінің қателері"), unsafe_allow_html=True)
        names = ml.CLF_MODELS[1:]
        f1 = res["clf_table"].set_index("Model").loc[names, "F1 (macro)"]
        clf_name = st.selectbox("Модель", names, index=names.index(f1.idxmax()))
        pred = res["clf_pred"][clf_name]
        y_te = res["y_te"]
        cm, crep, conf = ml.error_analysis(y_te, pred, res["classes"])

        ea, eb = st.columns(2)
        with ea:
            fig, ax = ui.new_fig(5.4, 4.4, f"Confusion matrix · {clf_name}")
            cmap = LinearSegmentedColormap.from_list("t", [T["card"], T["accent"]])
            ax.imshow(cm, cmap=cmap)
            cl = res["classes"]
            ax.set_xticks(range(len(cl)))
            ax.set_xticklabels(cl, rotation=45, ha="right")
            ax.set_yticks(range(len(cl)))
            ax.set_yticklabels(cl)
            ax.set_xlabel("Болжам")
            ax.set_ylabel("Нақты")
            ax.grid(False)
            mx = cm.max() if cm.max() > 0 else 1
            for a in range(len(cl)):
                for b in range(len(cl)):
                    ax.text(b, a, int(cm[a, b]), ha="center", va="center", fontsize=9,
                            color="#FFFFFF" if cm[a, b] > mx / 2 else T["text"])
            show(fig)
        with eb:
            st.markdown("**Класс бойынша метрикалар**")
            crep = crep.rename(columns={"precision": "Precision", "recall": "Recall",
                                        "f1-score": "F1", "support": "Support"})
            st.markdown(ui.html_table(crep, best_cols=["F1"], digits=2), unsafe_allow_html=True)
            if len(conf):
                st.markdown("<div style='height:10px'></div>**Жиі шатасатын жұптар**", unsafe_allow_html=True)
                cshow = conf.rename(columns={"true": "Нақты", "pred": "Болжам", "count": "Рет"})
                st.markdown(ui.html_table(cshow, max_rows=6), unsafe_allow_html=True)

        wrong = pred != y_te
        st.markdown(ui.note(f"<b>Қате болжамдар:</b> {int(wrong.sum())} / {len(y_te)} "
                            f"({wrong.mean() * 100:.1f}%)."), unsafe_allow_html=True)
        if wrong.any():
            rows = ev.iloc[te[wrong]]
            mis = pd.DataFrame({
                "Ән": rows[track_col].values, "Орындаушы": rows[artist_col].values,
                "Нақты жанр": y_te[wrong], "Болжам": pred[wrong],
                "Мәтін": [t[:70] + ("…" if len(t) > 70 else "") for t in rows["_doc_eval"].values]})
            st.markdown(ui.html_table(mis, max_rows=15), unsafe_allow_html=True)

        nw = ev.iloc[te]["n_words"].values
        short = nw <= np.median(nw)
        if short.any() and (~short).any():
            lt = pd.DataFrame({
                "Топ": ["Қысқа мәтін (≤ медиана)", "Ұзын мәтін (> медиана)"],
                "Әндер": [int(short.sum()), int((~short).sum())],
                "Қате үлесі": [float(wrong[short].mean()), float(wrong[~short].mean())]})
            st.markdown("<div style='height:10px'></div>**Қате үлесі мәтін ұзындығына байланысты**",
                        unsafe_allow_html=True)
            st.markdown(ui.html_table(lt), unsafe_allow_html=True)

        st.markdown(ui.section("2 · Ұсыныс жүйесінің қателері"), unsafe_allow_html=True)
        k = res["k"]
        pk = f"Precision@{k}"
        rt = res["ret_table"].set_index("Model")
        best_ret = rt.drop(index=ml.RET_MODELS[0])[pk].idxmax()
        det = res["ret_detail"][best_ret]
        tr = res["tr"]
        valid = det["valid"]
        gq = pd.DataFrame({"genre": y_te[valid], "p": det["prec"][valid]})
        pg = gq.groupby("genre")["p"].mean().sort_values()
        fig, ax = ui.new_fig(6.4, 0.45 * len(pg) + 1.4, f"{pk} жанр бойынша · {best_ret}")
        ax.barh(pg.index, pg.values, color=T["accent"])
        ax.set_xlim(0, 1)
        show(fig)

        fail = np.where(valid & (det["prec"] == 0))[0]
        st.markdown(ui.note(f"<b>Ешқандай релевантты ұсыныс жоқ сұраныстар:</b> {len(fail)} / {int(valid.sum())}."),
                    unsafe_allow_html=True)
        if len(fail):
            rows = []
            for q in fail[:12]:
                qr = ev.iloc[te[q]]
                got = [f"{ev.iloc[tr[j]][track_col]} ({ev.iloc[tr[j]][genre_col]})" for j in det["top"][q][:3]]
                rows.append({"Сұраныс ән": qr[track_col], "Нақты жанр": qr[genre_col],
                             "Ұсынылғандар (top-3)": "; ".join(got)})
            st.markdown(ui.html_table(pd.DataFrame(rows), max_rows=12), unsafe_allow_html=True)

        st.markdown(ui.section("3 · Модельдің шектеулері"), unsafe_allow_html=True)
        lim = [
            f"Тест жиыны шағын ({len(te)} ән), сондықтан метрикалар тұрақсыз; random_state өзгерсе нәтиже ауытқиды.",
            "Релевантты ұсыныс = бірдей жанр. Бұл жуық өлшем: көңіл-күйі ұқсас, бірақ жанры басқа ән «қате» саналады.",
            "Модель тек мәтіндік сипаттамаға сүйенеді: аудио (темп, энергия), пайдаланушы тарихы мен бағалары ескерілмейді.",
            "Collaborative сигнал жоқ: жеке талғамға бейімделу мүмкін емес.",
            "Сирек жанрлар мен қысқа мәтіндер жиі қателеседі; сөздікте жоқ сөздер ескерілмейді.",
            "Бір жанрдағы әндер көп болса, модель жиі кездесетін жанрға қарай ауытқиды (class imbalance).",
        ]
        st.markdown(ui.note("<ul style='margin:0;padding-left:18px'>"
                            + "".join(f"<li>{ui.esc(s)}</li>" for s in lim) + "</ul>"),
                    unsafe_allow_html=True)

# ============================================================ 5. ABOUT
with t_about:
    st.markdown("""
**Мақсаты:** пайдаланушы таңдаған әнге (немесе сипаттамаға) ұқсас музыканы ұсыну.

**Әдіс (content-based filtering):**
1. Деректерді тазалау: бос мәндер, дубликаттар, жанр атауларын біріздендіру.
2. Мәтінді сандық векторға айналдыру: **BoW**, **TF-IDF**, **TF-IDF + SVD (LSA)**.
3. **Cosine similarity** арқылы әндердің ұқсастығын есептеу.
4. Ұқсастығы жоғары Top-N әнді ұсыну.

**Салыстырылатын модельдер:**
- Ұсыныс: Random (базалық) · BoW · TF-IDF · LSA — Precision@K, Recall@K, HitRate@K, MRR.
- Жанрды болжау: Majority class (базалық) · Logistic Regression · Linear SVM · Naive Bayes — Accuracy, Precision, Recall, F1.

**Стек:** Python, pandas, scikit-learn, matplotlib, Streamlit.
""")
