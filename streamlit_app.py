import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib import font_manager
from wordcloud import WordCloud

st.set_page_config(page_title="Thesis Explorer", layout="wide")

DATA = Path(__file__).parent / "app_data"

INK = "#2B2118"
PAPER = "#F6F0E1"
CARD = "#FFFDF6"
LINE = "#D6C7A4"
RED = "#7A1E2C"
GREEN = "#2F5D46"
GOLD = "#B8862B"
PALE = "#CDBE9C"
COLORS = ["#7A1E2C", "#2F5D46", "#B8862B", "#2C4A6E", "#6B3E66", "#3E7C78",
          "#A0522D", "#6B7A2F", "#5B6470", "#B5656B", "#8C6A3F", "#4F3B2F"]

NAMES = {"doc2vec": "doc2vec", "glove": "GloVe", "tfidf": "TF-IDF", "sbert": "Sentence-BERT"}
ALGOS = {"ward": "Ward", "kmeans": "k-means", "gmm": "Gaussian mixture", "hdbscan": "HDBSCAN"}
VERDICT_COLORS = {"model_error": RED, "debatable_label": GOLD, "interdisciplinary": GREEN}
SERIF_FONT = font_manager.findfont("DejaVu Serif")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Special+Elite&family=Caveat:wght@500&display=swap');
.card {padding: .8rem 1rem; margin-bottom: .8rem; background: #FFFDF6; border: 1px solid #D6C7A4;}
.card b, .item b {font-family: 'Special Elite', monospace; font-weight: 400;}
.item {padding: .7rem 0; border-bottom: 1px solid #D6C7A4;}
a {color: #2F5D46;}
.small {color: #6B5B45; font-size: .85rem;}
.note {font-family: 'Caveat', cursive; font-size: 1.3rem; color: #2C4A6E;}
.stamp {display: inline-block; padding: 0 6px; margin-right: 6px; font-size: .75rem;
        text-transform: uppercase; border: 1px solid currentColor;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    docs = pd.read_parquet(DATA / "docs.parquet")
    docs["Decade"] = docs["Decade"].astype(str)
    metrics = pd.read_csv(DATA / "metrics.csv")
    terms = pd.read_csv(DATA / "cluster_terms.csv")
    with open(DATA / "info.json") as f:
        info = json.load(f)
    return docs, metrics, terms, info


@st.cache_data
def load_cases():
    path = DATA / "error_cases.csv"
    if path.exists():
        return pd.read_csv(path).fillna("")
    return None


@st.cache_resource
def load_vectors(name):
    vectors = np.load(DATA / f"vec_{name}.npy").astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@st.cache_data
def make_word_cloud(weights, color):
    cloud = WordCloud(width=520, height=300, mode="RGBA", background_color=None, max_words=40,
                      font_path=SERIF_FONT, color_func=lambda *args, **kwargs: color, random_state=1)
    return cloud.generate_from_frequencies(weights).to_array()


def get_cluster_terms(rep, algo, k):
    rows = terms[(terms["representation"] == rep) & (terms["algorithm"] == algo)]
    if algo == "hdbscan":
        rows = rows[rows["k"].isna()]
    else:
        rows = rows[rows["k"] == k]
    return rows.sort_values("size", ascending=False)


def majority_label(cluster_col):
    in_clusters = docs[docs[cluster_col] != -1]
    labels = in_clusters.groupby(cluster_col)["ddc2"].agg(lambda s: s.value_counts().index[0])
    return docs[cluster_col].map(labels)


def card(title, details, text=""):
    st.markdown(f'<div class="card"><b>{title}</b><br><span class="small">{details}</span><br>{text}</div>',
                unsafe_allow_html=True)


def item(title, details, text=""):
    st.markdown(f'<div class="item"><b>{title}</b><br><span class="small">{details}</span><br>{text}</div>',
                unsafe_allow_html=True)


def link(url):
    if str(url).startswith("http"):
        return f' · <a href="{url}" target="_blank">EThOS record</a>'
    return ""


docs, metrics, terms, info = load_data()
cases = load_cases()
reps = info["representations"]
ks = info["ks"]
groups = sorted(docs["ddc2"].unique())
decades = sorted(docs["Decade"].unique())

st.title("Thesis Explorer", anchor=False)
st.write("Explore 8,002 British PhD theses, see how a computer groups them, "
         "and compare that with how librarians classify them.")

c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
c1.caption(f"Universities  \n**{docs['Institution'].nunique()}**")
c2.caption(f"Years  \n**{decades[0]} to {decades[-1]}**")
c3.caption(f"Library groups  \n**{len(groups)}**")

STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
             "of", "on", "or", "that", "the", "to", "with", "this", "was", "were", "has", "have"}

tab_map, tab_list, tab_game = st.tabs(["Map", "Search", "Quiz"])

with tab_map:
    left, right = st.columns([1, 3])
    rep = left.selectbox("Text representation", reps, format_func=NAMES.get)
    color_by = left.radio("Colour by", ["Library group (DDC2)", "Library group (DDC1)", "Cluster",
                                        "Agreement with library", "Decade"])
    use_clusters = color_by in ["Cluster", "Agreement with library"]
    algo = left.selectbox("Clustering algorithm", list(ALGOS), format_func=ALGOS.get, disabled=not use_clusters)
    k = None
    if algo != "hdbscan":
        k = left.select_slider("Number of clusters", ks, value=4, disabled=not use_clusters)
    decade_range = left.select_slider("Decades", decades, value=(decades[0], decades[-1]))
    dot_size = left.slider("Dot size", 2, 9, 4)

    if algo == "hdbscan":
        cluster_col = f"cl_{rep}_hdbscan"
    else:
        cluster_col = f"cl_{rep}_{algo}_{k}"
    cluster_terms = get_cluster_terms(rep, algo, k)
    cluster_names = {}
    for row in cluster_terms.itertuples():
        cluster_names[row.cluster] = " · ".join(w.strip() for w in row.terms.split(",")[:3])

    if color_by == "Library group (DDC2)":
        labels = docs["ddc2"]
    elif color_by == "Library group (DDC1)":
        labels = docs["ddc1"]
    elif color_by == "Decade":
        labels = docs["Decade"]
    elif color_by == "Cluster":
        labels = docs[cluster_col].map(lambda c: "noise" if c == -1 else f"{c}: {cluster_names.get(c, '')}")
    else:
        same = majority_label(cluster_col) == docs["ddc2"]
        labels = pd.Series(np.where(same, "agrees", "disagrees"), index=docs.index)
        labels[docs[cluster_col] == -1] = "noise"

    color_of = {}
    if color_by == "Cluster":
        for c in docs[cluster_col].unique():
            if c != -1:
                color_of[f"{c}: {cluster_names.get(c, '')}"] = COLORS[c % len(COLORS)]
    else:
        for i, label in enumerate(sorted(labels.unique())):
            color_of[label] = COLORS[i % len(COLORS)]
    color_of["noise"] = PALE
    color_of["agrees"] = PALE
    color_of["disagrees"] = RED

    first = decades.index(decade_range[0])
    last = decades.index(decade_range[1])
    visible = docs["Decade"].isin(decades[first:last + 1])
    x = docs[f"x_{rep}"]
    y = docs[f"y_{rep}"]

    fig = go.Figure()
    if (~visible).any():
        fig.add_trace(go.Scattergl(x=x[~visible], y=y[~visible], mode="markers", name="other decades",
                                   marker=dict(size=dot_size, color="#E6DCC6"), hoverinfo="skip"))
    for label in sorted(labels.unique()):
        part = docs[(labels == label) & visible]
        if len(part) == 0:
            continue
        fig.add_trace(go.Scattergl(
            x=part[f"x_{rep}"], y=part[f"y_{rep}"], mode="markers", name=f"{label} ({len(part)})",
            marker=dict(size=dot_size, color=color_of[label], opacity=0.8),
            text=part["Title"], customdata=part[["Institution", "Decade", "key_terms"]],
            hovertemplate="<b>%{text}</b><br>%{customdata[0]}, %{customdata[1]}<br><i>%{customdata[2]}</i><extra></extra>"))

    if color_by == "Cluster":
        for c, name in cluster_names.items():
            in_cluster = docs[cluster_col] == c
            if in_cluster.sum() > 20:
                fig.add_annotation(x=x[in_cluster].median(), y=y[in_cluster].median(), text=name, showarrow=False,
                                   font=dict(color=INK, size=13), bgcolor=CARD, bordercolor=LINE)

    if color_by == "Agreement with library" and cases is not None:
        reviewed = docs[docs["doc_id"].astype(str).isin(cases["doc_id"].astype(str))]
        fig.add_trace(go.Scatter(x=reviewed[f"x_{rep}"], y=reviewed[f"y_{rep}"], mode="markers", name="reviewed by hand",
                                 marker=dict(size=13, symbol="diamond", color=GOLD, line=dict(color="white", width=1)),
                                 text=reviewed["Title"], hovertemplate="<b>%{text}</b><extra></extra>"))

    fig.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      legend=dict(itemsizing="constant"), font=dict(color=INK))
    right.plotly_chart(fig, width="stretch")
    if color_by == "Agreement with library":
        share = (labels == "disagrees").mean()
        right.caption(f"For {share:.0%} of theses, the most common library group in their cluster is a different one.")
    right.caption("Each dot is a thesis. Theses with similar abstracts end up close together, but the distances themselves don't mean much.")

    if use_clusters:
        st.subheader("Top words per cluster", anchor=False)
        rows = list(cluster_terms.itertuples())
        for start in range(0, len(rows), 3):
            cols = st.columns(3, gap="large")
            for col, row in zip(cols, rows[start:start + 3]):
                in_cluster = docs[docs[cluster_col] == row.cluster]
                top_groups = in_cluster["ddc2"].value_counts()
                share = top_groups.iloc[0] / len(in_cluster)
                words = [w.strip() for w in row.terms.split(",")]
                weights = {word: len(words) - j for j, word in enumerate(words)}
                with col.container(border=True):
                    st.markdown(f"**Cluster {row.cluster}**")
                    st.caption(f"{row.size:,} theses, {share:.0%} {top_groups.index[0]}")
                    st.image(make_word_cloud(weights, COLORS[row.cluster % len(COLORS)]))

@st.cache_resource
def load_tfidf():
    with open(DATA / "tfidf_vocab.json") as f:
        vocab = json.load(f)
    word_index = {word: i for i, word in enumerate(vocab)}
    idf = np.load(DATA / "tfidf_idf.npy")
    svd = np.load(DATA / "tfidf_svd.npy").astype(np.float32)
    return word_index, idf, svd


def text_to_vector(text):
    word_index, idf, svd = load_tfidf()
    words = []
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in STOPWORDS:
            continue
        if word not in word_index and word.endswith("s") and word[:-1] in word_index:
            word = word[:-1]
        words.append(word)
    tokens = words + [a + "_" + b for a, b in zip(words, words[1:])]
    counts = Counter(t for t in tokens if t in word_index)
    if not counts:
        return None
    vector = np.zeros(len(word_index), dtype=np.float32)
    for word, n in counts.items():
        vector[word_index[word]] = (1 + np.log(n)) * idf[word_index[word]]
    vector = vector / np.linalg.norm(vector)
    reduced = svd @ vector
    return reduced / np.linalg.norm(reduced)


with tab_list:
    query = st.text_area("Topic or abstract", height=120,
                         placeholder="e.g. land charters of medieval monasteries")
    f1, f2 = st.columns([3, 1])
    group_filter = f1.multiselect("Library group", groups)
    n_results = f2.slider("How many results", 5, 30, 10)

    results = []
    scores = None
    if query.strip():
        query_vector = text_to_vector(query)
        if query_vector is not None:
            scores = load_vectors("tfidf") @ query_vector
            if group_filter:
                scores = np.where(docs["ddc2"].isin(group_filter), scores, -1)
            results = list(np.argsort(-scores)[:n_results])

    if "Abstract" in docs.columns:
        abstract_col = "Abstract"
    else:
        abstract_col = "abstract_snippet"

    if not query.strip():
        st.write("Type a topic or paste an abstract above. The closest theses show up here.")
    elif not results:
        st.warning("None of these words are in the theses' vocabulary, so there is nothing to compare. Try more general words.")
    else:
        found = docs.iloc[results].copy()
        found["similarity"] = scores[results].round(3)
        for row in found.itertuples():
            item(row.Title,
                 f"{row.Institution}, {row.Decade} · {row.ddc2} · similarity {row.similarity:.3f}{link(row.EThOS_URL)}",
                 f"<i>{row.key_terms}</i>")
            with st.expander("Abstract"):
                text = getattr(row, abstract_col)
                if len(text) >= 1200:
                    text = text + "…"
                st.write(text)
        columns = ["doc_id", "Title", "Institution", "Decade", "ddc2", "EThOS_URL", "similarity"]
        st.download_button("Download the list (CSV)", found[columns].to_csv(index=False), "reading_list.csv", "text/csv")

# Quiz
def model_guess(i):
    vectors = load_vectors("doc2vec")
    sims = vectors @ vectors[i]
    sims[i] = -1
    nearest = np.argsort(-sims)[:15]
    votes = docs["ddc2"].iloc[nearest].value_counts()
    return votes.index[0], int(votes.iloc[0])


def new_thesis():
    game = st.session_state.game
    for _ in range(200):
        i = int(np.random.randint(len(docs)))
        guess, n_votes = model_guess(i)
        truth = docs["ddc2"].iloc[i]
        if not game["hard"]:
            break
        if guess != truth or n_votes < 9:
            break
    game["thesis"] = i
    game["guess"] = guess
    game["votes"] = n_votes
    game["answer"] = None


if "game" not in st.session_state:
    st.session_state.game = {"thesis": None, "hard": False, "answer": None,
                             "you": 0, "model": 0, "rounds": 0}

with tab_game:
    game = st.session_state.game
    hard = st.toggle("Hard mode", help="Only theses where the model is wrong or unsure")
    if game["thesis"] is None or game["hard"] != hard:
        game["hard"] = hard
        new_thesis()

    s1, s2, s3 = st.columns(3)
    s1.metric("You", game["you"])
    s2.metric("Model", game["model"])
    s3.metric("Rounds", game["rounds"])

    row = docs.iloc[game["thesis"]]
    truth = row["ddc2"]
    st.subheader(row["Title"], anchor=False)
    st.caption(f"{row['Institution']}, {row['Decade']}")
    text = row[abstract_col]
    if len(text) >= 1200:
        text = text + "…"
    st.write(text)

    choice = st.radio("Which library group is this thesis filed under?", groups,
                      index=None, key=f"choice_{game['thesis']}")
    with st.container(horizontal=True, gap="small"):
        check = st.button("Check", disabled=choice is None or game["answer"] is not None)
        next_one = st.button("Next thesis")

    if check:
        game["answer"] = choice
        game["rounds"] += 1
        if choice == truth:
            game["you"] += 1
        if game["guess"] == truth:
            game["model"] += 1
        st.rerun()

    if next_one:
        new_thesis()
        st.rerun()

    if game["answer"] is not None:
        if game["answer"] == truth:
            st.success(f"Correct. The library filed it under {truth}.")
        else:
            st.error(f"Not this time. The library filed it under {truth}.")
        st.write(f"The model guessed {game['guess']}: {game['votes']} of the 15 most similar theses are in that group.")