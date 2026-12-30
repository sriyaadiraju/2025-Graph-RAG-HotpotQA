# simple graph RAG over wikipedia paragraphs
# nodes = paragraphs (one per wikipedia page), edge A -> B if A's text mentions B's title
import re
import json

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def load_questions(path="data/hotpot_dev_1000.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f]


def build_corpus(questions):
    # all paragraphs from all questions in one pool, one per title
    docs = {}
    for q in questions:
        for p in q["context"]:
            docs.setdefault(p["title"], p["text"])
    titles = list(docs)
    return titles, [docs[t] for t in titles]


def clean_title(t):
    # "Ed Wood (film)" -> "ed wood"
    return re.sub(r"\s*\(.*?\)\s*", " ", t).strip().lower()


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_graph(titles, texts, min_len=4):
    g = nx.DiGraph()
    g.add_nodes_from(range(len(titles)))
    # index titles by first word so each text is scanned once
    by_first = {}
    for j, t in enumerate(titles):
        name = clean_title(t)
        if len(name) < min_len:   # skip tiny titles, too many false matches
            continue
        tok = tuple(tokens(name))
        if tok:
            by_first.setdefault(tok[0], []).append((tok, j))
    for i, text in enumerate(texts):
        tt = tokens(text)
        for pos, w in enumerate(tt):
            for tok, j in by_first.get(w, []):
                if j != i and tuple(tt[pos:pos + len(tok)]) == tok:
                    g.add_edge(i, j)
    return g


class Retriever:
    def __init__(self, titles, texts, graph=None):
        self.titles, self.texts, self.graph = titles, texts, graph
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        self.X = self.vec.fit_transform([f"{t}. {x}" for t, x in zip(titles, texts)])
        self.names = [clean_title(t) for t in titles]

    def scores(self, question):
        return (self.X @ self.vec.transform([question]).T).toarray().ravel()

    def tfidf(self, question, k=5):
        s = self.scores(question)
        return list(np.argsort(-s)[:k])

    def graph_search(self, question, k=5, n_seeds=3, alpha=0.5):
        # 1. seeds = best tfidf matches
        # 2. follow edges from the seeds (bridge entities)
        # 3. neighbor score = own tfidf + alpha * score of the seed that points to it
        s = self.scores(question)
        seeds = list(np.argsort(-s)[:n_seeds])
        final = s.copy()
        for sd in seeds:
            for nb in set(self.graph.successors(sd)) | set(self.graph.predecessors(sd)):
                final[nb] = max(final[nb], s[nb] + alpha * s[sd])
        # pages named in the question get a boost too
        ql = question.lower()
        for i, name in enumerate(self.names):
            if len(name) >= 4 and name in ql:
                final[i] += alpha * s.max()
        return list(np.argsort(-final)[:k])

    def path(self, ids):
        # edges between the retrieved paragraphs, to show the "hop"
        return [(self.titles[a], self.titles[b]) for a in ids for b in ids if a != b and self.graph.has_edge(a, b)]
