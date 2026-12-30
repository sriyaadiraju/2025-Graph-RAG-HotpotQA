# compare plain TF-IDF retrieval vs graph retrieval on HotpotQA
# metric: did we find BOTH supporting paragraphs in the top k? (multi-hop needs both)
# usage: python evaluate.py
import json
import itertools

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

import graphrag as G

qs = G.load_questions()
titles, texts = G.build_corpus(qs)
graph = G.build_graph(titles, texts)
print(f"{len(qs)} questions, {len(titles)} paragraphs, {graph.number_of_edges()} edges")
r = G.Retriever(titles, texts, graph)
idx = {t: i for i, t in enumerate(titles)}

# first 300 questions to tune the graph settings, last 700 to report
tune, test = qs[:300], qs[300:]


def both_found(q, ids):
    gold = {idx[t] for t in q["supporting_titles"]}
    return gold <= set(ids)


def recall(questions, fn, k):
    return float(np.mean([both_found(q, fn(q["question"], k)) for q in questions]))


best = None
for n_seeds, alpha in itertools.product([2, 3, 5], [0.25, 0.5, 1.0]):
    sc = recall(tune, lambda qq, k: r.graph_search(qq, k, n_seeds, alpha), 5)
    if best is None or sc > best[0]:
        best = (sc, n_seeds, alpha)
_, N_SEEDS, ALPHA = best
print(f"tuned on 300 questions: n_seeds={N_SEEDS}, alpha={ALPHA}")


def graph_fn(qq, k):
    return r.graph_search(qq, k, N_SEEDS, ALPHA)


# ablation: same search but with no edges, only the "page named in the question" boost
no_edges = nx.DiGraph()
no_edges.add_nodes_from(graph.nodes)
r_ne = G.Retriever(titles, texts, no_edges)


def no_edge_fn(qq, k):
    return r_ne.graph_search(qq, k, N_SEEDS, ALPHA)


results = {"settings": {"n_seeds": N_SEEDS, "alpha": ALPHA, "test_questions": len(test)}}
for k in [2, 5, 10]:
    results[f"top{k}"] = {}
    for name, fn in [("TF-IDF", r.tfidf), ("Graph RAG, no edges", no_edge_fn), ("Graph RAG", graph_fn)]:
        row = {"all": recall(test, fn, k)}
        for t in ["bridge", "comparison"]:
            row[t] = recall([q for q in test if q["type"] == t], fn, k)
        results[f"top{k}"][name] = {a: round(b, 4) for a, b in row.items()}
        print(f"top {k:2d}  {name:20s}  both found: {row['all']:.3f}  (bridge {row['bridge']:.3f}, comparison {row['comparison']:.3f})")

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# bar chart
ks = [2, 5, 10]
x = np.arange(len(ks))
plt.figure(figsize=(7, 4))
w = 0.27
for i, name in enumerate(["TF-IDF", "Graph RAG, no edges", "Graph RAG"]):
    vals = [results[f"top{k}"][name]["all"] for k in ks]
    plt.bar(x + (i - 1) * w, vals, w, label=name)
    for xi, v in zip(x, vals):
        plt.text(xi + (i - 1) * w, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
plt.xticks(x, [f"top {k}" for k in ks])
plt.ylabel("both supporting paragraphs found")
plt.title(f"Retrieval on {len(test)} HotpotQA questions")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig("retrieval_results.png", dpi=120)
