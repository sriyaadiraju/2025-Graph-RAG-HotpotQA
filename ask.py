# ask a question: graph retrieval finds the paragraphs, LLM (Replicate) writes the answer
# without REPLICATE_API_TOKEN it just shows the retrieved paragraphs
# usage: python ask.py "Which country is the director of Ed Wood from?"
#        python ask.py --example 5      (a question from the dataset, with its real answer)
import os
import sys

import matplotlib.pyplot as plt
import networkx as nx

import graphrag as G

LLM_MODEL = "meta/meta-llama-3-8b-instruct"


def llm_answer(question, paragraphs):
    if not os.environ.get("REPLICATE_API_TOKEN"):
        return None
    import replicate
    context = "\n\n".join(f"[{t}] {x}" for t, x in paragraphs)
    prompt = ("Answer the question using only the context. Keep it short, a few words if possible.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    out = replicate.run(LLM_MODEL, input={"prompt": prompt, "max_new_tokens": 50, "temperature": 0})
    return "".join(out).strip()


def draw(r, ids, question, path="example_graph.png"):
    # retrieved paragraphs + the links between them
    sub = r.graph.subgraph(ids)
    labels = {i: r.titles[i] for i in ids}
    plt.figure(figsize=(8, 5))
    pos = nx.spring_layout(sub, seed=1, k=1.5)
    nx.draw_networkx(sub, pos, labels=labels, node_color="#9ecae1", node_size=1800, font_size=8, arrowsize=15)
    plt.title(question if len(question) < 90 else question[:87] + "...", fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)


if __name__ == "__main__":
    qs = G.load_questions()
    titles, texts = G.build_corpus(qs)
    r = G.Retriever(titles, texts, G.build_graph(titles, texts))

    gold = None
    if len(sys.argv) > 2 and sys.argv[1] == "--example":
        q = qs[int(sys.argv[2])]
        question, gold = q["question"], q["answer"]
    else:
        question = " ".join(sys.argv[1:]) or input("Question: ")

    ids = r.graph_search(question, k=5, n_seeds=3, alpha=0.5)
    print("Q:", question)
    print("\nretrieved:")
    for i in ids:
        print(f" - {titles[i]}: {texts[i][:120]}...")
    hops = r.path(ids)
    if hops:
        print("\nlinks between them:")
        for a, b in hops:
            print(f" - {a} -> mentions -> {b}")

    ans = llm_answer(question, [(titles[i], texts[i]) for i in ids])
    if ans:
        print("\nanswer:", ans)
    if gold:
        print("real answer:", gold)
    draw(r, ids, question)
