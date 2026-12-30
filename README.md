# 2025 Graph RAG on HotpotQA

A simple graph RAG: Wikipedia paragraphs become a graph (paragraph A links to B when A mentions B's title), and retrieval follows those links. Tested on multi-hop questions, where the answer needs **two** paragraphs and the second one often doesn't share words with the question.

> *"When was the game, in which Drew Gehling voices Gord, released for PlayStation 2?"*
> Step 1: find **Drew Gehling** (he voices Gord in *Bully*). Step 2: hop to **Bully (video game)** for the release date.
> Keyword search finds Drew Gehling but misses Bully. The graph follows the link.

![example](example_graph.png)

## How it works
```
question -> TF-IDF finds the 3 best seed paragraphs
         -> follow graph edges from the seeds (pages they mention / pages that mention them)
         -> neighbor score = its own match + 0.5 x the seed's score
         -> pages named in the question get a boost
         -> top k paragraphs -> LLM (Replicate) writes the answer
```
- **Nodes:** 9,845 Wikipedia paragraphs (one per page)
- **Edges:** 21,309 "mentions" links, built by matching page titles in the text (no LLM needed)

## Data
[HotpotQA](https://hotpotqa.github.io/) dev set, distractor setting (Yang et al., 2018), CC BY-SA 4.0.
- 1,000 random questions (`data/hotpot_dev_1000.jsonl`, made with `prepare_data.py`)
- Each question comes with 10 paragraphs (2 supporting + 8 distractors). All 1,000 questions' paragraphs go into **one shared pool**, so every search is over ~9.8k paragraphs, not 10
- 300 questions used to tune the 2 settings (number of seeds, alpha), the other **700 for the results**

## Results (700 test questions)
Metric: % of questions where **both** supporting paragraphs are in the top k (a multi-hop question can't be answered with only one).

| Method | Top 2 | Top 5 | Top 10 |
|---|---|---|---|
| TF-IDF (normal keyword RAG) | 23.6% | 48.0% | 72.0% |
| Graph RAG, no edges (title boost only) | 33.7% | 53.7% | 70.6% |
| **Graph RAG** | **39.6%** | **74.6%** | **88.6%** |

![results](retrieval_results.png)

- At top 5, graph RAG finds both paragraphs **75% of the time vs 48%** for TF-IDF
- The "no edges" row shows the gain really comes from following links (54% -> 75% at top 5), not just from matching names in the question
- Biggest gain on **bridge** questions (top 5: 42% -> 71%), where the second paragraph is only reachable through the first
- On **comparison** questions ("Were X and Y the same nationality?") both pages are named in the question, so title matching alone already gets 98% at top 5, and edges add some noise

| Top 5, by question type | TF-IDF | Graph RAG, no edges | Graph RAG |
|---|---|---|---|
| Bridge | 42.4% | 44.7% | 71.1% |
| Comparison | 75.4% | 98.3% | 91.5% |

## Limitations
- Edges come from exact title matching, so short common titles create wrong links (e.g. "Game (2016 film)" gets linked from any text with the word "game"). Using an LLM or NER to extract entities and relations would give a cleaner graph
- Retrieval is measured, the final LLM answers are not scored here

## How to run
```bash
pip install -r requirements.txt
python evaluate.py                     # results.json + retrieval_results.png
python ask.py --example 304            # a dataset question, shows retrieved paragraphs + links
python ask.py "your own question"

# optional, for the LLM answer
export REPLICATE_API_TOKEN=<your token>
```

## Files
| File | What it does |
|---|---|
| `graphrag.py` | Corpus, graph building, TF-IDF and graph retrieval |
| `evaluate.py` | Tunes on 300 questions, compares the methods on 700 |
| `ask.py` | Ask a question, see retrieved paragraphs and links, LLM answer via Replicate |
| `prepare_data.py` | Makes the 1,000 question sample from the HotpotQA dev file |
| `results.json`, `retrieval_results.png`, `example_graph.png` | Outputs |
