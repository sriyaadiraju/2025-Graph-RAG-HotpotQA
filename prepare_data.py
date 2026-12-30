# make data/hotpot_dev_1000.jsonl from the HotpotQA dev set (distractor setting)
# download first: https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet
# usage: python prepare_data.py validation-00000-of-00001.parquet
import sys
import json

import pandas as pd

d = pd.read_parquet(sys.argv[1])
d = d.sample(n=1000, random_state=42).reset_index(drop=True)
with open("data/hotpot_dev_1000.jsonl", "w") as f:
    for r in d.itertuples():
        f.write(json.dumps({
            "id": r.id, "question": r.question, "answer": r.answer, "type": r.type,
            "supporting_titles": sorted(set(r.supporting_facts["title"].tolist())),
            "context": [{"title": t, "text": "".join(s)} for t, s in zip(r.context["title"].tolist(), r.context["sentences"])],
        }) + "\n")
print("saved data/hotpot_dev_1000.jsonl")
