import os
from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()
token = os.getenv("HF_TOKEN")
assert token, "Add HF_TOKEN=... to .env (a token with write access)"
api = HfApi(token=token)
user = api.whoami()["name"]
repo_id = f"{user}/minilm-contracts-ft"
folder = "models/minilm-contracts-ft"

CARD = """---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
  - legal
  - contracts
  - retrieval
  - cuad
---

# minilm-contracts-ft

all-MiniLM-L6-v2 fine-tuned to retrieve clause passages from commercial contracts (12 CUAD clause types).
It is the retriever of the ContractLens project (measured retrieval and grounded answering on CUAD).
This is a research/portfolio model, not legal advice.

## Usage
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("{REPO}")
emb = model.encode(["Which state's or country's law governs this contract?"], normalize_embeddings=True)
```

## Training
- Data: CUAD v1 (CC BY 4.0), 357 training contracts only; dev and test contracts were never used for training.
- 9,655 triples: query (5 AI-drafted phrasings per clause type), positive chunk (800 chars), BM25 negative from the same contract.
- 1 epoch, batch size 64, lr 2e-5, MultipleNegativesRankingLoss, NO_DUPLICATES batch sampler.
- Trained on Kaggle with two GPUs (DataParallel) using sentence-transformers 5.7.0; one run, one seed.

## Evaluation (sealed test split: 77 contracts, 421 answerable questions, single pass)
| Retriever (dense, original question) | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| base all-MiniLM-L6-v2 | 0.439 | 0.774 | 0.583 |
| this model | 0.765 | 0.950 | 0.848 |

Paired difference in Recall@1: +0.325 (95% CI +0.273 to +0.383, bootstrap over contracts).
On two held-out phrasings never used in training, Recall@1 gains were +0.181 and +0.247.

## Limitations
- Trained and tested on the same 12 clause types; generalization to other clause types is not tested.
- One training run and one seed; variance across seeds is not measured.
- Question phrasings were drafted with AI assistance in a similar style.
- CUAD contracts are mostly US commercial agreements (SEC exhibits).
- Hard negatives were BM25 negatives, not mined from the dense model.

## Attribution
Data: CUAD, Hendrycks et al., arXiv:2103.06268, CC BY 4.0. Base model: sentence-transformers/all-MiniLM-L6-v2.
"""

with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
    f.write(CARD.replace("{REPO}", repo_id))

api.create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model", commit_message="Upload fine-tuned model")
print("uploaded: https://huggingface.co/" + repo_id)