**Author:** Abdul Salam ([GitHub](https://github.com/salamlakhan7))
 ([LinkedIn](https://linkedin.com/in/abdul-salam-501b2025b))


# ContractLens

Measured retrieval and grounded answering over commercial contracts (CUAD). Ask a clause question about one contract and get
the relevant passages, a confidence zone, and a cited answer, or an honest "not found".

This is a research/portfolio project, not legal advice. Every design choice was compared against the previous one on held-out
data, and the final system was evaluated once on a sealed test split.

**Fine-tuned retriever on the Hugging Face Hub:** https://huggingface.co/sindhisalam/minilm-contracts-ft
**Live demo:** https://contractlens-rag-absalam.streamlit.app (8 bundled test contracts or paste your own text; 10 questions per session and 150 per day; the app sleeps when idle, so the first load can be slow; do not paste confidential documents)

## Headline results (sealed test split: 77 contracts, 421 answerable and 503 unanswerable questions)

| System (dense retrieval unless noted, original wording) | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| Random chunk | 0.036 | 0.143 | 0.084 |
| Base all-MiniLM-L6-v2 | 0.439 | 0.774 | 0.583 |
| Base + BM25 hybrid + cross-encoder re-ranker | 0.575 | 0.876 | 0.698 |
| **Fine-tuned MiniLM (final retriever)** | **0.765** [0.723, 0.808] | **0.950** [0.927, 0.971] | **0.848** [0.820, 0.877] |
| Fine-tuned + BM25 hybrid | 0.667 | 0.933 | 0.782 |
| Fine-tuned + cross-encoder re-ranker | 0.594 | 0.900 | 0.730 |

Intervals are 95% bootstrap CIs resampling whole contracts. Paired differences (same questions):

- Fine-tuned minus base dense, Recall@1: **+0.325** [+0.273, +0.383].
- Fine-tuned minus the best pre-fine-tuning pipeline (hybrid + re-ranker), Recall@1: **+0.190** [+0.143, +0.237].
- On two paraphrases never used in training, the fine-tuned model still gains over base: Recall@1 +0.181 and +0.247, Recall@5 +0.157 and +0.173 (all intervals exclude zero).

Adding BM25 fusion or the generic re-ranker on top of the fine-tuned retriever made results worse, so they were removed from the final retriever.

### Knowing when to say "not found"

The cross-encoder score of the top-1 passage separates answerable from unanswerable questions with test AUROC **0.851** [0.828, 0.873]
(thresholds frozen on dev). Zones on test, as % of answerable / % of unanswerable questions:

| Zone | Answerable | Unanswerable |
|---|---|---|
| Confident answer | 79.8% | 24.9% |
| Low confidence (show passages with a warning) | 11.9% | 15.5% |
| Not found | 8.3% | 59.6% |

### Grounded answers (stratified sample of 240 test questions, 120 answerable; model: gpt-oss-120b on Groq)

| | Dev sample | Test sample |
|---|---|---|
| Correct passage in the top 5 (answerable) | 95.0% | 91.7% |
| System gives an answer (answerable) | 72.5% | 68.3% |
| Cited passage overlaps the annotated clause | 68.3% [60.3, 76.5] | 63.3% [54.8, 71.5] |
| Precision when it answers | 93.1% | 92.7% |
| False answers on unanswerable, similarity zone only | 45.4% | 37.5% [28.6, 45.9] |
| False answers on unanswerable, after the LLM verdict | 11.8% [5.3, 19.2] | 5.8% [2.4, 9.8] |

Read this as **high precision, moderate recall**: about two thirds of answerable questions get an answer, and about 93% of those cite a
passage overlapping the annotated clause. The false-answer rate differed between the two samples (about 2% to 20% across the intervals),
so do not quote a single figure. Quote verification on the answers the model marked FOUND (test): 61.8% exact quote in the cited passage,
27.0% fragments joined by "..." that are each verbatim, 11.2% not verified (not inspected).

## How it works

```
question -> fine-tuned MiniLM dense search over 800-char chunks (top 5)
         -> cross-encoder score of the top-1 passage -> zone (confident / low / not found)
         -> not found: stop.  otherwise: gpt-oss-120b answers ONLY from the 5 numbered passages
         -> verdict FOUND / NOT_FOUND + citation + quote, quote check (3 tiers)
```

The demo prints the original contract text of the cited passage and marks the model's quoted words, so a reader checks the source
rather than trusting a re-typed quote.

## Evaluation method

- Split by contract (357 train / 76 dev / 77 test, seed 42). Fine-tuning used train contracts only. All design decisions were made on dev.
- The test split was used only by `scripts/20_*` and `scripts/21_*`, after the system, thresholds and prompt were frozen (see git history and `docs/DECISIONS.md`).
- A chunk is a hit if it overlaps the annotated clause by at least min(50% of the clause, 200 characters).
- Fine-tuning used 5 AI-drafted phrasings per clause type. The original question and two further phrasings were never trained on and are reported separately.

## Limitations

- **Same 12 clause types in training and testing.** The tests show generalization to new contracts and new wordings, not to new clause types.
- One training run, one seed. Seed variance is not measured.
- Question phrasings were drafted with AI assistance in a similar style; independently written questions are not tested.
- "Unanswerable" means CUAD annotators marked no such clause. A hand review of 20 dev cases (one reader, not a lawyer) found most false answers were model errors, some looked like annotation gaps, and "this contract is non-exclusive" answers are a problem for a FOUND/NOT_FOUND verdict. Test false answers were not reviewed.
- Generation results come from one prompt version and stratified samples of about 10 questions per clause type and answerability. Per-category numbers are descriptive only.
- Abstention thresholds were tuned on dev; test numbers are slightly less optimistic.
- Contracts are mostly US commercial agreements from SEC filings. No claim is made about other jurisdictions or document types.
- The answer model is a hosted API; availability and rate limits change. There is no separate API service. The Streamlit demo runs on Streamlit's free hosting with usage caps. Its 8 contracts were hand-picked from the test split for variety, so demo answers are illustrations, not measurements; the measured results are the tables above.
- Agentic retry (rewrite the question when confidence is low) was not built.

## Reproduce

Tested on Windows with Python 3.12. Sealed scripts 12 and 21 are kept exactly as they ran when the numbers were produced; the package
code in `src/contractlens` was added later and checked against them (dev and test retrieval results reproduced exactly).

```bash
pip install -r requirements.txt            # exact versions that ran: requirements-lock.txt
pytest -q                                  # 19 tests, no model download needed
```

1. Download `CUAD_v1.zip` from https://zenodo.org/records/4595826 into your Downloads folder, then `python scripts/01_extract_cuad.py` and `python scripts/02_build_gold.py`.
2. Get the fine-tuned model locally (public, no token needed):
   `python -c "from huggingface_hub import snapshot_download; snapshot_download('sindhisalam/minilm-contracts-ft', local_dir='models/minilm-contracts-ft')"`
3. Demo (needs `GROQ_API_KEY` in `.env`, see `.env.example`):
   `python scripts/demo_ask.py --contract c000 --question "Which state's or country's law governs this contract?"`
   Web demo locally: `streamlit run app/streamlit_app.py` (uses the CUAD files if present, otherwise `data/demo/`).
5. Dev experiments are `scripts/03` to `scripts/12`; training data is built by `scripts/07_build_finetune_data.py` and the model is trained in `notebooks/kaggle_finetune_embedder.ipynb`; the sealed test run is `scripts/20_run_test_retrieval.py` and `scripts/21_run_test_generation.py`.

On CPU, embedding one split takes about 8 to 10 minutes per model and re-ranker scoring about 15 minutes; everything is cached under `data/indexes`.
The generation scripts make up to 240 API calls and may need several runs because of rate limits.

## Repository layout

```
configs/      default.yaml (frozen settings), abstain_dev.json (frozen thresholds)
src/contractlens/   chunking, retrieval, evaluation metrics, citation checks, pipeline (ContractLens.ask)
scripts/      01-12 dev pipeline, 20-21 sealed test run, analysis/ exploratory scripts
experiments/results/   CSV outputs
notebooks/    Kaggle fine-tuning notebook
tests/        chunker, metrics, fusion, citation parsing
docs/         DECISIONS.md, PROGRESS.md (working log)
app/          streamlit_app.py (demo with usage caps)
data/demo/    8 CUAD test contracts for the public demo (CC BY 4.0)
```

## Author, attribution and AI assistance

**Author:** Abdul Salam. I ran every script and experiment in this repository, and all numbers in this README come from my own runs
(local CPU, Kaggle GPU, Groq API). I used an AI assistant (Claude) for design discussion, drafting code and documentation, and reviewing
results, and I am responsible for the claims made here. The question paraphrases used for fine-tuning and held-out evaluation were
drafted with AI assistance.

Data: CUAD v1 (The Atticus Project, CC BY 4.0), Hendrycks et al., arXiv:2103.06268. See `ATTRIBUTION.md` for models and licenses.
Code is MIT licensed (`LICENSE`).

