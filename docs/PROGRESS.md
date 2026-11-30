# ContractLens: progress log (updated end of batch 2 / start of batch 3)

Goal: measured legal-contract retrieval + grounded answering on CUAD (CC BY 4.0). Every stage is compared against the previous one, with paired bootstrap CIs over contracts.

## Final system (declared on dev, then evaluated once on the sealed test split)
fine-tuned MiniLM dense retrieval (top-5) -> cross-encoder score of the top-1 chunk for abstention -> gpt-oss-120b verdict with chunk citations -> citation/quote check. The UI rule: show the retrieved passage text, not the model's re-typed quote.
Entry point: src/contractlens/pipeline.py (ContractLens.ask); demo: scripts/demo_ask.py.

## Locked decisions
- Data: CUAD v1, 510 contracts, 12 clause categories (Governing Law, Expiration Date, Anti-Assignment, Cap On Liability, Uncapped Liability, Audit Rights, Termination For Convenience, Exclusivity, Renewal Term, Insurance, Change Of Control, Non-Compete). Gold: 6,120 question rows from data/gold/gold_questions.jsonl.
- Split by contract, seed 42: train 357 / dev 76 / test 77. Dev: 417 answerable / 495 unanswerable questions. Test: 421 / 503. The test split was touched only by scripts 20 and 21, after everything was frozen.
- Chunking: 800 chars, 120 overlap, exact character offsets kept (dev 6,583 chunks; test 6,255).
- Hit: chunk overlaps a gold span by >= min(50% of the span, 200 chars).
- Metrics: Recall@1/3/5, MRR@10; 95% bootstrap CI resampling whole contracts; paired differences for comparisons.
- Models: base all-MiniLM-L6-v2; reranker cross-encoder/ms-marco-MiniLM-L-6-v2 (final role: abstention verifier on the top-1 chunk only; as a top-20 re-ranker it hurt the fine-tuned retriever); generator openai/gpt-oss-120b on Groq (temperature 0, reasoning_effort low, max 900 tokens). llama-3.3-70b was NOT available on the key (Nov 2026).
- Fine-tuning (Kaggle, 1 epoch, batch 64, lr 2e-5, MultipleNegativesRankingLoss, NO_DUPLICATES sampler, 9,655 triples from train contracts only, query / positive chunk / BM25 negative): 5 train phrasings per category; the original question and 2 held-out phrasings were never trained on.
- Abstention (frozen on dev): re-ranker logit of the top-1 chunk; confident >= -6.788, not found < -8.806 (configs/abstain_dev.json; configs/default.yaml uses the rounded value). The old -2.45 / -5.79 thresholds are obsolete.
- Prompt v1 was written once and never tuned on dev or test.
- Agent loop NOT built (decision: no time to evaluate it properly; listed as future work).
- Hosting: run locally and share a tunnel link. Hugging Face Spaces "free CPU" was unreliable in Nov 2026 (docs vs enforcement disagreed), so it is not planned.

## Results

### Dev, before fine-tuning (417 answerable; base MiniLM)
| Method | R@1 | R@5 | MRR@10 |
| Random | 0.029 | 0.141 | 0.082 |
| Dense | 0.453 | 0.755 | 0.570 |
| Hybrid RRF | 0.525 | 0.791 | 0.639 |
| Hybrid + rerank (top-20) | 0.645 | 0.851 | 0.735 |
Hybrid top-20 ceiling 93.5%. Re-ranking cost about 1.3 s/question on CPU.

### Dev, after fine-tuning
ft_dense: original R@1 0.775, R@5 0.942, MRR 0.849 (base 0.453 / 0.755 / 0.570). Held-out phrasings: R@5 +0.18 to +0.19 over base (CIs exclude 0).
Adding BM25 fusion (RRF weights 1-3) or the generic re-ranker made ft_dense worse or no better (dev re-ranker R@1 -0.110 [-0.157, -0.061]).
Per category (dev): Exclusivity R@5 0.22 -> 0.78; Governing Law 0.75 -> 0.99; weakest R@1 afterwards: Non-Compete 0.53 (n=17), Change Of Control 0.57 (n=14), Exclusivity 0.59.

### SEALED TEST RUN (77 contracts; single pass; nothing changed after seeing results)
| System (original wording) | R@1 | R@5 | MRR@10 |
| Random | 0.036 | 0.143 | 0.084 |
| Base dense | 0.439 | 0.774 | 0.583 |
| Base hybrid | 0.544 | 0.779 | 0.644 |
| Base hybrid + rerank | 0.575 | 0.876 | 0.698 |
| ft_dense (primary) | 0.765 | 0.950 | 0.848 |
| ft hybrid (w3) | 0.667 | 0.933 | 0.782 |
| ft + rerank | 0.594 | 0.900 | 0.730 |
Paired: ft_dense - base_dense R@1 +0.325 [+0.273, +0.383]; ft_dense - base hybrid+rerank R@1 +0.190 [+0.143, +0.237]; ft_dense - ft+rerank R@1 +0.171 [+0.121, +0.220]; ft hybrid - ft_dense R@1 -0.097 [-0.135, -0.061].
Held-out phrasings (test), ft over base dense: set A R@1 +0.181, R@5 +0.157; set B R@1 +0.247, R@5 +0.173 (CIs exclude 0).
Base hybrid vs base dense R@5 was flat on test (0.779 vs 0.774; paired CI not computed).
Abstention on test: AUROC 0.851 [0.828, 0.873] (dev 0.831 [0.799, 0.862]). Zones, answerable / unanswerable %: confident 79.8 / 24.9; low 11.9 / 15.5; not found 8.3 / 59.6.

### Generation (stratified samples, 10 answerable + 10 unanswerable per category; frozen prompt v1)
| | Dev (239 q) | Test (240 q) |
| Top-5 contains the answer (answerable) | 95.0% | 91.7% |
| System answers (answerable) | 72.5% | 68.3% |
| Grounded-correct | 68.3% [60.3, 76.5] | 63.3% [54.8, 71.5] |
| Precision when answering | 93.1% | 92.7% |
| False answers on unanswerable, similarity zone only | 45.4% [35.4, 55.6] | 37.5% [28.6, 45.9] |
| False answers after the LLM verdict | 11.8% [5.3, 19.2] | 5.8% [2.4, 9.8] |
| Quote check: exact / ellipsis-joined verbatim / not verified | 57.4 / 27.7 / 14.9% | 61.8 / 27.0 / 11.2% |
Interpretation: high precision, moderate recall (about 68% of answerable questions get an answer). The false-answer rate across the two samples is about 2% to 20%, so do not quote a single figure. The "not verified" quotes were NOT inspected and are NOT claimed to be paraphrases.

## Hand review (dev only; one reader, not a lawyer)
Of 14 dev false answers: 7 clear model errors, 2 probable label gaps, 2 "non-exclusive" clauses (verdict-semantics issue: a clause can exist and say NO), 3 ambiguous. Exclusivity accounts for 5 of the 14. Uncapped Liability question wording invited exclusion clauses. Prompt v2 (three-way verdict) is future work. Test false answers were not reviewed.

## Corrections made along the way (keep honest)
- Quote-check bugs found and fixed: U+2011 hyphens not normalized; full-width citations (U+3010 n U+3011) not parsed. They only affected measurement. The earlier "22% altered/paraphrased" claim was retracted.
- Embedding the dev set takes about 8 min per model on CPU; all embeddings and re-ranker scores are cached in data/indexes (not in Git).

## Repo state
- Scripts: 01-12 use dev/train only; 20-21 are the sealed test run; scripts/analysis holds exploratory scripts. Sealed scripts 12 and 21 were intentionally NOT rewritten because they produced the reported numbers. Package code is in src/contractlens.
- Regression after the refactor: dev SANITY unchanged (base R@1 0.453, ft R@1 0.775); experiments/results/test_retrieval.csv reproduced byte-identically (empty git diff).
- 19 tests pass (chunker offsets, hit/rank/MRR/bootstrap, RRF/BM25 tokenizer, citation parsing and quote tiers). CI workflow added (.github/workflows/ci.yml).
- Added: LICENSE (MIT), ATTRIBUTION.md (CUAD CC BY 4.0, models, AI-assistance statement), .env.example, .gitattributes, pyproject.toml.
- Audit: no keys found in files or history; every commit author is the same name and email (decide whether to keep the personal email before publishing).
- Environment: Windows, Python 3.12.10, local sentence-transformers 6.3.0; the model was trained on Kaggle with sentence-transformers 5.7.0 (note for reproducibility).

## Batch 3 TODO (status as of this update)
1. Replace the demo with the version that prints the full cited passage with the model's quoted words marked (code was given; result not yet confirmed).
2. Short requirements.txt + requirements-lock.txt (given; not yet confirmed).
3. Upload models/minilm-contracts-ft to the Hugging Face Hub (public repos are free) and point configs/default.yaml to it.
4. Add the Kaggle fine-tuning notebook to notebooks/ (no keys, no personal paths; credit CUAD).
5. Write README.md (results table, limits, reproduce steps), docs/DECISIONS.md, docs/LIMITATIONS.md.
6. Optional: small Streamlit page (not built; no API or frontend exists yet).
7. Pre-publish check: secrets scan, author email, then publish the repo.

## Not claimed anywhere
Seed variance; generalization to unseen clause types; hand-reviewed test false answers; independently written (non-AI) question phrasings; the agent loop (not built); the fine-tuned model on non-CUAD contracts.

PUBLIC (2026-11-28): repo https://github.com/salamlakhan7/contractlens is public; release v0.1.0 published; fine-tuned model on the Hub (sindhisalam/minilm-contracts-ft, verified identical to the local copy). README model-download command tested.

DEPLOYED (2026-11-29): public demo at https://contractlens-rag-absalam.streamlit.app (Streamlit Community Cloud; 8 bundled contracts; caps 10/session, 150/day). Uses the Hub model and a separate Groq key stored as a host secret.
