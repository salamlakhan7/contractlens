# ContractLens: progress log

Goal: measured legal-contract RAG (CUAD, CC BY 4.0). Every stage is compared against the previous one.

## Locked decisions
- Splits by contract: train 357 / dev 76 / test 77 (seed 42). TEST IS SEALED until the final run.
- Chunking 800/120 chars, offsets preserved. Hit = overlap >= min(50% of answer, 200 chars).
- Metrics: Recall@1/3/5, MRR@10, 95% bootstrap CI resampling contracts; paired diffs vs previous stage.
- Embedder baseline: all-MiniLM-L6-v2. Reranker: ms-marco-MiniLM-L-6-v2 (top-20 pool).
- Abstain thresholds (raw logits, chosen on dev): confident >= -2.45, not found < -5.79.
- Fine-tune: 5 train phrasings per category; original question + 2 held-out phrasings never trained on.

## Dev results (417 answerable questions)
| Method | R@1 | R@5 | MRR@10 |
| Random | 0.029 | 0.141 | 0.082 |
| Dense | 0.453 | 0.755 | 0.570 |
| Hybrid RRF | 0.525 | 0.791 | 0.639 |
| Hybrid + rerank | 0.645 | 0.851 | 0.735 |
Hybrid top-20 ceiling: 93.5%. Rerank cost ~1.3 s/question on CPU.
Abstention AUROC 0.81 (weak: Termination For Convenience 0.63, Exclusivity 0.70).

## Known weak spots
Exclusivity, Non-Compete (small n), hybrid hurt Expiration Date until re-ranking.
Fine-tune negatives are BM25 easy negatives (not true hard negatives).

## Next
1. Fine-tune embedder on Kaggle -> evaluate on original + held-out phrasings.
2. Groq generation with citation check. 3. Small agent (grade, rewrite, retry).
4. One final test-split run, README with results table + CUAD attribution.

Fine-tuned MiniLM (Kaggle, 1 epoch, 9,655 triples, train contracts only), dense retrieval, dev:
original R@1 0.453 -> 0.775, R@5 0.755 -> 0.942; held-out phrasings R@5 +0.18 to +0.19 (CIs exclude 0).
Equal-weight RRF with the fine-tuned model scores below fine-tuned dense alone.
Limits: same 12 clause types; one seed; 2-GPU DataParallel; AI-drafted phrasings.

Full ablation with fine-tuned embedder (dev): ft_dense is best on original + both held-out sets.
ft_dense original R@1 0.775 / R@5 0.942 / MRR 0.849. Adding BM25 (RRF w1-3) or the generic cross-encoder
makes it worse or no better (re-ranker: R@1 -0.110 [-0.157,-0.061]). Primary system = ft_dense (declared on dev).
Caveat: re-ranker disagrees with CUAD labeling convention; one re-ranker, BM25 weight <= 3 tested.
Abstention must be recalibrated for ft_dense (old thresholds were base re-ranker logits).

FT per-category (dev): Exclusivity R@5 0.22 -> 0.78, Governing Law 0.75 -> 0.99; weakest R@1: Non-Compete 0.53, Change Of Control 0.57 (small n), Exclusivity 0.59.
Abstention with ft cosine: global AUROC 0.790, mean per-category 0.880 (scale differs by category). Old reranker logit: 0.809 / 0.826.
Next: category z-scoring + reranker as verifier on top-1 only; thresholds saved to configs/abstain_dev.json.