# ContractLens: progress log

Goal: measured legal-contract RAG (CUAD, CC BY 4.0). Every stage is compared against the previous one.

## Locked decisions
- Splits by contract: train 357 / dev 76 / test 77 (seed 42). TEST IS SEALED until the final run.
- Chunking 800/120 chars, offsets preserved. Hit = overlap >= min(50% of answer, 200 chars).
- Metrics: Recall@1/3/5, MRR@10, 95% bootstrap CI resampling contracts; paired diffs vs previous stage.
- Embedder baseline: all-MiniLM-L6-v2. Reranker: ms-marco-MiniLM-L-6-v2 (top-20 pool).
- - Abstain (final, dev): re-ranker logit on top-1 chunk of ft_dense; confident >= -6.788, not found < -8.806 (configs/abstain_dev.json). Old -2.45/-5.79 thresholds are obsolete. not found < -5.79.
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

Abstention (ft retrieval, dev): re-ranker logit on top-1 chunk, global AUROC 0.831 [0.799, 0.862]; ties with z-cosine + z-reranker.
Category z-scoring hurt global AUROC (0.773). Thresholds -6.788 / -8.806 frozen in default.yaml.
Dev zones: confident 77.7% answerable / 26.7% unanswerable; not found 10.1% / 57.0%.
Weakness: ~27% of unanswerable questions look confident -> the LLM stage must catch them.

Groq (key list, Nov 2026): llama-3.3-70b NOT available. Generator = openai/gpt-oss-120b (fallback gpt-oss-20b). API options verified by scripts/smoke_groq.py.
Next: generation script on a stratified dev sample (10 answerable + 10 unanswerable per category = 240 questions): ft_dense top-5 -> re-ranker top-1 abstention -> LLM answer with chunk citations -> citation check. Test split still sealed.

Generation (dev sample 239 q, gpt-oss-120b, prompt v1 written once, not tuned on dev):
answerable top-5 contains answer 95.0%; system answers 72.5%; grounded-correct 67.5% [59.3,75.9]; precision when answering 93.1%.
Unanswerable false-answer rate: 45.4% [35.4,55.6] similarity zone only -> 11.8% [5.3,19.2] after LLM verdict.
Citations valid 99.0%; exact quote verified only 46.5% (101 FOUND): diagnosing parser vs real mismatch (scripts/inspect_quotes.py).
Caveats: n~10 per category; "unanswerable" may include annotation gaps (14 false answers not yet read by hand); thresholds tuned on dev.

Quote diagnostic (54 of 101 FOUND failed strict exact-quote): 29 fragments joined by "..." (each fragment verbatim), 3 verbatim w/ wrong [n], 22 not verbatim anywhere (mean longest verbatim stretch 69%).
=> strict check was too strict; ~22% of FOUND quotes are altered/paraphrased. Prompt NOT tuned on dev. Product rule: UI shows the retrieved passage, not the model's quote.
Next: hand-read false answers (scripts/show_false_answers.py -> false_answers.txt), then final sealed test run + README.

Hand review of 20 cases (one reader, not a lawyer): of 14 false answers, 7 clear model errors, 2 probable label gaps, 2 "non-exclusive" statements (verdict-semantics issue), 3 ambiguous.
Exclusivity has 5/14 false answers (clause can exist and say NO; FOUND/NOT_FOUND cannot express that). Uncapped Liability question wording invited exclusion clauses.
Checker bugs found: U+2011 hyphens not normalized; full-width citations 【n】 not parsed; both only affect measurement. Prompt v1 stays frozen for the sealed test; v2 (three-way verdict) = future work.

Corrected dev generation: grounded-correct 68.3% [60.3, 76.5] (sensitivity 69.2%); quote tiers on 101 FOUND: exact 57.4%, ellipsis-joined verbatim 27.7%, not verified 14.9% (not yet inspected; NOT claimed as paraphrase).
Earlier claim "22% altered/paraphrased" retracted (it was mostly a normalization bug).
FROZEN before test: ft_dense retriever, abstain thresholds -6.788 / -8.806, prompt v1, chunking 800/120. Test run = one pass; no tuning afterwards.

SEALED TEST RUN (77 contracts, 421 answerable / 503 unanswerable, single pass, nothing changed after seeing results):
original wording R@1/R@5/MRR: base dense 0.439/0.774/0.583; base hybrid+rerank 0.575/0.876/0.698; ft_dense 0.765/0.950/0.848.
Paired ft_dense vs base_dense R@1 +0.325 [+0.273,+0.383]; vs base hybrid+rerank R@1 +0.190 [+0.143,+0.237]. Held-out phrasings gains +0.157..+0.247 (CIs exclude 0).
ft + re-ranker and ft + BM25 are worse than ft_dense (re-ranker R@1 -0.171 [paired, ft_dense minus ft+rerank +0.171 [+0.121,+0.220]]).
Abstention on test: AUROC 0.851 [0.828,0.873]; zones 79.8/24.9, 11.9/15.5, 8.3/59.6 (answerable/unanswerable %).
Base hybrid vs base dense Recall@5 was flat on test (0.779 vs 0.774; paired CI not computed).
Next: test generation (scripts/run_test_generation.py), then README.

TEST generation (240-question stratified sample, frozen prompt v1, gpt-oss-120b, nothing tuned after seeing results):
answerable: top-5 contains answer 91.7%; system answers 68.3%; grounded-correct 63.3% [54.8,71.5]; precision when answering 92.7%.
unanswerable false-answer rate: 37.5% [28.6,45.9] similarity zone only -> 5.8% [2.4,9.8] after LLM verdict (dev 11.8% [5.3,19.2]; CIs overlap).
Quote tiers on 89 FOUND: exact 61.8%, ellipsis-joined verbatim 27.0%, not verified 11.2% (not inspected; not claimed as paraphrase).
Interpretation: precision stable; recall ~68% of answerable; false-answer rate between ~2% and ~20% across dev/test samples.
Not done: hand review of test false answers; seed variance; unseen clause types; prompt v2 (three-way verdict); the agent loop (not built).

STATUS (end of batch 2): sealed dev and test results done; refactor with regression check done (test_retrieval.csv reproduced exactly; dev SANITY matches).
Package entry point: src/contractlens/pipeline.py (ContractLens.ask), demo: scripts/demo_ask.py (works on c000). 19 tests pass. Sealed scripts 12 and 21 intentionally NOT rewritten (they produced the reported numbers).
Batch 3 TODO: (1) demo prints full cited passage with the quote highlighted; (2) upload models/minilm-contracts-ft to the Hugging Face Hub, point config to it;
(3) add the Kaggle fine-tuning notebook to notebooks/ (no keys/paths); (4) short requirements.txt + requirements-lock.txt;
(5) README.md (results table, limits, reproduce steps), docs/DECISIONS.md, docs/LIMITATIONS.md; (6) optional Streamlit demo; (7) pre-publish check: secrets, author email, repo public.
Not claimed anywhere: seed variance, unseen clause types, hand-reviewed test false answers, the agent loop (not built).