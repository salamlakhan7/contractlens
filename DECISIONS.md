# Design decisions and why

1. **Split by contract, with a sealed test split.** Questions from one contract share text, so splitting by question would leak. Dev (76 contracts) was used for every choice; test (77) was run once, at the end, after freezing the retriever, thresholds, prompt and chunking.
2. **Hit definition and metrics.** A chunk counts if it overlaps the annotated clause by at least min(50% of the clause, 200 characters). Recall@1/3/5 and MRR@10, with 95% bootstrap CIs that resample whole contracts and paired differences for comparisons.
3. **Chunk size 800 / overlap 120.** Measured on train and dev: an answer fits whole in one chunk for 70.5% (400), 92.8% (800) and 97.2% (1200) of questions. The embedder reads about 256 tokens, so 1200-character chunks would be partly invisible to it.
4. **12 clause types.** Dropped short-span categories (document name, parties, dates) that would make retrieval look better than it is; kept types with enough contracts and answer spans that fit in a chunk.
5. **Fine-tune the retriever, not the answer model.** Retrieval supplies knowledge; fine-tuning shapes behavior. The embedder was fine-tuned on train contracts only (9,655 triples).
6. **Paraphrase design to test memorization.** Five phrasings per clause type for training; the original question and two other phrasings never trained on and reported separately.
7. **Removed BM25 fusion and the generic re-ranker after fine-tuning.** On dev, then confirmed on the sealed test, they made the fine-tuned retriever worse. The same techniques had helped the base retriever, which is why every stage was re-measured.
8. **Re-ranker repurposed as an abstention verifier.** Scoring only the top-1 passage separates answerable from unanswerable questions (test AUROC 0.851), at the cost of one cross-encoder call per question.
9. **Three zones, not one cutoff.** A single cutoff had to wrongly refuse about a third of answerable questions to catch most unanswerable ones. Thresholds were chosen on dev and frozen.
10. **Prompt written once and never tuned.** Dev failures were read by hand and documented as limitations instead of being used to tune the prompt that the test would then judge.
11. **Quote check in three tiers, UI shows the source text.** A first strict check wrongly flagged many quotes (hyphen and bracket variants); it was corrected and the earlier claim retracted. Models can re-type text imperfectly, so the demo shows the original passage.
12. **Agent loop not built.** It would need its own dev tuning and test run, on a rate-limited API; listed as future work.
13. **Free hosted demo with usage caps.** Hugging Face free CPU Spaces were unreliable at the time (documentation and enforcement disagreed), so the demo runs on Streamlit Community Cloud. It bundles 8 CUAD test contracts (CC BY 4.0), caps usage at 10 questions per session and 150 per day to protect the API quota, and warns users not to paste confidential text because passages go to a third-party API.
14. **Refactor with a regression check.** Moving code into the package and fixing paths was verified by reproducing the dev sanity numbers and the sealed test CSV byte for byte.
