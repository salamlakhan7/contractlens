# Attribution

## Dataset
Contract data and clause annotations come from the Contract Understanding Atticus Dataset (CUAD) v1,
created by The Atticus Project, licensed under Creative Commons Attribution 4.0 (CC BY 4.0).
- Hendrycks, Burns, Chen, Ball. "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review." arXiv:2103.06268.
- Dataset record: https://zenodo.org/records/4595826 (DOI 10.5281/zenodo.4595826)

- data/demo/contracts.jsonl contains the full text of 8 CUAD test-split contracts, redistributed under CC BY 4.0 (see above).

Changes made: contracts were split by contract into train/dev/test; 12 clause categories were selected;
questions were rewritten as natural-language questions; answer spans were converted to character offsets
(`data/gold/gold_questions.jsonl` contains excerpts of annotated clauses derived from CUAD).

## Models used (see each model card for its license terms)
- sentence-transformers/all-MiniLM-L6-v2 (base embedder; fine-tuned version produced in this project)
- cross-encoder/ms-marco-MiniLM-L-6-v2 (re-ranker / abstention verifier)
- openai/gpt-oss-120b, accessed through the Groq API (answer generation)

## Author and AI assistance
Author: Abdul Salam. All experiments were run by the author. An AI assistant (Claude) was used for design discussion, code and
documentation drafting, and result review. The question paraphrases used for training and held-out evaluation were drafted with AI assistance.


