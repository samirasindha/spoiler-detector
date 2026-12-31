# Contract (frozen rules)

1. Data: goodreads_reviews_spoiler.json.gz (Wan et al., ACL 2019). Academic use only; data files are never committed.
2. Subset: whole books, seed 42, books with >= 10 reviews, ~60,000 reviews (prepare_data.py). Result: 1,115 books, 60,089 reviews.
3. Splits frozen Dec 20: split_random (by review, 70/10/20) for reproduction; split_book (by book, 70/10/20) for the unseen-books extension.
4. All tuning on dev only. Test is scored only with --final and every final run is logged in results/final_runs.log.
5. Metrics: sentence-level AUC (primary) and AUC(d.) (per-review AUC, averaged). 95% CIs by bootstrap over reviews, 1,000 resamples, seed 0.
6. Anything built after seeing a test score is labeled as such in the writeup.

## Change log
- Dec 20: contract created.
- Dec 20: HAN settings fixed before test: ETA 0.05 (paper's choice), 40 words/sentence, max 8 epochs, early stop on dev AUC (patience 2), seed 0, wiki-news-300d-1M fastText vectors.
- Dec 20: MiniLM settings fixed before test: all-MiniLM-L6-v2, lr 5e-5, batch 32, 2 epochs, warmup 6%, all spoilers + 25% of non-spoilers per epoch, max 128 tokens, seed 0. Input mode (none vs neighbors) chosen on dev.
- Dec 20: paired_compare.py added. POST-TEST analysis: re-scores saved models on test (SVM retrained with frozen C=0.01) and runs paired bootstrap over test reviews. No model changes.
- Dec 21: phase 4 settings fixed before test: blurb = neighbors + title + first 80 description words, max 192 tokens; blurb_shuffled control (seeded rotation of blurbs between books). Book split, test once each.
- Dec 22: genre_breakdown.py added. POST-TEST analysis on cached test scores; CIs resample books within genre; planned question mystery/thriller vs romance.
- Dec 23: phase 5 fixed before running: llm_compare.py, frozen 150+150 sample of book-split test reviews (seed 0), zero-shot prompt with book title, temperature 0.
- Dec 30: LLM comparison uses local qwen3:4b via Ollama (free). Answer length fixed to the sentence count in the output schema after 1 of the first 5 reviews came back one score short.
