# Spoiler Detector: full report

This is the long version of the [README](README.md). It covers every phase, every test result with its confidence interval, the rules I followed, what went wrong, and how to rerun everything.

## Contents

1. [Summary](#1-summary)
2. [The paper and the data](#2-the-paper-and-the-data)
3. [Rules I followed](#3-rules-i-followed)
4. [Phase 1: reproducing the paper](#4-phase-1-reproducing-the-paper)
5. [Phase 2: a small modern model](#5-phase-2-a-small-modern-model)
6. [Phase 3: unseen books](#6-phase-3-unseen-books)
7. [Phase 4: giving the model the book's blurb](#7-phase-4-giving-the-model-the-books-blurb)
8. [Phase 5: a small model vs a local LLM](#8-phase-5-a-small-model-vs-a-local-llm)
9. [Phase 6: results by genre](#9-phase-6-results-by-genre)
10. [Phase 7: the Chrome extension](#10-phase-7-the-chrome-extension)
11. [Limitations](#11-limitations)
12. [What I'd do next](#12-what-id-do-next)
13. [How to rerun everything](#13-how-to-rerun-everything)

## 1. Summary

- I reproduced the paper's SVM baseline exactly (test AUC 0.741 vs the paper's 0.744, which is inside my 95% interval).
- My HAN, the paper's main neural model without its book and user bias terms, reached 0.857 vs the paper's 0.901. The direction reproduces (a large jump over the SVM). The size doesn't, most likely because I trained on about 4% of the paper's data.
- A small fine-tuned MiniLM that sees each sentence's neighbors beat HAN at ranking sentences within a review, on both seen and unseen books. HAN kept an overall-AUC advantage on seen books only; on unseen books it disappeared.
- Giving MiniLM the book's blurb improved within-review ranking on unseen books, and a wrong-blurb control showed the gain comes from the blurb's content.
- No genre gap showed up (mystery vs romance, a question fixed in advance).
- The best unseen-books model runs in a Chrome extension at 23 MB, with a dev-calibrated sensitivity slider and a parity test against Python.
- On a frozen 300-review sample, a local 4B-parameter LLM (Qwen3 4B, zero-shot) scored 0.536 AUC, barely above chance. My MiniLM scored 0.787 on the same sentences and ran about 290 times faster.

## 2. The paper and the data

**Paper.** Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. "Fine-Grained Spoiler Detection from Large-Scale Review Corpora." ACL 2019. ([ACL Anthology](https://aclanthology.org/P19-1248), arXiv 1905.13416)

**Data.** About 1.38M Goodreads reviews where reviewers marked their own spoiler sentences. No hand labeling is needed, but the labels are only as careful as each reviewer.

**Terms.** The lab releases the data for academic use only, with no redistribution and no commercial use. So this repo holds code and results only. Data files and trained weights are in `.gitignore`.

**First check.** My copy of the full file matched the paper's statistics exactly: 1,378,033 reviews, 25,475 books, 18,892 users, and 3.22% spoiler sentences.

**Subset.** Training on 1.38M reviews wasn't realistic on a MacBook Air, so `prepare_data.py` picks whole books at random (seed 42, books with at least 10 reviews) until it reaches about 60,000 reviews. That gave 1,115 books and 60,089 reviews.

**Two frozen splits.** Both were written to disk on day one, before any model existed.

| Split | Unit | Train | Dev | Test |
|---|---|---|---|---|
| `split_random` (paper style) | review | 42,062 reviews | 6,008 | 12,019 |
| `split_book` (my extension) | book | 780 books / 40,248 reviews | 111 / 4,395 | 224 / 15,446 |

In the book split, test books never appear in training. The paper split by review, with 20% test and 10,000 reviews for dev. My random split uses 70/10/20 because my subset is much smaller.

**Metrics.** These follow the paper:

- **AUC:** sentence-level ROC AUC over every sentence in the split. This is the paper's main metric.
- **AUC(d.):** ROC AUC inside each review (for reviews with at least one spoiler and one normal sentence), averaged over reviews. This is closer to what an extension does, since it decides within a review.
- **95% intervals:** bootstrap over reviews (1,000 resamples, seed 0), so sentences from the same review stay together.

## 3. Rules I followed

These are in `CONTRACT.md` with a dated change log. They are the same rules I used in my Shade Triage project.

1. Splits were frozen before any modeling.
2. Every tuning choice was made on dev only.
3. Each model's settings were fixed before its test run, and each model was scored on test once. Test runs only happen with `--final`, and each one is appended to `results/final_runs.log`.
4. Anything I computed after seeing test scores is labeled post-test. That includes the paired comparisons and the genre breakdown. No model was changed after its test run.
5. Where the paper doesn't give a setting, I picked one before testing and wrote it in the contract.

## 4. Phase 1: reproducing the paper

### SVM baseline

`svm_baseline.py` trains a linear SVM on word counts (top 20,000 words, as in the paper), with balanced class weights. C was picked on dev from {0.01, 0.1, 1}; dev chose 0.01.

### HAN

`han.py` follows the paper's settings: fastText 300-dimensional word vectors, a word-level BiGRU (hidden size 50) with attention, a sentence-level BiGRU (hidden size 50) over the review, dropout 0.5, Adam with learning rate 0.001, up to 64 reviews per batch, the top 20,000 training words, and weighted cross-entropy with weight 0.05 on non-spoiler sentences.

That weight is the value the paper chose on its dev set. I didn't re-tune it, because each candidate costs a full training run. The paper doesn't say which fastText vectors it used; I used `wiki-news-300d-1M`, which covered 92% of my training vocabulary. I left out the paper's book and user bias terms. They are learned per book id and per user id, so they can't help on books the model has never seen, and phase 3 is about exactly that.

### Results (random split, test)

| Model | Paper AUC / AUC(d.) | Mine AUC | Mine AUC(d.) |
|---|---|---|---|
| SVM | 0.744 / 0.790 | 0.741 [0.728, 0.753] | 0.741 [0.724, 0.757] |
| HAN | 0.901 / 0.884 | 0.857 [0.840, 0.872] | 0.837 [0.824, 0.851] |
| Full SpoilerNet (with bias terms) | 0.919 / 0.889 | not trained | not trained |

**SVM.** The AUC reproduces. AUC(d.) comes out lower than the paper's (0.741 vs 0.790). Likely reasons are the smaller training set and differences in which reviews count toward AUC(d.), which the paper doesn't fully spell out.

**HAN.** The jump over the SVM reproduces (+0.116 for me, +0.157 in the paper). The gap to the paper's HAN is 0.044, outside my interval, so it isn't noise. My explanation is data size. A linear model reaches its ceiling with little data, while a neural model keeps improving. The training log supports this: dev AUC peaked after epoch 1 (0.850) and then fell at epochs 2 and 3 while training loss fell from 0.44 to 0.17, which is classic overfitting.

## 5. Phase 2: a small modern model

`finetune.py` fine-tunes `sentence-transformers/all-MiniLM-L6-v2` (22M parameters). I picked a small model on purpose so the same model could run in a browser in phase 7.

**Two inputs, compared on dev only:**

- **Sentence alone.**
- **Sentence with context.** The sentence is paired with `"sentence i of n. before: <previous sentence> after: <next sentence>"`.

**Settings fixed before test.** Learning rate 5e-5, batch 32, 2 epochs, 6% warmup, max 128 tokens, seed 0. The best epoch was picked by dev AUC. Each epoch uses every spoiler sentence plus a fresh random 25% of the non-spoiler sentences. That makes training about four times faster, and AUC only depends on ranking. Dev and test always score every sentence.

**Dev results (random split):**

| Input | Dev AUC | Dev AUC(d.) |
|---|---|---|
| Sentence alone | 0.801 [0.783, 0.819] | 0.841 |
| Sentence with context | **0.834** [0.808, 0.859] | **0.859** |

The sentence-alone version landed almost exactly where the paper's HAN-without-sentence-encoder ablation did (0.790 / 0.836). Both models see one sentence at a time, so context matters more than how modern the model is. The context version won on dev and was tested once: **AUC 0.832 [0.814, 0.849], AUC(d.) 0.855 [0.842, 0.867]**. That's close to its dev score, so picking it on dev didn't overfit.

One bug came up during this phase. The first context run crashed because a few sentences are longer than 128 tokens on their own, and my truncation setting (`only_second`) could only shorten the context. I switched to `longest_first` and restarted. This happened before any test run.

## 6. Phase 3: unseen books

This is the main extension. Every model was trained and tested on the book split with the same settings it used on the random split.

**Test results:**

| Model | Seen books AUC | Unseen books AUC | Change | Seen AUC(d.) | Unseen AUC(d.) |
|---|---|---|---|---|---|
| SVM | 0.741 | 0.716 [0.705, 0.727] | -0.025 | 0.741 | 0.754 [0.741, 0.768] |
| HAN | 0.857 | 0.828 [0.812, 0.844] | -0.029 | 0.837 | 0.835 [0.823, 0.846] |
| MiniLM + context | 0.832 | 0.822 [0.808, 0.835] | **-0.010** | 0.855 | **0.860** [0.849, 0.871] |

The seen and unseen test sets are different reviews, so the "Change" column compares two separate samples. I read it as a pattern, not a precise effect.

**Paired comparisons (post-test).** To compare models on the same reviews, `paired_compare.py` rescores every saved model on the same test reviews and bootstraps the difference, using the same resamples for every model. Every rescored AUC matched its logged value exactly.

| HAN minus MiniLM | Overall AUC | AUC(d.) |
|---|---|---|
| Seen books (random split) | +0.025 [+0.007, +0.041], HAN better | -0.018 [-0.031, -0.006], MiniLM better |
| Unseen books (book split) | +0.005 [-0.008, +0.021], tie | -0.025 [-0.036, -0.012], MiniLM better |

Both neural models beat the SVM clearly on both splits and both metrics, by 0.08 to 0.12.

**What I conclude:**

- On seen books, HAN wins overall and MiniLM wins within reviews. On unseen books, HAN's overall advantage is gone and MiniLM's within-review lead grows. HAN builds its vocabulary from training reviews, so names and plot words from new books mean little to it. MiniLM was pretrained on general English, so it can rely on what spoiler sentences sound like.
- For every model, overall AUC fell on unseen books while within-review ranking mostly held. My hypothesis is that the models still find the spoilers inside a review, but their scores aren't on a consistent scale from one unfamiliar book to the next. That's why the extension uses a slider instead of one fixed cut-off.

## 7. Phase 4: giving the model the book's blurb

**Question.** Does it help to show the model what the book is about? A sentence that goes beyond the blurb is more likely to be a spoiler.

**Setup.** `extract_books.py` pulled titles, descriptions and genres for the 1,115 books from the lab's book metadata. 1,099 books have a description (median 154 words).

- **Blurb model:** the context input plus `" book: <title>. <first 80 words of the description>"`, max 192 tokens.
- **Wrong-blurb control:** the same, but every book gets a different book's blurb, using a seeded rotation.

The control separates "the blurb's content helps" from "any extra text helps." Both models were trained on the book split and tested once.

**Test results (unseen books):**

| Model | AUC | AUC(d.) |
|---|---|---|
| MiniLM + context (no blurb) | 0.822 [0.808, 0.835] | 0.860 [0.849, 0.871] |
| + real blurb | 0.809 [0.787, 0.829] | **0.873** [0.863, 0.882] |
| + wrong blurb (control) | 0.813 [0.794, 0.830] | 0.865 [0.855, 0.876] |

**Paired comparisons (post-test, same test reviews):**

| Comparison | AUC | AUC(d.) |
|---|---|---|
| Real blurb minus none | -0.014 [-0.028, -0.001], clear | +0.013 [+0.006, +0.020], clear |
| Wrong blurb minus none | -0.009 [-0.018, -0.001], clear | +0.006 [-0.001, +0.012], not clear |
| Real minus wrong blurb | +0.004, not clear | +0.007 [+0.002, +0.013], clear |

**Answer.** The blurb's content genuinely improves within-review ranking on unseen books, since it beats the wrong-blurb control. Adding book text of any kind costs a little overall AUC, and the wrong blurb pays that cost too, so it comes from book-level text being there, not from what it says. Both overall drops only just clear zero, so they are small.

On dev, the blurb model looked better on both metrics. Dev in the book split has only 111 books, so it didn't predict the small overall drop on test.

## 8. Phase 5: a small model vs a local LLM

**Question.** Would a general-purpose LLM, with no training on this task, do better than my small fine-tuned model? This is the question everyone asks about NLP projects now.

**Setup.** `llm_compare.py` uses a frozen sample of 300 book-split test reviews (150 with a spoiler, 150 without, seed 0), 5,460 sentences in all, 930 of them spoilers. The sample is balanced because only about 6.5% of reviews contain a spoiler. Every model is scored on exactly the same sentences, so the numbers compare fairly with each other but not with the full-test results.

I first built this for Gemini, but a fair run needs a paid key ($5 to $10 prepaid), because free-tier inputs may be used to improve Google's products and the dataset is for academic use only. So I ran a free local model instead: Qwen3 4B through Ollama, with thinking turned off and temperature 0. It gets the book title and the review's numbered sentences, and returns a 0 to 100 spoiler score per sentence as structured JSON. After 1 of the first 5 reviews came back one score short, I fixed the answer length to the sentence count in the output schema. That change is in the contract's change log.

**Results (same 300 reviews):**

| Model | AUC | AUC(d.) | Time per review (my MacBook Air) |
|---|---|---|---|
| Local LLM (Qwen3 4B, zero-shot) | 0.536 | 0.559 | 15.4 s |
| SVM | 0.716 | 0.749 | |
| HAN | 0.823 | 0.834 | |
| MiniLM + context | 0.787 | 0.834 | 0.05 s |
| MiniLM + blurb | 0.777 | 0.858 | |

In paired bootstraps on the same reviews, every one of my models beats the LLM clearly, by 0.18 to 0.30 AUC. MiniLM's lead is 0.25 AUC [0.21, 0.29].

**Why the LLM scored so low.** It answered almost every sentence with 0 (5,042 of 5,460) or 100 (355). It gave 50 or more to 13.1% of spoiler sentences and 5.9% of normal ones, so there is some signal, but it misses most spoilers. Because its scores are nearly all 0, it can hardly rank sentences, which pulls AUC toward 0.5.

**What this shows.** For this task, a 22M-parameter model trained on the right data beats a 4B-parameter general model, at about 1/100 of the size and 1/290 of the time, entirely on-device. That's what makes the extension possible.

**Limits.** This is one small LLM with one zero-shot prompt. Larger LLMs would very likely do better, but they don't fit on an 8 GB laptop, and a cloud LLM would cost money per review and send people's reading to a server. I didn't try other prompts on these 300 reviews, because they come from the test set.

I had planned to use the LLM as a teacher, labeling extra training data for MiniLM. With a teacher this close to chance, that plan made no sense, so I dropped it.

## 9. Phase 6: results by genre

`genre_breakdown.py` (post-test) gives each book its strongest Goodreads shelf genre, skipping "fiction" when another genre is present. It then scores every model per genre. Genre is a property of the book, so the intervals resample books, not reviews, which gives wider and more honest intervals. Genres with fewer than 15 test books are flagged and not interpreted.

**Unseen books, genres with at least 15 test books** (AUC / AUC(d.)):

| Genre | Books | Spoiler rate | SVM | HAN | MiniLM | MiniLM + blurb |
|---|---|---|---|---|---|---|
| Fantasy / paranormal | 91 | 3.3% | 0.726 / 0.766 | 0.827 / 0.840 | 0.828 / 0.863 | 0.818 / **0.878** |
| Romance | 57 | 2.3% | 0.734 / 0.754 | 0.857 / 0.816 | 0.838 / 0.849 | 0.811 / **0.857** |
| Young adult | 27 | 3.3% | 0.693 / 0.745 | 0.808 / 0.845 | 0.808 / 0.857 | 0.810 / **0.872** |
| Mystery / thriller | 21 | 2.3% | 0.674 / 0.710 | 0.812 / 0.827 | 0.847 / 0.851 | 0.816 / **0.862** |

**Planned question: are mystery spoilers harder to catch than romance spoilers?** No model showed a clear difference on either metric. For example, MiniLM's mystery minus romance AUC is +0.009 [-0.037, +0.062], and the intervals are about ±0.05 because each genre has only 21 to 57 books. This is a null result. I can say no large gap showed up, not that the genres are equal.

**What does hold:** the model ranking is the same in every big genre. The SVM is always lowest, and the blurb model always has the best within-review ranking, which backs up phase 4.

## 10. Phase 7: the Chrome extension

### Model

The extension uses MiniLM + context trained on the book split, the strongest model on unseen books that doesn't need the blurb. `export_onnx.py` exports it to ONNX and quantizes the weights to int8.

| | Size | Dev AUC |
|---|---|---|
| PyTorch | n/a | 0.835 |
| ONNX full precision | 91 MB | same as PyTorch (largest logit gap 0.000007) |
| ONNX int8 (shipped) | 23 MB | 0.831 |

Quantization costs about 0.004 AUC.

### How it works

- **Where the model runs.** transformers.js 4.3.2 runs the model in an offscreen document, because Chrome extension service workers can't load its WebAssembly runtime. Remote model loading is switched off, so nothing is downloaded at run time and no review text leaves the browser.
- **The page script.** It finds review text on Goodreads (several selectors, since Goodreads markup changes), splits it into sentences with the browser's `Intl.Segmenter`, and builds exactly the same input as training. It blurs sentences above the cut-off, shows a "2 sentences hidden" badge per review, and handles reviews that load later.
- **The popup.** A sensitivity slider and an on/off switch. Each slider position is calibrated on dev: "catch r% of spoiler sentences" maps to a score cut-off, and the popup shows the share of normal sentences that also get blurred.

| Slider | Normal sentences also blurred (dev) |
|---|---|
| 50% | 9.7% |
| 70% (default) | 20.6% |
| 85% | 36.6% |

### Parity test

The risk with any browser port is that it quietly computes something different from the model I measured, so I checked this directly. One real bug came up: transformers.js shortens long sentence pairs differently from Python's `longest_first` rule. I reimplemented the Python rule in JavaScript (`spoiler_core.js`).

`tools/parity_test.mjs` runs 15 dev reviews (231 sentences) through the extension's JavaScript and compares them with Python:

- **Token ids:** 0 mismatches.
- **Score gap:** mean 0.0004, max 0.027. The browser does int8 math in WebAssembly and Python uses native code, so tiny differences are expected.
- **Rank correlation:** 0.9994.
- **Blur decision:** identical for 231 of 231 sentences at the 50% and 70% settings, and 230 of 231 at 85%.

### On the live site

The extension works on current Goodreads book pages: reviews are found, the badge shows, and paragraph breaks are kept.

### Where it fails

These are from the demo page at the default 70% setting, on sample reviews I wrote about public-domain novels.

| Caught | Missed | Blurred but harmless |
|---|---|---|
| "the creature kills Elizabeth on her wedding night..." | "The villain is Stapleton, the friendly naturalist neighbor..." | "Four stars, would reread." |
| "Lydia runs off with Wickham..." | "Elizabeth finally accepts his second proposal." | "Each sister feels like a real person..." |
| "He drowns in the Grimpen Mire at the end." | | |
| "I cried when Beth dies..." | | |

It is good at deaths and endings, the kind of sentence with words like "dies", "kills" and "at the end". It misses reveals written as plain facts. The harmless blurs are all closing lines. The paper found that spoilers cluster late in reviews, so the model has probably learned that late sentences are riskier, which explains both the false alarms and why an early reveal can slip through.

## 11. Limitations

- **Data size.** I used about 4% of the dataset, which is the most likely reason my HAN falls short of the paper.
- **One seed per model.** Each model was trained once (seed 0), so the intervals cover test-set sampling but not training randomness.
- **Settings I didn't tune:**
  - The SVM's chosen C (0.01) was the smallest value in the grid. I didn't extend the grid after testing.
  - HAN's negative-class weight was taken from the paper, not re-tuned.
  - The paper doesn't say which fastText vectors it used.
- **Small book-split dev set.** It has 111 books, so dev scores on that split are noisy. In phase 4, dev didn't predict test.
- **Analyses after the test runs.** The paired comparisons and the genre breakdown were computed after seeing test scores. They change no models, but they are labeled post-test for that reason.
- **Label quality.** Reviewers mark their own spoilers, and some don't, so a "missed spoiler" in the data can be a missing label.
- **Sentence splitting.** The extension splits sentences with the browser's built-in splitter, which won't always match how the dataset was split.
- **Quantization.** The shipped int8 model scores about 0.004 AUC lower than the full model.
- **Goodreads markup changes.** If Goodreads changes its page structure, the selectors will need updating.
- **One LLM, one prompt.** The LLM comparison used a single small local model and a single zero-shot prompt.

## 12. What I'd do next

- Test larger LLMs (on a bigger machine or a paid API) to find out how big a general model has to be to match a 22M fine-tuned one.
- Run a learning curve (25%, 50%, 100% of training data, dev only) to test the data-size explanation for the HAN gap.
- Reduce the position bias, for example by training with the sentence-position text removed, and check whether early reveals get caught more often.
- Use the blurb in the extension, since Goodreads shows it on every book page. That costs 192 tokens per sentence instead of 128.
- Train with more than one seed and report the spread.

## 13. How to rerun everything

Requirements: Python 3.12, about 10 GB of free disk space, and Node.js (for the extension build). Everything below ran on a MacBook Air (Apple GPU through PyTorch's `mps` backend).

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install scikit-learn numpy torch transformers onnx onnxruntime onnxscript scipy

curl -fLO --output-dir data "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_reviews_spoiler.json.gz"
python prepare_data.py

python svm_baseline.py --split random --final
python svm_baseline.py --split book --final

curl -fL -o data/wiki-news-300d-1M.vec.zip "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
python extract_vectors.py
python han.py --split random --final
python han.py --split book --final

python finetune.py --split random --context none
python finetune.py --split random --context neighbors
python finetune.py --split random --context neighbors --use-saved --final
python finetune.py --split book --context neighbors --final

curl -fLO --output-dir data "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz"
curl -fLO --output-dir data "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_genres_initial.json.gz"
python extract_books.py
python finetune.py --split book --context blurb --final
python finetune.py --split book --context blurb_shuffled --final

python paired_compare.py --split random
python paired_compare.py --split book
python paired_compare.py --split book --models minilm minilm_blurb minilm_blurb_shuffled --tag phase4
python genre_breakdown.py --split book

brew install ollama && brew services start ollama && ollama pull qwen3:4b
python llm_compare.py --backend ollama --time-minilm

./setup_extension.sh
```

Then load the `extension` folder in Chrome: open `chrome://extensions`, turn on Developer mode, and click Load unpacked.

**Approximate times on a MacBook Air:**

| Step | Time |
|---|---|
| SVM | 4 to 6 min per split |
| HAN | 2 to 3 min per epoch |
| MiniLM, sentence alone | about 30 min per epoch |
| MiniLM + context | about 45 to 85 min per epoch |
| MiniLM + blurb | about 75 min per epoch |
| Extension export | about 11 min |

Keep the lid open during long runs: closing it puts the Mac to sleep even with `caffeinate`.
