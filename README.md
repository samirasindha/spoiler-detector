# Spoiler Detector

I reproduced a published spoiler-detection paper (Wan et al., ACL 2019), tested whether its results hold up on books the model has never seen, and shipped the best model as a Chrome extension that blurs spoiler sentences on Goodreads. The model runs entirely in the browser, so reviews never leave your computer.

![Spoiler Detector demo](docs/spoiler-detector-demo.gif)

*The extension on its demo page (sample reviews I wrote about public-domain novels). The slider trades off how many spoilers it catches against how many normal sentences it blurs.*

## What I did

1. **Reproduced the paper.** I rebuilt its setup on a 60,089-review subset of its Goodreads data (about 4% of the original) and trained the paper's baseline (an SVM) and its main neural model (HAN).
2. **Fine-tuned a small modern model.** MiniLM (22M parameters), with and without the sentences around each target sentence.
3. **Tested on unseen books.** This is my main extension. The paper split reviews at random, so the same book shows up in training and test. I added a second split where test books never appear in training.
4. **Gave the model the book's blurb**, with a control run that gives each book the wrong blurb.
5. **Broke results down by genre**, with one question fixed in advance: are mystery spoilers harder to catch than romance spoilers?
6. **Built the Chrome extension**, with the model shrunk to 23 MB and checked against Python sentence by sentence.

Every model's settings were fixed before it saw the test set, each model was scored on test once, and every final run is logged. Analyses I added after seeing test scores are labeled that way. Full details are in [REPORT.md](REPORT.md).

## Main results

AUC ranks every sentence in the test set by how likely it is to be a spoiler (1.0 is perfect, 0.5 is random). AUC(d.) does the same inside each review and averages, which is closer to what the extension does. Brackets are 95% bootstrap confidence intervals.

**Reproduction (random split, same as the paper):**

| Model | Paper AUC / AUC(d.) | Mine AUC | Mine AUC(d.) |
|---|---|---|---|
| SVM (word counts) | 0.744 / 0.790 | 0.741 [0.728, 0.753] | 0.741 [0.724, 0.757] |
| HAN | 0.901 / 0.884 | 0.857 [0.840, 0.872] | 0.837 [0.824, 0.851] |
| MiniLM + nearby sentences | n/a | 0.832 [0.814, 0.849] | 0.855 [0.842, 0.867] |

**Unseen books (my book split):**

| Model | AUC | AUC(d.) |
|---|---|---|
| SVM | 0.716 [0.705, 0.727] | 0.754 [0.741, 0.768] |
| HAN | 0.828 [0.812, 0.844] | 0.835 [0.823, 0.846] |
| MiniLM + nearby sentences | 0.822 [0.808, 0.835] | 0.860 [0.849, 0.871] |
| MiniLM + nearby sentences + book blurb | 0.809 [0.787, 0.829] | **0.873** [0.863, 0.882] |

What I take from this:

- **The SVM reproduces** (the paper's 0.744 is inside my interval). **HAN reproduces in direction but not in size**: 0.857 vs 0.901, which I attribute to training on about 4% of the paper's data. HAN overfit after one epoch, which fits that explanation.
- **On unseen books, the paper's HAN loses its edge.** On seen books HAN beats MiniLM on overall AUC (paired test: +0.025, clear). On unseen books that gap disappears (+0.005, not clear), while MiniLM's lead at ranking sentences within a review grows from 0.018 to 0.025 (both clear). My reading: HAN leans more on memorizing book-specific words like character names.
- **The blurb's content helps.** It beats the wrong-blurb control at within-review ranking (+0.007, clear). Adding any book text costs a little overall AUC, and the wrong blurb pays that cost too.
- **Genre:** no clear difference between mystery and romance for any model. The model ranking holds in all four big genres.

## The Chrome extension

The extension uses MiniLM with nearby sentences, trained on the unseen-books split. I exported it to ONNX and quantized it to int8 (91 MB to 23 MB, dev AUC 0.835 to 0.831). It runs with transformers.js in an offscreen document, splits each review into sentences, and blurs the ones above a cut-off you pick with a slider. Click a blurred sentence to read it.

The slider is calibrated on the dev set:

| Slider ("catch this share of spoilers") | Normal sentences also blurred |
|---|---|
| 50% | 9.7% |
| 70% (default) | 20.6% |
| 85% | 36.6% |

A parity test runs the same dev reviews through Python and through the extension's JavaScript: token ids match exactly, rank correlation is 0.9994, and the blur decision is the same for 231 of 231 sentences at the default setting.

## Questions I'd expect

**Why reproduce a paper instead of building something new?**
Reproducing first tells me whether my pipeline is right. If my SVM had scored 0.65 instead of 0.74, I'd know something was broken before trusting anything else. It also gave me a fair baseline for the parts that are new: the unseen-books split, the blurb model and the extension.

**Why is your HAN so far below the paper's?**
I trained on 42,062 reviews; the paper used about 1.1 million. A linear SVM stops improving with a lot less data, so mine matched the paper, but a neural model keeps improving. The training log backs this up: dev AUC peaked after the first epoch and then fell while training loss kept dropping. I couldn't train on the full data on a MacBook Air, so I report the gap instead of hiding it.

**Why does the unseen-books split matter?**
A real extension sees new books all the time. On a random split, a model can learn that "Dumbledore" shows up in spoilers and get credit for it. On my book split, overall AUC dropped for every model, but ranking within a review mostly held. So the models still find the spoilers inside a review; their scores just aren't on the same scale from one new book to the next. That's why the extension uses a slider instead of a fixed cut-off.

**How do you know the blurb really helps and isn't just extra text?**
That's what the control run is for. I trained the same model giving every book a different book's blurb. If extra text were the whole story, the wrong blurb would help as much as the right one. It didn't: the real blurb beat it at within-review ranking (+0.007, clear in a paired test).

**Where does it fail?**
On the demo page it catches deaths and endings ("Beth dies", "drowns in the Grimpen Mire at the end") but misses reveals written as plain facts ("The villain is Stapleton"). It also blurs some harmless closing lines like "Four stars, would reread." Spoilers in the training data tend to come late in reviews (the paper found this too), so the model seems to have learned that late sentences are riskier.

## Repo layout

| File | What it does |
|---|---|
| `prepare_data.py` | Builds the 60k-review subset and freezes both splits |
| `svm_baseline.py`, `han.py`, `finetune.py` | The three model families |
| `paired_compare.py`, `genre_breakdown.py` | Paired tests and genre breakdown (post-test analyses) |
| `llm_compare.py` | Zero-shot Gemini comparison (built and dry-run tested, not run; see report) |
| `export_onnx.py`, `setup_extension.sh`, `extension/` | Browser model and Chrome extension |
| `CONTRACT.md` | Rules fixed before testing, plus a change log |
| `results/final_runs.log` | Every test run, in order |

The dataset is for academic use only and can't be redistributed, so it isn't in this repo. `REPORT.md` explains how to download it and rerun everything.

## Credits

Data and baseline setup: Mengting Wan, Rishabh Misra, Ndapa Nakashole and Julian McAuley, "Fine-Grained Spoiler Detection from Large-Scale Review Corpora", ACL 2019. MiniLM checkpoint: sentence-transformers/all-MiniLM-L6-v2.

Samira Sindha · [LinkedIn](https://www.linkedin.com/in/samirasindha/)
