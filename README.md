# Spoiler Detector

**A 2019 spoiler-detection model looks strong until you test it on books it has never seen. Then its advantage disappears. A 23 MB model I trained holds up better, beats a local LLM by a wide margin at 1/290 of the time, and runs privately in your browser as a Chrome extension.**

![Spoiler Detector demo](docs/spoiler-detector-demo.gif)

*The extension on its demo page (sample reviews I wrote about public-domain novels). The slider trades off how many spoilers it catches against how many normal sentences it blurs.*

[Install from the Chrome Web Store](https://chromewebstore.google.com/detail/spoiler-detector/fnbjpdecfdhdjpdncffepfbdpcnpknej) · [Full report](REPORT.md)

## What I found

The best-known spoiler dataset (1.38M Goodreads reviews, Wan et al., ACL 2019) was evaluated with a random split: reviews of the same book land in both training and test. A real spoiler blocker sees new books every day, so I added a split where test books never appear in training, and compared three models on both.

| Model | Seen books AUC | Unseen books AUC | Unseen books AUC(d.) |
|---|---|---|---|
| SVM (word counts) | 0.741 | 0.716 | 0.754 |
| HAN (the paper's main neural model) | **0.857** | 0.828 | 0.835 |
| MiniLM + nearby sentences (mine, 22M parameters) | 0.832 | 0.822 | **0.860** |

AUC ranks every sentence by how likely it is to be a spoiler (1.0 is perfect, 0.5 is random). AUC(d.) does the same inside each review, which is what a spoiler blocker actually does. Confidence intervals are in the report.

- **The paper's model leans on memorizing books.** On seen books, HAN beats MiniLM on overall AUC (paired test: +0.025, clear). On unseen books that lead disappears (+0.005, not significant).
- **A small pretrained model generalizes better.** MiniLM's lead at ranking spoilers within a review grows on unseen books, from +0.018 to +0.025 (both clear). It already knows English, so it can rely on how spoilers are phrased instead of on character names.
- **Knowing the book helps, and the control proves it.** Giving MiniLM the book's blurb improved within-review ranking on unseen books to 0.873. A control run that gives every book the wrong blurb showed the gain comes from the blurb's content, not from extra text (+0.007, clear).
- **A small trained model beats a general LLM here.** On a frozen sample of 300 unseen-book reviews, a local LLM (Qwen3 4B through Ollama, zero-shot) scored 0.536 AUC, barely above chance. My MiniLM scored 0.787 on the same sentences, and it took 0.05 seconds per review on my laptop against the LLM's 15.4 seconds.
- **Every model's scores drift between unfamiliar books,** even when its within-review ranking holds. So the extension uses a calibrated slider instead of one fixed cut-off.

## How I know the numbers are right

I didn't start with the new ideas. I first rebuilt the paper's setup on a 60,089-review subset and checked that my pipeline gives its numbers:

- **The dataset matched exactly:** 1,378,033 reviews, 3.22% spoiler sentences.
- **The paper's baseline reproduced:** SVM AUC 0.741, with the paper's 0.744 inside my 95% interval.
- **The paper's HAN reproduced in direction but not in size:** 0.857 vs 0.901. I trained on about 4% of the paper's data, and the training log shows HAN overfitting after one epoch, which fits that explanation.

After that, every new experiment followed the same rules: splits frozen before any model existed, settings chosen on dev only, each model scored on test once, every test run logged, and analyses done after seeing test scores labeled as such.

## The Chrome extension

I exported the unseen-books MiniLM to ONNX and quantized it (91 MB to 23 MB; dev AUC 0.835 to 0.831). It runs with transformers.js inside the browser, so reviews never leave your computer.

| Slider ("catch this share of spoilers") | Normal sentences also blurred (dev) |
|---|---|
| 50% | 9.7% |
| 70% (default) | 20.6% |
| 85% | 36.6% |

Porting a model to the browser can quietly change what it computes. I found one such bug (the browser library shortened long sentence pairs differently from Python) and fixed it. A parity test now runs the same dev reviews through Python and through the extension: 0 token mismatches, rank correlation 0.9994, and the same blur decision for 231 of 231 sentences at the default setting.

## Questions I'd expect

**Isn't this just a reproduction of a 2019 paper?**
The reproduction is the foundation, not the result. Matching the paper's baseline is how I know my pipeline is right. The results that matter are new: the paper's model loses its edge on unseen books, a small pretrained model generalizes better, the blurb helps through its content, and the whole thing ships as a private, on-device extension.

**Why not just use an LLM?**
I tested that. A 4-billion-parameter LLM running locally answered almost every sentence with 0 or 100 and caught only 13% of spoilers (while flagging 6% of normal sentences). My 22M-parameter model, about a hundredth of its size, beat it by 0.25 AUC in a paired test and ran about 290 times faster. Bigger cloud LLMs would likely do better, but they'd cost money per review and send people's reading to a server, which is the opposite of what a private spoiler blocker should do.

**Why is your HAN below the paper's?**
I trained on 42,062 reviews; the paper used about 1.1 million. A linear SVM stops improving with much less data, so mine matched the paper, but a neural model keeps improving. My dev AUC peaked after the first epoch and then fell while training loss kept dropping. I report the gap instead of hiding it.

**Why does the unseen-books split matter?**
On a random split, a model can learn that a character's name shows up in spoilers and get credit for it. That doesn't help on the next book someone opens. Testing on unseen books measures what a real extension would face.

**How do you know the blurb helps and isn't just extra text?**
I trained the same model with every book given a different book's blurb. If extra text explained the gain, the wrong blurb would help just as much. It didn't: the real blurb beat it in a paired test on the same reviews.

**Where does it fail?**
It catches deaths and endings ("Beth dies", "drowns in the Grimpen Mire at the end") but misses reveals written as plain facts ("The villain is Stapleton"), and it blurs some harmless closing lines like "Four stars, would reread." Spoilers in the training data tend to come late in reviews, so the model has learned that late sentences are riskier.

## Repo layout

| File | What it does |
|---|---|
| `prepare_data.py` | Builds the 60k-review subset and freezes both splits |
| `svm_baseline.py`, `han.py`, `finetune.py` | The three model families |
| `paired_compare.py`, `genre_breakdown.py` | Paired tests and genre breakdown (post-test analyses) |
| `llm_compare.py` | Local LLM comparison (Qwen3 4B via Ollama, free) on a frozen 300-review sample |
| `export_onnx.py`, `setup_extension.sh`, `extension/` | Browser model and Chrome extension |
| `CONTRACT.md` | Rules fixed before testing, with a change log |
| `results/final_runs.log` | Every test run, in order |

The dataset is for academic use only and can't be redistributed, so it isn't in this repo. `REPORT.md` explains how to download it and rerun everything.

## Credits

Data and baseline setup: Mengting Wan, Rishabh Misra, Ndapa Nakashole and Julian McAuley, "Fine-Grained Spoiler Detection from Large-Scale Review Corpora", ACL 2019. MiniLM checkpoint: sentence-transformers/all-MiniLM-L6-v2.

Samira Sindha · [LinkedIn](https://www.linkedin.com/in/samirasindha/)
