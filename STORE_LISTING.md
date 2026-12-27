# Chrome Web Store listing: copy and paste

Everything below goes into the Chrome Web Store developer dashboard. Images are in `docs/store/`.

## Store listing tab

**Name:** Spoiler Detector

**Summary** (shown under the name, max 132 characters):

> Blurs likely spoiler sentences in Goodreads reviews. The AI model runs on your computer, so reviews never leave your browser.

**Description:**

> Reading reviews before you start a book is risky: one careless sentence can give away the ending. Spoiler Detector reads each review on Goodreads, checks every sentence with a small AI model, and blurs the ones that look like spoilers. Click a blurred sentence whenever you want to read it.
>
> How it works
> • A small language model (MiniLM, 23 MB) runs entirely inside your browser. Review text is never sent anywhere.
> • Each review shows a short note with how many sentences were hidden.
> • A sensitivity slider lets you choose the trade-off: catch more spoilers, or blur fewer harmless sentences. At the default setting it catches about 70% of spoiler sentences and also blurs about 1 in 5 normal sentences.
> • Turn it off anytime from the toolbar button.
>
> About the model
> The model was trained and evaluated as a research project, reproducing and extending "Fine-Grained Spoiler Detection from Large-Scale Review Corpora" (Wan et al., ACL 2019). It was tested on books it never saw during training. It is best at catching deaths and endings and can miss twists written as plain facts. Full results and code: https://github.com/samirasindha/spoiler-detector
>
> Spoiler Detector is an independent project and is not affiliated with or endorsed by Goodreads.

**Category:** Productivity (or Tools)

**Language:** English

**Graphic assets:**

| Field | File |
|---|---|
| Store icon (128×128) | `docs/store/store_icon_128.png` |
| Screenshots (1280×800) | `docs/store/screenshot1.png`, `docs/store/screenshot2.png` |
| Small promo tile (440×280) | `docs/store/promo_small_440x280.png` |

**Homepage URL:** https://github.com/samirasindha/spoiler-detector

**Support URL:** https://github.com/samirasindha/spoiler-detector/issues

## Privacy practices tab

**Single purpose:**

> Blur sentences in book reviews on Goodreads that are likely to contain spoilers.

**Permission justifications:**

| Permission | Justification |
|---|---|
| `storage` | Saves the user's two settings (blurring on or off, and the sensitivity slider position) locally. |
| `offscreen` | Runs the bundled spoiler model, which uses WebAssembly, in an offscreen document. Extension service workers cannot load it. No page is shown to the user. |
| Host access to `https://www.goodreads.com/*` (content script) | Reads the text of reviews on Goodreads pages so the extension can blur sentences that are likely spoilers. Text is processed locally and never transmitted. |

**Are you using remote code?** No. All JavaScript, WebAssembly and the model are included in the package.

**Data usage:** Check **none** of the data types. The extension processes review text locally and does not collect or transmit any user data.

**Certifications:** Check all three:
- I do not sell or transfer user data to third parties, outside of the approved use cases
- I do not use or transfer user data for purposes that are unrelated to my item's single purpose
- I do not use or transfer user data to determine creditworthiness or for lending purposes

**Privacy policy URL:** https://github.com/samirasindha/spoiler-detector/blob/main/PRIVACY.md

## Distribution tab

**Visibility:** Public (or Unlisted to share by link only)

**Regions:** All regions

**Price:** Free
