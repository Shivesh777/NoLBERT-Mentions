# NoLBERT-Mentions

Kalshi lists contracts that pay a dollar if a company's executives say a given word, such as "Tariff" or "AI / Artificial Intelligence", on their next earnings call. NoLBERT-Mentions forecasts these contracts. It reads what the firm's executives said on its two previous calls through [NoLBERT-Calls-2023](https://github.com/Shivesh777/NoLBERT-Calls), an encoder that has read no text dated after 2023, and adds the word's mention history at the firm. Because the encoder has read nothing written after 2023, its forecasts for later calls carry no hindsight from its training text.

This repository holds the code, the trained model and the aggregate results behind the paper *NoLBERT Calls It: What Managers Will Say, and When the Market Knows It* (`paper/nolbert_mentions.pdf`).

## Results

Except for the look-ahead test, every test is on calls after the encoder's text ends. Every choice was made on earlier calls, never on the test contracts. Lower Brier scores are better; 95% intervals resample whole calls.

| Test | Metric | NoLBERT-Mentions |
|---|---|---|
| **Synthetic contracts** from 2025–26 calls (70,231) | Brier [95% CI] / AUC | **0.1221** [0.1202, 0.1240] / 0.887 |
| | Brier reduction over the word's history alone | 2.7%: 0.0034 [0.0027, 0.0038] |
| **Kalshi contracts** from April–November 2026 calls (4,581 with a price an hour before) | Brier [95% CI] / AUC | **0.1893** [0.1821, 0.1960] / 0.789 |
| | Brier reduction over the word's history alone | 2.3% |
| **Model + Kalshi price**, a week before the call | Brier reduction over the price alone | **2.3%**: 0.0040 [0.0018, 0.0062] |
| **Price discovery**, from a week out to the hour of the call | share of the model–price gap the price closes | 0.32, the share the outcomes justify (0.32) |
| **Trading** on the disagreement, after fees (1,154 test contracts) | profit per contract | **+5.4 cents** (*t* = 3.7); the price alone +0.3 |
| **Look-ahead premium** of a backtest (heads trained on calls before 2012) | Brier lead on 2013–23 minus lead on 2025–26 | 0.0010, against 0.0053 for FinBERT-Calls |

How to read the table:
- **Synthetic contracts.** Real contracts are too few to train on, so every call of a Kalshi company since 2006 is paired with the words Kalshi lists for that company and labelled from the transcript under Kalshi's settlement rule. The labels reproduce Kalshi's own settlements on 99.6% of real contracts.
- **Word history.** A logistic regression on nine features of the word's past mentions at the firm (Brier 0.1255 on the synthetic test, 0.1938 on Kalshi). It is the bar the text has to clear.
- **The market.** An hour before the call the price is the better forecaster (Brier 0.1626). A week out, it has not yet absorbed what is in the firm's previous calls. It then moves toward the model, as far as the outcomes justify, and by the hour of the call the text adds nothing.
- **Trading.** Buy the side the combined forecast favours once its expected profit after Kalshi's fee clears a margin chosen on earlier calls; one contract per signal, held to settlement. Every quarter of the test period is profitable.
- **Look-ahead premium.** All heads trained on calls before 2012. Each encoder's lead over NoLBERT-Calls-2012 (text up to 2012) on the 2013–23 calls, which the 2023 encoders read, minus its lead on the 2025–26 calls, which none read. NoLBERT-Calls-2012 is the best or tied encoder in every test year from 2013 to 2026.

**Against encoders adapted to the same calls** (the same head with text and word history, ten seeds each):

| Encoder, adapted to US calls up to 2023 | Pretraining text | Synthetic Brier | Kalshi Brier | Look-ahead premium |
|---|---|---|---|---|
| **NoLBERT-Calls-2023** (NoLBERT-Mentions) | 1976–1995 | 0.1221 | 0.1893 | 0.0010 |
| FinBERT-Calls-2023 | financial text, including earnings calls from 2004–19 | 0.1215 | 0.1888 | 0.0053 |
| DeBERTa-Calls-2023 | web text, no date control | 0.1220 | 0.1899 | 0.0012 |
| ChronoBERT-Calls-2023 | text dated up to 2023 | 0.1226 | 0.1904 | 0.0006 |

The four are statistically indistinguishable on both tests: across ten seeds, a single head's Brier score varies as much as the gaps between encoders. What separates them is how far their backtests can be trusted; FinBERT-Calls' is flattered 5.5 times as much as NoLBERT-Calls'. Every number in the paper is in `paper/figures/src/agg/`.

## How it works

1. **Contracts.** Kalshi's earnings-call mention markets (public API) are matched to S&P Capital IQ transcripts (WRDS). A word counts if the company's speakers say it, or its plural or possessive, at least as often as the contract's threshold ("(3+ times)").
2. **Model.** The frozen encoder embeds up to 64 passages of 180 words from each of the firm's two previous calls (executives only), typed by call and by section: prepared remarks or answers in the Q&A. The question "What can you tell us about *word*?" attends to them. The question, what it attended to, seven cosine statistics and the nine word-history features enter a two-layer MLP, which outputs a negative-binomial distribution for the number of mentions; P(said) is P(count ≥ threshold).
3. **Training.** Negative-binomial likelihood of the count plus cross-entropy of the outcome, on 435,233 synthetic contracts from 7,938 calls before 2024. The learning rate and the stopping epoch are chosen on the 2024 calls. The released model averages ten heads of 0.66 million parameters each; the ten train in about 14 minutes on one T4 once the passages are embedded.
4. **Price.** For each horizon from 168 hours to 1 hour before the call, a logistic regression on logit(price) and logit(model), fitted on the Kalshi contracts of calls before April 2026.

Settings are in `kit/config.py`; the paper's Section 4 and Appendix A give the details.

## Use the model

```bash
git clone https://github.com/Shivesh777/NoLBERT-Mentions && cd NoLBERT-Mentions
pip install -r requirements.txt
git clone https://github.com/Shivesh777/NoLBERT-Calls ../NoLBERT-Calls
python kit/tools/collect_models.py ../NoLBERT-Calls    # joins and checks the encoder's weights, links them into models/
python kit/tests/check_encoder.py nolbert_calls_2023   # PASS: the same tokens and embeddings as ours
python kit/predict.py --demo                           # an invented example
```

```python
import sys; sys.path.insert(0, "kit")
from predict import MentionModel, split_passages

m = MentionModel()                 # NoLBERT-Calls-2023 and the ten heads in heads/nolbert_mentions/main_full
last_call = [("pres", "Thank you, and good afternoon. Revenue grew ..."), ("qa", "On tariffs, we have moved ...")]
call_before = [("pres", "Good morning. It was a solid quarter ..."), ("qa", "We are watching interest rates ...")]
p = m.predict(["Tariff", "AI / Artificial Intelligence", "Recession (3+ times)"],
              prev1=split_passages(last_call), prev2=split_passages(call_before),
              history=[{"said_last": 1, "share_last8": 0.5}, {"said_last": 1, "share_last8": 1.0}, {}])
m.with_price(p, price=[0.80, 0.93, 0.10], hours=168)    # combined with the Kalshi price a week before the call
```

- **Calls** are given as the executives' turns in order, `(section, text)` with section `"pres"` (prepared remarks) or `"qa"` (answers in the Q&A). `split_passages` cuts them the way the training data were cut.
- **Words** are Kalshi's titles: `/` separates alternatives and `(3+ times)` sets the threshold.
- **Word history.** The nine features are listed in `kit/predict.py`. Features left out default to "not said in the last eight calls", so pass them when you have them. The text-only heads, `MentionModel("heads/nolbert_mentions/main_text")`, use none.
- **Price.** `with_price` applies P = 1 / (1 + exp(−(a + b·logit(price) + c·logit(p)))), with a, b and c for each horizon in `heads/nolbert_mentions/price_combiner.json`.
- **On the full data** (see Reproduce), `python kit/train_head.py nolbert_calls_2023 --variant full --heads heads/nolbert_mentions/main_full` predicts every contract with the released heads instead of training new ones.

## Repository

| Path | What it holds |
|---|---|
| `heads/nolbert_mentions/` | The trained model: `main_full/` (ten heads, text and word history), `main_text/` (three text-only heads), `price_combiner.json`, and each run's settings and training curves in `run.json` |
| `kit/` | The model and every experiment. `head.py` is the model, `train_head.py` trains it and `predict.py` applies it. `embed.py` and `encoders.py` embed the passages. `baselines.py`, `stack_price.py` (adds the price), `forecast_price.py`, `trading.py` and `evaluate.py` run the protocol, and `run_encoder.sh` runs all of it for one encoder. `compare_encoders.py`, `seed_check.py`, `temporal.py`, `text_analysis.py`, `price_plus.py` and `make_tables.py` are the analyses. `config.py` holds every setting and `metrics.py` every metric. |
| `kit/tests/` | `check_encoder.py` checks that an encoder embeds exactly as ours did; fake data and a tiny fake encoder test the whole kit without licensed data |
| `kit/tools/` | `collect_models.py` puts the released encoder in `models/` |
| `build/` | The data. `wrds/` downloads the transcripts, `kalshi/` pulls Kalshi's contracts and hourly prices (public API, no key), `match/` matches Kalshi calls to transcripts and counts the words, `build_dataset.py` builds the tables the kit reads, and `export_paper_aggregates.py` writes the paper's aggregate results |
| `paper/` | The paper (LaTeX and PDF). `figures/src/` makes every figure, table and number in it from the aggregate results in `figures/src/agg/` |

## Reproduce

**The paper, from the aggregate results** (no licensed data needed):

```bash
cd paper/figures/src
python make_figures.py agg .. && python make_tables.py agg ../../tables && python make_numbers.py agg ../../numbers.tex
cd ../.. && latexmk -pdf nolbert_mentions.tex
```

The figures use the Inter font if it is installed (`fonts-inter` on Debian and Ubuntu).

**Everything, from the raw data.** This needs a WRDS subscription to the Capital IQ transcripts. The scripts expect this layout:

```
workspace/
├── NoLBERT-Mentions/   this repository; data/, emb/, models/ and results/ are created here and git-ignored
├── NoLBERT-Calls/      the encoder (see "Use the model")
├── data/               Capital IQ transcripts (step 1)
└── work/               Kalshi pulls, matches and word counts (steps 2 and 3)
```

```bash
# 1. transcripts, from workspace/ (resumable; WRDS asks for a password and a Duo approval)
python NoLBERT-Mentions/build/wrds/1_download_ciq_transcripts.py --username YOUR_WRDS_ID

# 2. Kalshi contracts and hourly prices (each script is resumable: repeat it until it reports nothing left)
mkdir -p work/data/kalshi && cd work/data/kalshi
python ../../../NoLBERT-Mentions/build/kalshi/kalshi_inventory.py
python ../../../NoLBERT-Mentions/build/kalshi/kalshi_candles.py 3600
python ../../../NoLBERT-Mentions/build/kalshi/kalshi_candles_live.py
cd ../..

# 3. from work/: match Kalshi calls to transcripts, count the words and build the tables (prints counts only)
B=../NoLBERT-Mentions/build
python $B/match/01_kalshi_series_names.py
python $B/match/02_match_calls.py
python $B/match/03_scan_mentions.py 2000-2026 3600              # repeat until "files left 0"
python $B/match/04_labels_vs_kalshi.py                           # agreement with Kalshi's settlements
python $B/build_dataset.py calls && python $B/build_dataset.py contracts
python $B/build_dataset.py passages 3600                         # repeat until "left 0"
python $B/build_dataset.py card

# 4. from NoLBERT-Mentions/: the experiments
cd ../NoLBERT-Mentions
python kit/baselines.py
bash kit/run_encoder.sh nolbert_calls_2023    # embed; three heads each: text, text + history, pre-2012; price; trading
export NM_RESULTS=results/seeds10             # the ten-seed run behind the main results
python kit/embed.py nolbert_calls_2023
python kit/train_head.py nolbert_calls_2023 --variant full --seeds 0 1 2 3 4 5 6 7 8 9
python kit/stack_price.py nolbert_calls_2023 main_full
unset NM_RESULTS
```

Notes:
- **Non-US firms.** The download takes US calls by default. Kalshi also lists some non-US companies; to include them, as the paper does, run `python $B/nonus_kalshi_companies.py` after step 3's `02_match_calls.py`, download again with `--extra-companies work/_work/kalshi_extra_companyids.txt`, and repeat `02` and `03`.
- **Kalshi keeps listing contracts,** so a later pull gives a larger Kalshi test set than the paper's, pulled on 18 November 2026. The splits are fixed by date.
- **Speed.** Embedding the 410,919 passages takes about an hour on one T4; the kit also runs on a CPU, slowly.
- **The comparison encoders** (NoLBERT-Calls-2012 and FinBERT-, DeBERTa- and ChronoBERT-Calls) are not released. With them in `models/`, `bash kit/run_encoder.sh <encoder>` runs each, and the analyses follow: copy `paper/figures/src/agg/word_categories.csv` to `results/`, then run `kit/seed_check.py`, `kit/compare_encoders.py`, `kit/make_tables.py`, `kit/temporal.py`, `kit/text_analysis.py`, `kit/price_plus.py brier` and `kit/price_plus.py trading`, and finally `build/export_paper_aggregates.py view`, `main` and `rest`, which write `paper/figures/src/agg/`.

**A test without licensed data** (about two minutes on a laptop CPU):

```bash
export NM_DATA=/tmp/nm/data NM_MODELS=/tmp/nm/models NM_EMB=/tmp/nm/emb NM_RESULTS=/tmp/nm/results NM_TEST_ENCODER=fake_encoder
python kit/tests/make_fake_data.py && python kit/tests/make_fake_encoder.py
python kit/baselines.py && bash kit/run_encoder.sh fake_encoder
```

## Authors

Kevin Foley, Jonathan Hartadi, Shivesh Prakash, Hino Wirachapong Suwanphibun and Swapnil Vatsal, University of California, Berkeley.

## Citation

```bibtex
@misc{foley2026nolbertmentions,
  title        = {{NoLBERT} Calls It: What Managers Will Say, and When the Market Knows It},
  author       = {Foley, Kevin and Hartadi, Jonathan and Prakash, Shivesh and Suwanphibun, Hino Wirachapong and Vatsal, Swapnil},
  year         = {2026},
  howpublished = {Working paper, University of California, Berkeley},
  url          = {https://github.com/Shivesh777/NoLBERT-Mentions}
}
```

The encoder: *NoLBERT-Calls: Reading Earnings Calls Without Hindsight*, [arXiv:2611.19849](https://arxiv.org/abs/2611.19849) and [SSRN 7707939](https://ssrn.com/abstract=7707939).

## Data and licence

- **Code:** MIT licence (`LICENSE`).
- **Transcripts:** S&P Capital IQ transcripts from WRDS are licensed. This repository contains no transcript text, passages, embeddings or per-contract data; the build scripts print and export aggregates only.
- **Trained heads** are fitted on features of that text and are for research use.
- **Kalshi data** come from Kalshi's public API. The repository includes only aggregate results and Kalshi's public word titles.
- **Encoder:** NoLBERT-Calls-2023, from NoLBERT (Kakhbod and Li).
