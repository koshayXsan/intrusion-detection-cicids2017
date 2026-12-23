# Intrusion detection on CIC-IDS2017

Looks at network connections and says whether each one is normal or one of nine kinds of attack. I compared a CNN, an LSTM, a CNN + LSTM and a Random Forest to see which works best.

**The Random Forest won.** It caught 99.94% of the attacks in the test set, flagged 0.23% of normal traffic by mistake, and trained in 6 seconds.

![Scores of the four models](figures/models.png)

| Model | Macro F1 | Attacks caught | False alarms | Training time |
|---|---|---|---|---|
| **Random Forest** | **0.91** | **99.94%** | **0.23%** | **6 s** |
| CNN | 0.83 | 99.75% | 1.03% | 61 s |
| CNN + LSTM | 0.83 | 99.78% | 1.40% | 72 s |
| LSTM | 0.73 | 99.31% | 0.89% | 524 s |

Scores are on 339,154 test rows that no model saw during training. Macro F1 counts rare attacks as much as common ones. Times are from an M5 MacBook Pro.

**[See results.ipynb](results.ipynb) for all the charts, the reasons behind each choice and where the best model goes wrong.**

## Where this came from

This started as a team project at VIT, and the old notebook is in [`original/`](original/). This version is my own rebuild. The first one had problems that could make its scores look better than they were:

- Rare attacks were multiplied **before** splitting the data, so the test was full of near copies of training rows.
- Repeated rows could land in both training and the test.
- The test set was also used to decide when to stop training.

Now the data is split first, repeats are removed, and only the training part is balanced.

## What I found

- **Simple beat complicated.** The columns are separate measurements in no special order, which likely suits decision trees better than CNNs and LSTMs.
- **Accuracy hides the differences.** All four models are around 99% accurate, but the networks raise 4 to 6 times more false alarms than the Random Forest.
- **Squeezing the 39 columns down to 5 with an autoencoder** made training faster and the scores slightly worse.
- **Bot is the weak spot.** The model finds 98% of Bot traffic, but it's right only about half the time when it says Bot.

## Limits

- The data was recorded in a lab in 2017, and training and test rows come from the same recordings. Real traffic would be harder.
- Heartbleed has 2 test rows and Infiltration has 7, so their scores don't say much.
- Each model was trained once and wasn't tuned.

## Run it

Needs Python 3.11 or newer. The dataset (over 1 GB) downloads from Kaggle the first time.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pytest                      # check that everything works
python train.py --quick     # small test run, a few minutes
python train.py             # the full run
jupyter notebook results.ipynb
```

`results/` already has my scores, and models with a score are skipped. Add `--redo` to train them again.

| File | What it does |
|---|---|
| `data.py` | Downloads, cleans, splits and balances the data |
| `models.py` | The models |
| `train.py` | Trains and scores them, saves to `results/` |
| `results.ipynb` | Turns the scores into charts |
| `tests/` | Checks that no test row leaks into training |
