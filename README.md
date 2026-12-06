# IPL Chase Win Predictor

A live win-probability model for the second innings of an IPL match, ball by ball.
The core is a **neural network written from scratch in NumPy** (sigmoid activation and backpropagation, no deep-learning library),
plus a playable 3D browser game that shows the model and eight comparison models updating live.

Course: PGDM Advanced Machine Learning (BAAML525), own case study.

## Live demo

After you turn on GitHub Pages (Settings, then Pages, branch `main`, folder `/root`), the game opens at:

`https://YOUR-USERNAME.github.io/ipl-chase-win-predictor/`

Open it on a laptop with an internet connection (it loads the three.js library from a CDN).
You can pick a stadium and teams, bat or bowl, press 0/1/2/3/4/6/W/Wd/NB, replay four real IPL chases and take over from any ball.

## What the model does

Given the match situation after each legal ball, it outputs the chance that the chasing team wins.

- **Network:** 13 inputs, 32 sigmoid hidden neurons, 1 sigmoid output. Trained with Adam, cross-entropy loss and early stopping.
- **Ensemble:** five copies trained from different random starts and averaged. When the five agree the model is right 96% of the time; when they disagree most, 63%.
- **Gradient check:** backpropagation matches numerical gradients to about 1.3e-11.
- **13 inputs:** runs left, balls left, wickets left, current run rate, required run rate, target, target minus venue par, team-strength (Elo) gap, toss, runs and wickets in the last 3 overs, momentum rate, momentum gap.

## Data and split

- 1,185 usable IPL second innings (20-over chases), 137,887 deliveries.
- Split by whole match: 759 train, 189 validation, 237 test matches. The same 237 test matches are used for every model.
- Elo, venue par and momentum use only earlier balls or earlier matches (no future information).
- Extra check: trained on seasons up to 2019, tested on 2020 onwards: 79.9% accuracy.

## Results on the 237 unseen matches (every ball)

| Measure | Value |
|---|---|
| Accuracy | 77.2% |
| Precision | 81.8% |
| Recall | 77.7% |
| F1 | 79.7% |
| AUC | 0.869 |
| Log-loss | 0.449 |
| Brier score | 0.149 |
| Calibration error (ECE) | 0.051 |

Model comparison (same test matches):

| Model | Accuracy |
|---|---|
| Our neural network | 77.2% |
| Support vector machine | 76.8% |
| Logistic regression | 76.7% |
| Gradient boosting | 76.1% |
| Random forest | 75.7% |
| Decision tree | 75.5% |
| AdaBoost | 75.4% |
| Simple rule | 69.5% |
| Always back the chasers | 57.7% |

The comparison models use the 6 basic match-state inputs; our network also uses venue, team strength, toss and momentum.

Other findings: runs left and wickets left matter most (permutation importance); SMOTE on the rare comeback situations catches about 3 times more comebacks (202 to 653) at a precision cost (64% to 54%); the model treats some teams unevenly (up to about 14 points).

## Repository layout

| Folder or file | What it is |
|---|---|
| `index.html` | The playable 3D game (live demo) |
| `notebook/` | `IPL_Advanced_Model.ipynb` plus the data it needs (`deliveries.csv.gz`, `test_match_ids.txt`). Run all cells top to bottom |
| `arena_source/` | Source files used to build `index.html` |
| `demo/` | `IPL_3D_Lab.html`, interactive 3D views of the model (needs internet for Plotly) |
| `slides/` | Presentation (`.pptx`) |
| `deck_source/` | Source of the longer web slide deck |
| `figures/` | Charts and screenshots |
| `results/` | Result numbers and player-impact tables (Win Probability Added) |
| `scripts/` | Python scripts that built the data, trained models and made charts |

## How to run the notebook

```
pip install -r requirements.txt
jupyter notebook notebook/IPL_Advanced_Model.ipynb
```

Keep `deliveries.csv.gz` and `test_match_ids.txt` in the same folder as the notebook. It also runs in Google Colab (upload the three files).

## Limits (please read)

- It does not know the batters, bowlers, pitch or weather.
- Gains over simple models are small: logistic regression is within about one point of the network.
- Probabilities on the very first balls swing a lot because rates are measured from very few balls.
- It is a teaching project, **not for betting**.

## Data credit

Ball-by-ball IPL data in the Cricsheet format, taken from the public repository `ritesh-ojha/IPL-DATASET`. Credit to Cricsheet and that repository for the data.

## Licence

MIT, see `LICENSE`.
