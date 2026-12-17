# Predicting Housing Affordability in the U.S. (Kaggle)

Predict `AffordabilityPercentageTrue`, the share of households spending ≤30% of income on
housing, for each ZIP in July 2026. Training data covers May and June.

**Author:** Abinand K Vinod · **Final submission:** v6 (new-ZIP CV RMSE 10.71)

| File | What it is |
|---|---|
| `housing_affordability.ipynb` | The full pipeline as a Kaggle notebook: features, training, validation, prediction, `submission.csv` |
| `housing_affordability.py` | The same code as a plain script |
| `WRITEUP.md` | Full methodology: features, models, hyperparameters, training, environment |
| `steps/` | Exploratory analysis cells (EDA, 3D plots, feature tests). Not needed to reproduce. |

The competition data is **not** in this repo: the rules forbid redistributing it.

## How to reproduce

1. Open a Kaggle notebook with **CPU** acceleration, or use any Linux machine with Python 3,
   pandas, numpy, scikit-learn, LightGBM and PyTorch (CPU).
2. Attach the competition data (`train.csv`, `test.csv`, `sample_submission.csv`). On Kaggle
   it is found automatically under `/kaggle/input`. Elsewhere, set `DATA_DIR=<folder>`.
3. Import `housing_affordability.ipynb` (or run `python housing_affordability.py`) with
   `QUICK = False`, the default, and run everything. It takes about 60–70 minutes on 4 CPU cores.
4. The first cell prints the Python and library versions. The run prints validation scores
   and writes `submission.csv`.

Only the three official competition files are used. No external data, APIs or pretrained models.

## What we found in the data

| Fact | Why it matters |
|---|---|
| All 6,830 training ZIPs appear in both May and June. In test, 6,830 ZIPs are seen and 1,704 are new. | Two separate problems. |
| The May→June target correlation is 0.999, and "June = May" has RMSE 1.25. | Seen ZIPs are nearly solved by copying the last value. |
| The target drifts down about 0.33 per month, and the amount differs by state (NY −0.63, FL +0.25). | Add a state drift. Tested May→June: RMSE falls from 1.25 to 1.17. |
| The target is strongly geographic: CA ≈ 9%, WA ≈ 20%, TX ≈ 62%, OH ≈ 69%. | Nearby ZIPs' known values are the best predictors for new ZIPs. |
| Target changes are **not** related to rent changes (corr ≈ 0). | The target isn't a simple rent formula, so feature-only models plateau. |
| Income never changes between months. | It's a fixed ZIP attribute. |
| July features jumped for the same ZIPs: senior% +0.37 std, adults +0.29 std, young adults +0.32 std. | We also train on July features so the model matches the new ZIPs' July rows. |
| `RentIndex` is missing for 8.7% of train rows but only 9 test rows. | Fill it from the same ZIP's July value. |

## Experiment log (new-ZIP CV RMSE; lower is better)

| Experiment | RMSE |
|---|---|
| Features only, no geography | 13.61 |
| + raw State / Metro / City / zip3 categories | 12.32 |
| + engineered + "relative to area" features + neighbour labels, no raw high-cardinality categories | 11.99 |
| + `colsample_bytree=0.3` | 11.95 |
| Extra ideas: neighbour feature differences, residual kriging | no gain |
| LightGBM alone / CatBoost alone | 11.95 / 12.02 |
| LightGBM + CatBoost blend (0.6 / 0.4) | 11.87 |
| + zip4 average + look-alike neighbours (blend) | 11.85 |
| + extra_trees, train on June+July rows only (blend 0.75/0.25) | 11.77 |
| Extra features (family, humps, rank in state), averaged over 3 seeds | no gain (within ±0.02 seed noise) |
| + small neural network (128,64)×3 (blend LGB 0.5 / Cat 0.15 / NN 0.35) | 11.34 — public LB 9.500 |
| NN variants tested: bigger, stronger reg, quantile inputs, kNN | no better |
| Smaller networks (64,32)×5 (blend LGB 0.4 / Cat 0.1 / NN 0.5) | 11.15 — public LB 9.366 |
| Three network shapes averaged + 5 final seeds (blend LGB 0.3 / NN 0.7) | 11.04 |
| Extra model styles (SVR, Ridge) | no gain (≤ 0.01) |
| **+ PyTorch embedding net + batch-norm net (blend LGB 0.1 / MLP 0.25 / emb 0.3 / bn 0.35)** | **10.71** (MAE 7.90, R² 0.86, 71% within ±10) |

## Leaderboard findings (public, 30% of test)

| Seen-ZIP strategy (same new-ZIP predictions) | Public score |
|---|---|
| June value + state drift | **9.900** |
| June + change implied by July features | 10.416 |
| 50% June + 50% model | 10.803 |
| Model only | 11.949 |

Moving away from the June value only hurts, so seen ZIPs keep the June copy. The scores fit
roughly `0.2 × seen error + 0.8 × new error`, with the new-ZIP error ≈ 12, which matches validation.

## Final approach (v6)

1. **Seen ZIPs (80% of the test):** June value + the state's average May→June drift.
   The leaderboard tests showed that any move away from the June value scores worse.
2. **New ZIPs (20%):** blend of four models.
   - LightGBM (10%): `extra_trees`, trained on June + July rows (July features with June labels).
   - Small sklearn networks (25%): shapes (64,32), (32,16) and (64), 3 of each, averaged.
   - PyTorch embedding network (30%): learns a code for each State, Metro and zip3.
   - PyTorch batch-norm + dropout network (35%).
   - Both PyTorch designs passed a pre-registered test: 2 designs fixed in advance, a fixed 25%
     weight, and a gain of more than 0.05 required on two splits (embedding −0.16/−0.20,
     batch-norm −0.10/−0.13). CatBoost was dropped after it got 0% blend weight.
3. **Features:** rent vs income, household mix, each ZIP compared with its area, and neighbour
   labels (state, metro, zip3, zip4 and city averages, the closest ZIP numbers, and look-alike
   neighbours in the same zip3). Neighbour labels are always built without the ZIP's own label.
4. **Validation:** 5-fold over ZIPs, scoring hidden ZIPs on their July rows. Leaderboard moves
   matched validation every time: 11.77→9.900, 11.34→9.500, 11.15→9.366.

## Tested and rejected (to avoid overfitting)

- Extra engineered features (family, humps, rank in state, per-state rent curve): gains within seed noise.
- Bigger networks, stronger regularization, quantile-scaled inputs, nearest neighbours: no better.
- Any seen-ZIP strategy other than the June value: worse on the leaderboard.
- Large automated hyperparameter searches: expected gains are about the size of the ±0.02 seed noise.
- Round-2 network designs (pre-registered, fixed 20% weight, needed > 0.05 on two splits):
  embedding + batch-norm combined gained only −0.04/−0.04; finer location codes (zip4, City)
  overfit (alone 14.3) and made the blend worse (+0.18/+0.14). Stopped here; v6 is final.
