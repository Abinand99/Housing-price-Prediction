# Methodology: Predicting Housing Affordability in the U.S.

**Author:** Abinand K Vinod
**Final submission:** v6 (`submission_v6_torch.csv`), produced by `housing_affordability.ipynb`
**Code:** https://github.com/Abinand99/Housing-price-Prediction

## 1. Summary

The test set mixes two different problems, so the solution handles them separately:

| Test rows | Share | Method |
|---|---|---|
| **Seen ZIPs** (in the May/June training data) | 6,830 (80%) | The ZIP's June value plus its state's average month-to-month change |
| **New ZIPs** (never in training) | 1,704 (20%) | A blend of LightGBM and three small neural-network designs |

New ZIPs carry more weight in the final score, so most of the work went into them. The final
blend scores a new-ZIP cross-validation RMSE of **10.71**, against 28.43 for always predicting
the average.

## 2. Key findings from the data

- **Every training ZIP appears in both May and June,** and the target barely changes between
  them (correlation 0.999; RMSE 1.25 for "June = May").
- **The target drifts slightly downward** (about −0.33 points per month on average), and the
  drift differs by state.
- **Location dominates.** State averages range from about 9% (CA) to about 69% (OH). Nearby
  ZIPs' known values are the strongest predictors for a new ZIP.
- **Month-to-month target changes don't follow rent changes** (correlation ≈ 0), so the
  target is not a simple formula of the given columns.
- **July features shifted for the same ZIPs.** Senior %, adults, young adults and household
  size moved by 0.2–0.4 standard deviations from June to July. Income never changes between
  months.
- **`RentIndex` is missing in 8.7% of training rows** but in only 9 test rows.

## 3. Validation strategy

Validation copies the test conditions for new ZIPs:

- **5-fold cross-validation over ZIPs** (`KFold`, shuffled, `random_state=100`). All rows of a
  ZIP fall in the same fold, so a validation ZIP is never seen in training.
- Validation ZIPs are scored on their **July feature rows** against their June label, which
  mirrors a genuinely new ZIP in the July test set.
- Every change to the final model had to improve validation on **two different fold splits**.
  New model designs were fixed before testing and had to gain more than 0.05 RMSE on both
  splits at a fixed blend weight.
- Validation tracked the public leaderboard closely: CV 11.77 → 9.900, 11.34 → 9.500,
  11.15 → 9.366.

## 4. Preprocessing

- ZIPs are read as 5-character strings, so leading zeros are kept.
- Train and test *features* are combined for preprocessing. No test labels exist or are used.
- **Missing rent:** filled from the same ZIP's median `RentIndex` across months (including
  July), then from same-month medians of the City, zip3, Metro and State, in that order.
- Missing City or Metro values become the category `"NA"`. City is made unique by prefixing
  the state.

## 5. Seen ZIPs (80% of the test)

`prediction = June value + state drift`, clipped to [0, 100].

- **State drift:** the state's average May→June change, shrunk toward the national average
  (−0.33) for small states: `(sum + national_mean × 20) / (count + 20)`.
- On May→June this cut RMSE from 1.25 to 1.17.
- Public-leaderboard comparisons confirmed it. Moving away from the June value scored worse:
  9.900 for June + drift, against 10.416 to 11.949 for the alternatives tried.

## 6. New ZIPs: features (49 feature columns plus 15 neighbour features)

**Base columns (12):** SampleSize, filled rent, AnnualMedianHouseholdIncome, OwnerPercent,
MedianHomeLengthofResidence, AvgNumberofChildren, AvgNumberofAdults, AvgHouseholdSize,
AvgGenerationsinHousehold, YoungAdultinHouseholdPercent, SeniorAdultinHouseholdPercent,
and the ZIP as a number.

**Engineered (8):**
- `lir = log(income / (40 × rent))`. Above 0 means the median household can afford the rent
  at the 30% threshold.
- `rent_inc = 12 × rent / income`, `log(income)`, `log(rent)`.
- Children per adult and income per person.
- OwnerPercent × lir and RenterPercent × lir.

**Relative to area (28):** for log income, log rent, lir, OwnerPercent, children, length of
residence and senior %, the ZIP's value minus the same-month mean of its zip3, Metro, State
and City.

**State** as a categorical column (1).

**Neighbour features (15), built from training labels only:**
- **Smoothed group averages** of the June target for State, Metro, zip3 and City (smoothing
  strength 20, 5, 5 and 3), plus the number of known ZIPs in each group.
- The first-4-digit ZIP average (smoothing strength 3).
- **Closest ZIP numbers:** distance-weighted average target of the 1, 3 and 8 nearest known ZIP
  numbers (weight = 1 / (1 + distance)), the distance to the nearest one, and the spread
  across the 8.
- **Look-alike neighbours:** known ZIPs in the same zip3, weighted by similarity in lir, owner
  % and children (Gaussian weights with scales 0.3, 15 and 0.12).

**Leakage control:** a ZIP's own label is never used to build its own features. For
training rows, neighbour features come from an inner 5-fold split (`random_state=11`). For
validation and test rows, they come from the training ZIPs only.

**Training rows:** each training ZIP contributes its **June row and its July row**, both
labelled with the June target. The July rows put the model on the same feature distribution
as the new ZIPs, which only have July features. Dropping May rows scored slightly better.

## 7. New ZIPs: models

All models use squared-error loss, i.e. they minimise RMSE.

| Model | Blend weight | Settings |
|---|---|---|
| **LightGBM** | 0.10 | `learning_rate=0.02`, `num_leaves=31`, `min_child_samples=40`, `subsample=0.8` (every iteration), `colsample_bytree=0.3`, `reg_lambda=5`, `extra_trees=True`. Early stopping (300 rounds) in CV; the final model uses 1.15 × the mean best iteration count. |
| **Small scikit-learn networks** | 0.25 | `MLPRegressor` with three shapes, (64, 32), (32, 16) and (64,), 3 networks each, averaged. `alpha=0.01`, `batch_size=256`, up to 300 epochs, early stopping on an internal 10% split (patience 20). Inputs: median imputation and standard scaling. |
| **PyTorch embedding network** | 0.30 | Learned embeddings for State, Metro and zip3 (size min(8, (n+1)//2 + 1); unseen categories map to a reserved index), joined to the scaled numeric features. Body: Linear 64 → ReLU → Dropout 0.1 → Linear 32 → ReLU → Linear 1. |
| **PyTorch batch-norm network** | 0.35 | Linear 64 → BatchNorm → ReLU → Dropout 0.2 → Linear 32 → BatchNorm → ReLU → Dropout 0.2 → Linear 1. |

**Both PyTorch networks:** AdamW (learning rate 2e-3, weight decay 1e-4), batch size 256, up
to 300 epochs, early stopping on an internal random 10% split (patience 20, keep the best
weights). Each model averages 3 networks with different seeds.

**Blend weights** were chosen by grid search (step 0.05) on the out-of-fold predictions.
CatBoost was tested and received weight 0, so it is switched off (`USE_CATBOOST = False`).

## 8. Final prediction

1. Train every model on all 6,830 training ZIPs, averaging **5 seeds** (0–4) per model.
2. Blend with the weights above to get a June-level value for each new ZIP.
3. Add the state drift to move it to July.
4. Seen ZIPs use Section 5.
5. Clip every prediction to [0, 100] and write the file in `sample_submission.csv` order.

## 9. Results

| Stage | New-ZIP CV RMSE |
|---|---|
| Features only, no geography | 13.61 |
| + location and neighbour features (LightGBM) | 11.95 |
| + tuning (`extra_trees`, June + July rows) | 11.77 |
| + small neural networks | 11.15 |
| + mix of three network shapes, 5 seeds | 11.04 |
| **+ PyTorch embedding and batch-norm networks (final, v6)** | **10.71** |

Final model: MAE 7.90, R² 0.86, 71% of new-ZIP predictions within ±10 points.

## 10. What did not help (rejected to avoid overfitting)

- Extra engineered features (family composites, distance-from-middle, rank within state,
  per-state rent curves). Gains were within the ±0.02 seed noise.
- Bigger networks, stronger regularisation, quantile-scaled inputs, k-nearest-neighbours,
  SVR, Ridge. No better.
- Combining embeddings and batch-norm in one network gained only 0.04, below the 0.05 bar.
- Finer location embeddings (zip4, City) overfit: 14.3 alone, and they made the blend worse.
- Any seen-ZIP method other than June + drift.

## 11. Computational environment

- **Hardware:** CPU only, 4 cores, under 2 GB of RAM used. No GPU is needed.
- **Operating system:** Linux (x86_64). The notebook also runs on a standard Kaggle CPU
  notebook.
- **Software:** Python 3 with pandas, numpy, scikit-learn, LightGBM, PyTorch (CPU) and
  matplotlib. All are open source (BSD/MIT). The first code cell prints the exact Python and
  library versions in use.
- **Runtime:** about 60–70 minutes for a full run (`QUICK = False`).
- **Randomness:** all seeds are fixed (fold splits, LightGBM, scikit-learn and PyTorch).
  Different library versions or CPUs can shift neural-network results in the last decimals.

## 12. How to reproduce

1. Create a Kaggle notebook with **CPU** acceleration, or use any Linux machine with
   Python 3 and the libraries above.
2. Attach the competition data (`train.csv`, `test.csv`, `sample_submission.csv`). The code
   finds `train.csv` under `/kaggle/input` automatically. Elsewhere, set `DATA_DIR`.
3. Import `housing_affordability.ipynb`, or run `DATA_DIR=<folder> python housing_affordability.py`.
4. Keep `QUICK = False` (the default) and run all cells.
5. The notebook prints the validation scores and writes `submission.csv`.

## 13. Data and tools statement

- Only the three official competition files were used. No external datasets, APIs,
  pretrained models, synthetic data or manual labelling.
- Test-set *features* were used for rent filling, area averages and July training rows. No
  test labels exist or were used.
- Development used an AI coding assistant (Claude) to help write and test the code. All
  modelling ran on the competition data only.
