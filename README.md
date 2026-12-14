# Rental Property Revenue Prediction

Predicting the revenue of short-term rental listings from property, location and review data.

This was an individual university competition project. A baseline model was provided with a high Mean Absolute Error (MAE), and the goal was to improve on it. The dataset came from Kaggle, already split into training and test sets.

## Repository structure

| File | Contents |
|---|---|
| `Revenue_Prediction.ipynb` | The improved pipeline: feature engineering, preprocessing, model training, evaluation and test predictions |
| `baseline.py` | The baseline model |
| `train.json` | 15,268 labelled listings, including the `revenue` target |
| `test.json` | 7,635 listings without `revenue` |

## Data

| Group | Columns |
|---|---|
| Listing | `name`, `listing_type`, `room_type`, `facilities`, `cancellation` |
| Capacity | `rooms`, `bathrooms`, `beds`, `guests`, `min_nights` |
| Location | `lat`, `lon` |
| Host and reviews | `host`, `num_reviews`, `rating` |
| Target | `revenue` |

Some columns have missing values, most notably `rooms`, `guests` and `host`.

## Approach

1. **Feature engineering:** a custom `FeatureEngineer` transformer adds the character length and word count of each categorical (text) value.
2. **Validation:** the labelled data is split into training and validation sets.
3. **Target transformation:** `revenue` is log-transformed to reduce the effect of its long right tail.
4. **Numerical features:** imputation, polynomial interaction terms and scaling.
5. **Categorical features:** imputation and one-hot encoding.
6. **Modelling:** LightGBM and HGB are trained and compared on MAE.
7. **Output:** the best model predicts revenue for the test set, and predictions and metrics are saved in a compressed archive.

## Results

| Model | Training MAE | Validation MAE |
|---|---|---|
| **Histogram-based Gradient Boosting** | **7,169.77** | **8,896.77** |
| LightGBM | 7,865.21 | 9,018.43 |

Lower is better. Histogram-based Gradient Boosting (HGB) had the lowest validation MAE, so it was used for the test predictions. The margin over LightGBM is small (about 1%).

For scale, the median revenue in the training data is about 14,560, and always predicting that median gives an MAE of about 14,590.

## Possible improvements
- Split `facilities` into one indicator per amenity instead of only measuring its length.
- Add location features, such as clusters based on `lat` and `lon`.
- Use cross-validation instead of a single validation split.
- Tune hyperparameters to narrow the gap between training and validation MAE.
