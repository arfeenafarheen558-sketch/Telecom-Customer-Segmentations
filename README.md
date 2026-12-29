# Telecom Customer Segmentation

React + Vite + Tailwind frontend for the uploaded
`Telecom_Customer_Segmentation_Sklearn` project. That project's
`train_model.py` is the only ML source. `StandardScaler` + `KMeans` are
retrained in Python with identical settings, exported to JSON, and applied
in the browser — no backend, no API, and the `.pkl` is not used directly
(per your instructions; the export comes from retraining the same pipeline,
not from deserializing the pickle).

## ML core (unchanged from the project)

- `StandardScaler` on the 6 named features
- `KMeans(n_clusters=4, random_state=42, n_init=10)`
- Silhouette score for evaluation
- Features: tenure_months, monthly_charge, total_charge, data_usage_gb,
  call_minutes, support_calls

## Real results (all 400 customers)

| Metric | Value |
|---|---|
| Silhouette score | 0.1653 |
| Segment 0 | 95 customers |
| Segment 1 | 113 customers |
| Segment 2 | 96 customers |
| Segment 3 | 96 customers |

Every number, the cluster centers, and the segment profiles are written by
`ml/train.py` — nothing is typed in by hand. A silhouette score around 0.17
means the four segments overlap somewhat rather than being sharply separated,
which is realistic for customer usage data — the Home page says this plainly
rather than dressing it up.

## Browser segmentation

`src/predict.js` applies `(x - mean) / scale` from the fitted
`StandardScaler`, then finds the nearest of the 4 fitted cluster centers by
squared Euclidean distance in that scaled space — exactly what
`StandardScaler.transform` followed by `KMeans.predict` does. Verified
against `model.fit_predict()` on all 400 rows in the source CSV: 400/400
exact cluster match.

The project's own `predict.py` sample customer (15 months tenure, $23.25
monthly charge, $325.21 total charge, 23.1 GB data, 469 call minutes, 10
support calls) is assigned **Segment 3** here, matching the source script.

## Segment profiles

For each segment, the app shows the average of each raw (unscaled) feature
across customers actually assigned to that segment — real, computed values,
not invented labels. On the Segmentation page, a customer's own inputs are
tagged high/typical/low relative to the dataset's overall mean and standard
deviation, computed live from the same numbers, not a fixed description.

## Retraining

```bash
pip install pandas scikit-learn numpy
python ml/train.py
```

Writes `src/model.json` from `ml/telecom_customers.csv` (the project's
original CSV, copied in unchanged).

## Running

```bash
npm install
npm run build     # output in dist/
npm run dev
```

## Netlify

- Build command: `npm run build`
- Publish directory: `dist`

`netlify.toml` sets both plus an SPA redirect.

## Pages

1. **Home** — what clustering does here, silhouette score, pipeline, honest caveat
2. **Dataset** — columns used, feature summary, sample rows, CSV download
3. **Customer Segmentation** — all 6 inputs, assigned segment, segment profile vs. this customer
4. **Model Results** — silhouette score, cluster counts, cluster visualization (monthly charge vs. data usage), cluster centers

## Structure

```
ml/train.py                    project's pipeline, unchanged params, JSON export
ml/telecom_customers.csv       original dataset (copy)
src/model.json                 scaler stats, cluster centers, real metrics, profiles
src/predict.js                 browser-side scale + nearest-center assignment
src/pages/                     Home, Dataset, Segmentation, Results
public/telecom_customers.csv   downloadable dataset
```

## Not carried over from the source project

- `app.py` (Streamlit UI) — excluded per your no-Streamlit requirement.
- The `.pkl` file — not used; the model is re-derived from `train_model.py`'s
  own code and exported as data, per your "do not use the .pkl directly"
  requirement.
