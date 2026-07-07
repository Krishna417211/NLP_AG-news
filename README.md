# AG News Topic Classifier API

A runnable **FastAPI** service that classifies news text into one of four
topics — **World / Sports / Business / Sci-Tech** — converted from the original
`AG_news.ipynb` notebook.

> **Honest scope note up front:** the original notebook only did text
> preprocessing and **TF-IDF feature extraction** — it never trained a
> classifier. To turn it into a real *input → output* service, this conversion
> adds the natural next step: a **LogisticRegression** classifier on top of the
> notebook's TF-IDF features. That classifier is the only modelling added
> beyond the notebook; everything else (cleaning, tokenizing, lemmatizing,
> `TfidfVectorizer(max_features=5000)`) is the notebook's own code.

The original notebook is preserved untouched at [`AG_news.ipynb`](./AG_news.ipynb).

---

## Quickstart

```bash
# 1. install (also installs the local `agnews` + `app` packages via -e .)
pip install -r requirements.txt

# 2. run the API — the trained model is committed, so this works immediately
uvicorn app.main:app --reload

# 3. open the interactive Swagger docs
#    http://127.0.0.1:8000/docs
```

The trained model (`artifacts/model.joblib`, ~330 KB) is **committed**, so a
fresh clone runs the API with no training step. On the **first** request the
service downloads a few small NLTK data files (tokenizer/stopwords/lemmatizer);
this needs internet once, then is cached.

Retrain from scratch (downloads the dataset automatically, ~40 s):

```bash
python -m agnews.train
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Endpoints

| Method | Path             | Description                                             |
|--------|------------------|---------------------------------------------------------|
| GET    | `/health`        | Liveness check + whether the model artifact is present. |
| GET    | `/model/info`    | Model type, classes, dataset, and test accuracy.        |
| POST   | `/predict`       | Classify a single news text.                            |
| POST   | `/predict/batch` | Classify a list of texts.                               |
| GET    | `/docs`          | Interactive Swagger UI.                                 |

### curl

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"NASA discovers water on a distant exoplanet"}'
```

```json
{
  "text": "NASA discovers water on a distant exoplanet",
  "class_index": 4,
  "category": "Sci/Tech",
  "confidence": 0.9962,
  "probabilities": {"World": 0.0025, "Sports": 0.0004, "Business": 0.0009, "Sci/Tech": 0.9962}
}
```

### Python

```python
import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"text": "Manchester United wins the championship final in overtime"},
)
print(r.json()["category"])  # -> "Sports"
```

---

## Model & dataset

- **Dataset — AG News** (Zhang et al., 2015): 120,000 training + 7,600 test news
  snippets, 4 balanced classes (World, Sports, Business, Sci/Tech). It is
  **auto-downloaded in code** (`agnews.data.download_dataset`) from a public
  GitHub mirror and cached under `data/` — **no Kaggle account needed**. The raw
  CSVs are gitignored.
- **Preprocessing (notebook's own):** combine `Title + Description`, strip URLs,
  lowercase, expand a couple of contractions, keep letters only, NLTK
  word-tokenize, remove English stopwords, WordNet-lemmatize.
- **Features:** `TfidfVectorizer(max_features=5000)` (from the notebook).
- **Classifier (added):** `LogisticRegression(max_iter=1000)`.

### Measured performance

Evaluated on the **official AG News test split** (7,600 rows the model never saw
during training):

| Metric   | Value  |
|----------|--------|
| Accuracy | **0.906** |
| Macro F1 | 0.91   |

Per class F1: Sports 0.96, World 0.91, Sci/Tech 0.88, Business 0.87.

---

## Honest notes & caveats

- **The classifier is an addition, not the notebook's work.** The notebook
  stopped at feature extraction. If you only want the notebook's exact output
  (the TF-IDF matrix shape), run `python notebooks/ag_news_pipeline.py`.
- **No data leakage:** accuracy is reported on the held-out official test split,
  which is entirely separate from the 120k training rows; the TF-IDF vocabulary
  is fit on training data only.
- **TF-IDF is bag-of-words:** it ignores word order and context, so genuinely
  ambiguous or very short headlines can be misclassified, and Business vs.
  Sci-Tech is the most confusable pair (see per-class F1). A transformer model
  would score higher (~94-95%) at much greater cost — deliberately not used here
  to keep the service light and dependency-free.
- **First-request latency:** the very first call triggers a one-time NLTK data
  download; subsequent calls are fast.

---

## Project layout

```
.
├── app/                       # FastAPI service (main.py, schemas.py)
├── src/agnews/
│   ├── data.py                #   auto-download + load AG News
│   ├── pipeline.py            #   clean_text + NLTK preprocess (notebook's code)
│   ├── model.py               #   TF-IDF + LogisticRegression wrapper
│   └── train.py               #   train, evaluate, save committed artifact
├── notebooks/ag_news_pipeline.py   # clean importable conversion of the notebook
├── artifacts/
│   ├── model.joblib           #   committed trained model (runs out of the box)
│   └── model_info.json        #   committed metrics/metadata (served at /model/info)
├── tests/test_api.py          # end-to-end API tests
├── AG_news.ipynb              # ORIGINAL notebook (untouched)
├── requirements.txt
└── pyproject.toml
```
