# Movie Review Sentiment Analysis

This university project classifies English movie reviews as positive or negative.
It compares two classical machine learning models:

- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)

The models are tested with a small dataset and with the complete Stanford Large
Movie Review Dataset. The project also includes a terminal application where a
user can choose a model and analyse a new review.

## Dataset

The data comes from the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).
It contains 25,000 training reviews and 25,000 test reviews, divided equally
between positive and negative labels.

The project uses two scenarios:

- small: 1,000 train and 1,000 test reviews;
- large: 25,000 train and 25,000 test reviews.

Download `aclImdb_v1.tar.gz` from the Stanford page and extract it inside the
project. Before training, this folder must exist:

```text
aclImdb_v1/aclImdb/train/pos/
```

The dataset is not included in this repository. Download it from the Stanford website and extract it as described above.

## Setup

The verified project environment uses Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

When using Git Bash, activate the environment with:

```bash
source .venv/Scripts/activate
```

The application can also be started without activation. This is the safest
command when more than one Python installation is present:

```bash
./.venv/Scripts/python.exe sentiment_app.py
```

## Train and evaluate

Run both the small and large experiments:

```powershell
python main.py
```

For a faster check with only the small dataset:

```powershell
python main.py --small-only
```

Training creates the plots in `results/` and saves both trained classifiers in
`models/sentiment_models.joblib`.

## Interactive application

After training, start the terminal application:

```powershell
python sentiment_app.py
```

The program first asks whether to use Naive Bayes or SVM. It then asks for an
English movie review and prints `POSITIVE` or `NEGATIVE`. The menu appears again
after every prediction, so another model can be selected.

Example:

```text
Choose a model:
  1 - Naive Bayes
  2 - Support Vector Machine (SVM)
  q - Quit
Your choice: 2

Write an English movie review, for instance: The story was boring and much too long.

Model: SVM
Sentiment: NEGATIVE
```
