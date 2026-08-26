import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"

if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
    command = [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]
    result = subprocess.run(command)
    raise SystemExit(result.returncode)

import joblib
import pandas as pd

from data.prepare_data import prepare_and_save
from src.evaluation import (
    compute_metrics,
    plot_comparison,
    plot_training_time_comparison,
    print_classification_report,
)
from src.naive_bayes_model import predict_naive_bayes, train_naive_bayes
from src.preprocessing import preprocess_dataset, vectorize_texts
from src.svm_model import predict_svm, train_svm


DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_DIR = PROJECT_DIR / "models"


def run_experiment(dataset_size):
    print(f"\n===== {dataset_size.upper()} DATASET =====")
    folder = DATA_DIR / dataset_size
    train_data = pd.read_csv(folder / "train.csv")
    test_data = pd.read_csv(folder / "test.csv")
    print(f"Train reviews: {len(train_data)} | Test reviews: {len(test_data)}")

    train_data = preprocess_dataset(train_data)
    test_data = preprocess_dataset(test_data)
    x_train, x_test, vectorizer = vectorize_texts(
        train_data["clean_review"], test_data["clean_review"]
    )
    y_train = train_data["sentiment"].values
    y_test = test_data["sentiment"].values

    nb_model, nb_time = train_naive_bayes(x_train, y_train)
    nb_predictions, _ = predict_naive_bayes(nb_model, x_test)
    nb_results = compute_metrics(y_test, nb_predictions, "Naive Bayes")
    print_classification_report(y_test, nb_predictions, "Naive Bayes")

    svm_model, svm_time = train_svm(x_train, y_train)
    svm_predictions, _ = predict_svm(svm_model, x_test)
    svm_results = compute_metrics(y_test, svm_predictions, "SVM")
    print_classification_report(y_test, svm_predictions, "SVM")

    nb_results["dataset"] = dataset_size
    svm_results["dataset"] = dataset_size
    plot_comparison([nb_results, svm_results], dataset_size, RESULTS_DIR)

    models = {"Naive Bayes": nb_model, "SVM": svm_model}
    times = {"Naive Bayes": nb_time, "SVM": svm_time}
    return [nb_results, svm_results], models, vectorizer, times


def print_summary(results):
    print("\n===== FINAL RESULTS =====")
    print(f"{'Model':<15} {'Data':<8} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 67)
    for item in results:
        print(
            f"{item['model']:<15} {item['dataset']:<8} "
            f"{item['accuracy']:<10.4f} {item['precision']:<10.4f} "
            f"{item['recall']:<10.4f} {item['f1_score']:<10.4f}"
        )


def save_models(models, vectorizer, dataset_size):
    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "models": models,
        "vectorizer": vectorizer,
        "trained_on": dataset_size,
    }
    model_path = MODEL_DIR / "sentiment_models.joblib"
    joblib.dump(bundle, model_path, compress=3)
    print(f"\nModels saved in: {model_path}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the sentiment models")
    parser.add_argument(
        "--small-only",
        action="store_true",
        help="run only the small experiment (useful for a quick test)",
    )
    args = parser.parse_args()

    sizes = ["small"] if args.small_only else ["small", "large"]
    RESULTS_DIR.mkdir(exist_ok=True)
    data_is_missing = any(
        not (DATA_DIR / size / "train.csv").exists() for size in sizes
    )
    if data_is_missing:
        raw_data = PROJECT_DIR / "aclImdb_v1" / "aclImdb"
        if not (raw_data / "train" / "pos").exists():
            raise SystemExit(
                "Dataset not found. Download aclImdb and read the setup section in README.md."
            )
        prepare_and_save(raw_data, DATA_DIR)

    all_results = []
    training_times = {
        "Naive Bayes": {},
        "SVM": {},
    }

    final_models = None
    final_vectorizer = None
    for size in sizes:
        results, final_models, final_vectorizer, times = run_experiment(size)
        all_results.extend(results)
        for model_name, value in times.items():
            training_times[model_name][size] = value

    print_summary(all_results)
    if len(sizes) == 2:
        plot_training_time_comparison(training_times, RESULTS_DIR)

    save_models(final_models, final_vectorizer, sizes[-1])
    print("Run 'python sentiment_app.py' to test your own movie reviews.")


if __name__ == "__main__":
    main()
