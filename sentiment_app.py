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

from src.preprocessing import preprocess_text


MODEL_FILE = PROJECT_DIR / "models" / "sentiment_models.joblib"
MODEL_CHOICES = {
    "1": "Naive Bayes",
    "2": "SVM",
}


def choose_model():
    while True:
        print("\nChoose a model:")
        print("  1 - Naive Bayes")
        print("  2 - Support Vector Machine (SVM)")
        print("  q - Quit")
        choice = input("Your choice: ").strip().lower()
        if choice == "q":
            return None
        if choice in MODEL_CHOICES:
            return MODEL_CHOICES[choice]
        print("Please enter 1, 2 or q.")


def main():
    if not MODEL_FILE.exists():
        print("The trained models were not found.")
        print("Run 'python main.py' first, then start this app again.")
        return

    bundle = joblib.load(MODEL_FILE)
    models = bundle["models"]
    vectorizer = bundle["vectorizer"]

    print("=" * 50)
    print("MOVIE REVIEW SENTIMENT ANALYZER")
    print(f"Models trained on the {bundle['trained_on']} dataset")
    print("=" * 50)

    while True:
        model_name = choose_model()
        if model_name is None:
            break

        review = input("\nWrite an English movie review: ").strip()
        if not review:
            print("The review cannot be empty.")
            continue

        clean_review = preprocess_text(review)
        review_vector = vectorizer.transform([clean_review])
        prediction = models[model_name].predict(review_vector)[0]
        sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"

        print(f"\nModel: {model_name}")
        print(f"Sentiment: {sentiment}")

    print("Goodbye!")


if __name__ == "__main__":
    main()
