from pathlib import Path

import pandas as pd


def read_reviews(folder):
    reviews = []
    for file_path in sorted(Path(folder).glob("*.txt")):
        reviews.append(file_path.read_text(encoding="utf-8"))
    return reviews


def build_split(dataset_path, split_name):
    positive = read_reviews(Path(dataset_path) / split_name / "pos")
    negative = read_reviews(Path(dataset_path) / split_name / "neg")

    rows = [{"review": text, "sentiment": 1} for text in positive]
    rows += [{"review": text, "sentiment": 0} for text in negative]
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


def create_small_dataset(dataframe, samples_per_class=500):
    positive = dataframe[dataframe["sentiment"] == 1].sample(
        n=samples_per_class, random_state=42
    )
    negative = dataframe[dataframe["sentiment"] == 0].sample(
        n=samples_per_class, random_state=42
    )
    return pd.concat([positive, negative]).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)


def save_split(train_data, test_data, output_folder):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    train_data.to_csv(output_folder / "train.csv", index=False)
    test_data.to_csv(output_folder / "test.csv", index=False)


def prepare_and_save(aclimdb_path, output_dir):
    aclimdb_path = Path(aclimdb_path)
    output_dir = Path(output_dir)

    print("Reading the original aclImdb files...")
    train_data = build_split(aclimdb_path, "train")
    test_data = build_split(aclimdb_path, "test")
    save_split(train_data, test_data, output_dir / "large")

    small_train = create_small_dataset(train_data)
    small_test = create_small_dataset(test_data)
    save_split(small_train, small_test, output_dir / "small")

    print(f"Large: {len(train_data)} train, {len(test_data)} test")
    print(f"Small: {len(small_train)} train, {len(small_test)} test")


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    raw_data = project_dir / "aclImdb_v1" / "aclImdb"
    prepared_data = project_dir / "data" / "processed"
    prepare_and_save(raw_data, prepared_data)
