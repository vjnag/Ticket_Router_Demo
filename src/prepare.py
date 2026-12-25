
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def main():
    # Read configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)["data"]

    source = params["source"]

    # Load dataset
    if source == "sample":
        df = pd.read_csv("data/sample_tickets.csv")
    else:
        raise ValueError(f"Unsupported data source: {source}")

    # Commenting out duplicate removal for sample dataset to prevent split failures
    # df = df.drop_duplicates(subset="text")

    # Split while preserving queue distribution
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["seed"],
        stratify=df["label"]
    )

    # Save prepared datasets
    output_dir = Path("data/prepared")
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    print("Dataset preparation completed!")
    print(f"Source: {source}")
    print(f"Training tickets: {len(train)}")
    print(f"Testing tickets: {len(test)}")

    print("\nTraining queue distribution:")
    print(train["label"].value_counts())

    print("\nTesting queue distribution:")
    print(test["label"].value_counts())


if __name__ == "__main__":
    main()
