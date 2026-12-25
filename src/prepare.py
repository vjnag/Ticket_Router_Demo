
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

OUT = Path("data/prepared")


def load_ag_news():
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news")
    names = ds["train"].features["label"].names

    output = []

    for split in ("train", "test"):
        df = ds[split].to_pandas()

        output.append(
            pd.DataFrame({
                "text": df["text"],
                "label": [names[i] for i in df["label"]]
            })
        )

    return output[0], output[1]


def main():
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)["data"]

    source = params["source"]

    if source == "ag_news":
        train, test = load_ag_news()

    elif source == "sample":
        df = pd.read_csv("data/sample_tickets.csv")
        df = df.drop_duplicates(subset="text")

        train, test = train_test_split(
            df,
            test_size=params["test_size"],
            random_state=params["seed"],
            stratify=df["label"]
        )

    else:
        raise ValueError(f"Unsupported source: {source}")

    OUT.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    print(f"Source: {source}")
    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")

    print("\nTraining label distribution:")
    print(train["label"].value_counts())


if __name__ == "__main__":
    main()
