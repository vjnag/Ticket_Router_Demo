
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from sklearn.metrics import accuracy_score, f1_score

from src.features import Featurizer
from src.model import FastText, collate
from src.tracking import setup_mlflow


MODEL_DIR = Path("models")


def batches(xs, ys, size, shuffle, rng):
    indices = list(range(len(xs)))

    if shuffle:
        rng.shuffle(indices)

    for i in range(0, len(indices), size):
        chunk = indices[i:i + size]

        batch_x = [xs[j] for j in chunk]
        batch_y = torch.tensor(
            [ys[j] for j in chunk],
            dtype=torch.long
        )

        yield batch_x, batch_y


@torch.no_grad()
def evaluate(model, xs, ys, size=512):
    model.eval()

    predictions = []

    for batch_x, _ in batches(xs, ys, size, False, None):
        ids, offsets = collate(batch_x)
        logits = model(ids, offsets)
        predictions.extend(logits.argmax(dim=1).tolist())

    return {
        "accuracy": accuracy_score(ys, predictions),
        "macro_f1": f1_score(ys, predictions, average="macro")
    }


def main():

    # 1. Read configuration
    with open("params.yaml") as file:
        params = yaml.safe_load(file)

    fp = params["features"]
    tp = params["train"]

    random.seed(tp["seed"])
    np.random.seed(tp["seed"])
    torch.manual_seed(tp["seed"])

    rng = random.Random(tp["seed"])

    # 2. Load datasets
    train = pd.read_csv("data/prepared/train.csv")
    test = pd.read_csv("data/prepared/test.csv")

    labels = sorted(train["label"].unique())
    label_to_id = {label: i for i, label in enumerate(labels)}

    y_train = [label_to_id[x] for x in train["label"]]
    y_test = [label_to_id[x] for x in test["label"]]

    # 3. Build vocabulary from training data only
    featurizer = Featurizer.fit(
        train["text"],
        ngrams=fp["ngrams"],
        min_count=fp["min_count"],
        buckets=fp["buckets"]
    )

    x_train = [
        featurizer.transform_one(text)
        for text in train["text"]
    ]

    x_test = [
        featurizer.transform_one(text)
        for text in test["text"]
    ]

    print("Vocabulary size:", len(featurizer.vocab))
    print("Embedding rows:", featurizer.num_embeddings)

    # 4. Create model
    model = FastText(
        num_embeddings=featurizer.num_embeddings,
        dim=tp["dim"],
        num_classes=len(labels)
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=tp["lr"]
    )

    steps_per_epoch = (
        len(x_train) + tp["batch_size"] - 1
    ) // tp["batch_size"]

    total_steps = tp["epochs"] * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: max(0.0, 1.0 - step / total_steps)
    )

    loss_function = nn.CrossEntropyLoss(reduction="sum")

    # 5. Start MLflow experiment
    setup_mlflow()

    with mlflow.start_run(
        run_name=f"fasttext-h{tp['dim']}-ng{fp['ngrams']}"
    ) as run:

        mlflow.log_params({
            **{f"feature_{k}": v for k, v in fp.items()},
            **tp,
            "data_source": params["data"]["source"],
            "vocabulary_size": len(featurizer.vocab),
            "number_of_classes": len(labels),
            "training_records": len(x_train)
        })

        start_time = time.time()

        # 6. Training loop
        for epoch in range(tp["epochs"]):

            model.train()
            total_loss = 0.0

            for batch_x, batch_y in batches(
                x_train,
                y_train,
                tp["batch_size"],
                True,
                rng
            ):

                ids, offsets = collate(batch_x)

                optimizer.zero_grad()

                logits = model(ids, offsets)
                loss = loss_function(logits, batch_y)

                loss.backward()
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()

            # 7. Evaluate after each epoch
            metrics = evaluate(model, x_test, y_test)

            average_loss = total_loss / len(x_train)

            mlflow.log_metrics({
                "train_loss": average_loss,
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"]
            }, step=epoch)

            print(
                f"Epoch {epoch + 1}/{tp['epochs']} | "
                f"Loss: {average_loss:.4f} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['macro_f1']:.4f}"
            )

        training_seconds = time.time() - start_time

        mlflow.log_metric("train_seconds", training_seconds)

        # 8. Save trained model
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        torch.save(
            model.state_dict(),
            MODEL_DIR / "model.pt"
        )

        np.savez(
            MODEL_DIR / "weights.npz",
            embedding=model.embedding.weight.detach().numpy(),
            fc_weight=model.fc.weight.detach().numpy(),
            fc_bias=model.fc.bias.detach().numpy()
        )

        featurizer.save(MODEL_DIR / "featurizer.json")

        config = {
            "labels": labels,
            "dim": tp["dim"],
            "num_embeddings": featurizer.num_embeddings,
            "mlflow_run_id": run.info.run_id,
            "data_source": params["data"]["source"]
        }

        with open(MODEL_DIR / "config.json", "w") as file:
            json.dump(config, file, indent=2)

        final_metrics = {
            **metrics,
            "train_seconds": training_seconds
        }

        Path("metrics").mkdir(exist_ok=True)

        with open("metrics/fasttext.json", "w") as file:
            json.dump(final_metrics, file, indent=2)

        print("\nTraining completed!")
        print("Final metrics:", final_metrics)
        print("Model saved in:", MODEL_DIR)


if __name__ == "__main__":
    main()
