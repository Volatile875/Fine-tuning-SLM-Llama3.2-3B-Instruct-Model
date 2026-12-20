
import json
from pathlib import Path

DATASET_DIR = Path("dataset")

FILES = [
    "cleaned.json",
    "train.json",
    "test.json"
]



def load_json(filename):

    path = DATASET_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{filename} must contain a JSON array.")

    return data


def validate_records(records, filename):

    seen = set()

    for index, record in enumerate(records):

        messages = record.get("messages")

        if not isinstance(messages, list):
            raise ValueError(
                f"{filename}: record {index} has no messages list."
            )

        if not any(m.get("role") == "user" for m in messages):
            raise ValueError(
                f"{filename}: record {index} has no user message."
            )

        if not any(m.get("role") == "assistant" for m in messages):
            raise ValueError(
                f"{filename}: record {index} has no assistant message."
            )

        for message in messages:

            if message.get("role") not in [
                "system", "user", "assistant"
            ]:
                raise ValueError(
                    f"{filename}: invalid role at record {index}."
                )

            if not str(message.get("content", "")).strip():
                raise ValueError(
                    f"{filename}: empty message at record {index}."
                )

        fingerprint = json.dumps(
            messages,
            sort_keys=True,
            ensure_ascii=False
        )

        if fingerprint in seen:
            raise ValueError(
                f"{filename}: duplicate conversation at record {index}."
            )

        seen.add(fingerprint)

    print(f"{filename}: {len(records)} valid conversations")


def main():

    data = {}

    for filename in FILES:

        records = load_json(filename)

        validate_records(records, filename)

        data[filename] = records

    cleaned = {
        json.dumps(x["messages"], sort_keys=True, ensure_ascii=False)
        for x in data["cleaned.json"]
    }

    train = {
        json.dumps(x["messages"], sort_keys=True, ensure_ascii=False)
        for x in data["train.json"]
    }

    test = {
        json.dumps(x["messages"], sort_keys=True, ensure_ascii=False)
        for x in data["test.json"]
    }

    if train & test:
        raise ValueError("Data leakage detected between train and test.")

    if not train.issubset(cleaned) or not test.issubset(cleaned):
        raise ValueError("Train/test records are not subsets of cleaned data.")

    print("\nDataset validation successful.")

    print("Cleaned:", len(cleaned))
    print("Train:", len(train))
    print("Test:", len(test))


if __name__ == "__main__":
    main()
