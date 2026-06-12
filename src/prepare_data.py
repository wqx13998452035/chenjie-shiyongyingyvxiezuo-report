from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from src.hf_mirror import setup_hf_endpoint

HF_ENDPOINT = setup_hf_endpoint()

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_PATH = OUTPUT_DIR / "hc3_sample.csv"
SPLIT_DIR = OUTPUT_DIR / "splits"
DATASET_NAME = "Hello-SimpleAI/HC3"
RAW_DATA_FILES = [
    "open_qa.jsonl",
    "wiki_csai.jsonl",
    "medicine.jsonl",
    "finance.jsonl",
]
HUMAN_LABEL = 0
CHATGPT_LABEL = 1
SAMPLES_PER_CLASS = 500


def first_non_empty(value: Any) -> str | None:
    """Return the first useful text from strings or list-like fields."""
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    if isinstance(value, (list, tuple)):
        for item in value:
            text = first_non_empty(item)
            if text:
                return text
    return None


def iter_dataset_rows(dataset: Dataset | DatasetDict) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(dataset, DatasetDict):
        for split_name in dataset.keys():
            for row in dataset[split_name]:
                rows.append(row)
    else:
        for row in dataset:
            rows.append(row)
    return rows


def raw_file_urls() -> list[str]:
    return [
        f"{HF_ENDPOINT}/datasets/{DATASET_NAME}/resolve/main/{filename}"
        for filename in RAW_DATA_FILES
    ]


def load_hc3_dataset() -> Dataset | DatasetDict:
    """Load HC3 without relying on the old dataset script when necessary."""
    errors: list[str] = []
    for args in [(DATASET_NAME,), (DATASET_NAME, "all")]:
        try:
            return load_dataset(*args)
        except Exception as exc:
            errors.append(f"load_dataset{args}: {exc}")

    try:
        return load_dataset("json", data_files={"train": raw_file_urls()}, split="train")
    except Exception as exc:
        errors.append(f"load_dataset('json', data_files=mirror_jsonl): {exc}")
        raise RuntimeError(
            "无法下载 HC3 数据。已尝试官方数据集入口和镜像 JSONL 原始文件。\n"
            f"当前 HF_ENDPOINT={HF_ENDPOINT}。\n"
            "如果仍失败，请在浏览器检查镜像站是否能访问，或稍后重试。\n"
            + "\n".join(errors[-3:])
        ) from exc


def build_samples(rows: list[dict[str, Any]]) -> pd.DataFrame:
    human_texts: list[str] = []
    chatgpt_texts: list[str] = []

    for row in rows:
        human = first_non_empty(row.get("human_answers"))
        chatgpt = first_non_empty(row.get("chatgpt_answers"))
        if human:
            human_texts.append(human)
        if chatgpt:
            chatgpt_texts.append(chatgpt)

    if len(human_texts) < SAMPLES_PER_CLASS or len(chatgpt_texts) < SAMPLES_PER_CLASS:
        raise ValueError(
            "HC3 数据量不足，无法抽取 "
            f"{SAMPLES_PER_CLASS} 条 Human 和 {SAMPLES_PER_CLASS} 条 ChatGPT。"
        )

    rng = random.Random(SEED)
    human_sample = rng.sample(human_texts, SAMPLES_PER_CLASS)
    chatgpt_sample = rng.sample(chatgpt_texts, SAMPLES_PER_CLASS)

    df = pd.DataFrame(
        {
            "text": human_sample + chatgpt_sample,
            "label": [HUMAN_LABEL] * SAMPLES_PER_CLASS
            + [CHATGPT_LABEL] * SAMPLES_PER_CLASS,
        }
    )
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def save_train_test_split(df: pd.DataFrame) -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=df["label"],
    )
    train_df.to_csv(SPLIT_DIR / "train.csv", index=False)
    test_df.to_csv(SPLIT_DIR / "test.csv", index=False)


def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using HuggingFace endpoint: {HF_ENDPOINT}")
    dataset = load_hc3_dataset()
    df = build_samples(iter_dataset_rows(dataset))
    df.to_csv(DATA_PATH, index=False)
    save_train_test_split(df)
    print(f"Saved sampled dataset to {DATA_PATH}")
    print(f"Saved train/test splits to {SPLIT_DIR}")
    return DATA_PATH


if __name__ == "__main__":
    main()
