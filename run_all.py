from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hf_mirror import setup_hf_endpoint

HF_ENDPOINT = setup_hf_endpoint()
from src import evaluate, prepare_data, train_distilbert, train_tfidf_lr, visualize


def run_step(name: str, func) -> None:
    print(f"\n========== {name} ==========")
    try:
        func()
    except Exception as exc:
        raise RuntimeError(f"步骤失败：{name}。错误信息：{exc}") from exc


def main() -> None:
    print(f"Using HuggingFace endpoint: {HF_ENDPOINT}")
    run_step("Prepare HC3 Data", prepare_data.main)
    run_step("Train TF-IDF + Logistic Regression", train_tfidf_lr.main)
    run_step("Train DistilBERT", train_distilbert.main)
    run_step("Visualize Results", visualize.main)
    run_step("Generate Report", evaluate.main)
    print("\nAll steps completed successfully.")
    print(f"Project outputs are saved under: {PROJECT_ROOT / 'outputs'}")
    print(f"Report files are saved under: {PROJECT_ROOT / 'report'}")


if __name__ == "__main__":
    main()
