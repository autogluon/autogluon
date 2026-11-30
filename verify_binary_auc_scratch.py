"""Run the FAQ example on a tiny binary classification problem."""

import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from markdown_it import MarkdownIt
from sklearn.metrics import roc_auc_score

from autogluon.tabular import TabularPredictor

FAQ = Path(__file__).resolve().parent / "docs/tutorials/tabular/tabular-faq.md"
PROBABILITY_HEADING = "## Which classes do predicted probabilities correspond to?"


def main(mode: str) -> None:
    train_data = pd.DataFrame(
        {
            "signal": list(range(-32, 0)) + list(range(1, 33)),
            "outcome": ["churn"] * 32 + ["stay"] * 32,
        }
    )
    test_data = pd.DataFrame(
        {"signal": [-8, 8, -12, 12], "outcome": ["churn", "stay", "churn", "stay"]},
        index=[41, 11, 56, 23],
    )
    with TemporaryDirectory() as output_dir:
        predictor = TabularPredictor(
            label="outcome", positive_class="churn", path=output_dir, verbosity=0
        ).fit(
            train_data,
            hyperparameters={"RF": {"n_estimators": 8, "random_state": 0}},
            fit_weighted_ensemble=False,
            num_cpus=1,
            num_gpus=0,
        )
        assert predictor.positive_class == "churn"
        assert predictor.class_labels == ["stay", "churn"]
        proba = predictor.predict_proba(test_data, as_multiclass=False)
        assert proba.index.equals(test_data.index)
        pd.testing.assert_series_equal(
            proba,
            predictor.predict_proba(test_data)[predictor.positive_class],
            check_dtype=False,
            check_names=False,
        )

        direct_auc = roc_auc_score(test_data[predictor.label], proba)
        print(f"ROC AUC with raw labels and P(churn): {direct_auc:.1f}")
        assert math.isclose(direct_auc, 0.0)

        faq_section = FAQ.read_text().split(PROBABILITY_HEADING, 1)[1].split("\n## ", 1)[0]
        examples = [
            token.content
            for token in MarkdownIt().parse(faq_section)
            if token.type == "fence" and "roc_auc_score" in token.content
        ]
        if mode == "before":
            assert examples == []
            print("Baseline FAQ provides no ROC AUC example with aligned labels.")
            return

        assert len(examples) == 1, "Expected an aligned ROC AUC example in the FAQ"
        (example,) = examples
        assert example.strip() == """from sklearn.metrics import roc_auc_score

is_positive = test_data[predictor.label] == predictor.positive_class
y_score = predictor.predict_proba(test_data, as_multiclass=False)
auc = roc_auc_score(is_positive, y_score)""".strip()
        is_positive = test_data[predictor.label] == predictor.positive_class
        y_score = predictor.predict_proba(test_data, as_multiclass=False)
        auc = roc_auc_score(is_positive, y_score)
        print(f"ROC AUC from patched FAQ example: {auc:.1f}")
        assert math.isclose(auc, 1.0)


if __name__ == "__main__":
    (mode,) = sys.argv[1:]
    assert mode in {"before", "after"}
    main(mode)
