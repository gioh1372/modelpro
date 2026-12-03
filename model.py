"""Data validation, training, evaluation, and prediction for equipment faults."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "제품유형",
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
]
NUMERIC_FEATURES = FEATURES[1:]
TARGET = "고장여부"
CASE_ID = "사례ID"
PRODUCT_TYPES = ("L", "M", "H")
THRESHOLD = 0.5


@dataclass(frozen=True)
class Evaluation:
    accuracy: float
    fault_recall: float
    fault_precision: float
    fault_f1: float
    confusion: list[list[int]]
    missed_faults: int
    false_alarms: int
    baseline_accuracy: float
    baseline_missed_faults: int
    baseline_false_alarms: int


@dataclass
class ModelBundle:
    pipeline: Pipeline
    numeric_ranges: dict[str, tuple[float, float]]
    evaluation: Evaluation
    training_rows: int
    evaluation_rows: int


def load_csv_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Read a CSV without modifying its source and return actionable parse errors."""
    try:
        frame = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename}: UTF-8 CSV 파일인지 확인해 주세요.") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{filename}: CSV에 읽을 데이터가 없습니다.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"{filename}: CSV 형식을 확인해 주세요. ({exc})") from exc

    if frame.empty:
        raise ValueError(f"{filename}: 데이터 행이 없습니다.")
    return frame


def _row_numbers(mask: pd.Series) -> str:
    rows = (mask[mask].index + 2).tolist()
    shown = ", ".join(str(row) for row in rows[:10])
    if len(rows) > 10:
        shown += f", ... (총 {len(rows)}행)"
    return shown


def validate_feature_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate required input columns and return normalized model features."""
    missing_columns = [column for column in FEATURES if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"필수 입력 열이 없습니다: {', '.join(missing_columns)}")

    source = frame.reset_index(drop=True)
    cleaned = source[FEATURES].copy()
    errors: list[str] = []

    product = cleaned["제품유형"].astype("string").str.strip()
    product_missing = product.isna() | product.eq("").fillna(False)
    product_invalid = ~product_missing & ~product.isin(PRODUCT_TYPES)
    if product_missing.any():
        errors.append(f"제품유형 빈값: { _row_numbers(product_missing) }행")
    if product_invalid.any():
        values = sorted(product[product_invalid].dropna().unique().tolist())
        errors.append(
            f"제품유형은 L/M/H만 사용할 수 있습니다 "
            f"(행 { _row_numbers(product_invalid) }, 확인값: {values})."
        )
    cleaned["제품유형"] = product

    for column in NUMERIC_FEATURES:
        raw = cleaned[column]
        text = raw.astype("string").str.strip()
        missing = raw.isna() | text.eq("").fillna(False)
        converted = pd.to_numeric(raw, errors="coerce")
        invalid = ~missing & converted.isna()
        non_finite = converted.notna() & ~np.isfinite(converted)

        if missing.any():
            errors.append(f"{column} 빈값: { _row_numbers(missing) }행")
        if invalid.any():
            errors.append(f"{column} 숫자가 아닌 값: { _row_numbers(invalid) }행")
        if non_finite.any():
            errors.append(f"{column} 유한한 숫자가 아닌 값: { _row_numbers(non_finite) }행")
        cleaned[column] = converted.astype(float)

    if errors:
        raise ValueError("\n".join(errors))
    return cleaned


def validate_training_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate the six inputs and the binary training label."""
    features = validate_feature_data(frame)
    if TARGET not in frame.columns:
        raise ValueError(f"학습 자료에 필수 정답 열 '{TARGET}'이 없습니다.")

    target_source = frame[TARGET].reset_index(drop=True)
    target_text = target_source.astype("string").str.strip()
    target_missing = target_source.isna() | target_text.eq("").fillna(False)
    target = pd.to_numeric(target_source, errors="coerce")
    target_invalid = ~target_missing & ~target.isin((0, 1))
    if target_missing.any() or target_invalid.any():
        errors = []
        if target_missing.any():
            errors.append(f"고장여부 빈값: { _row_numbers(target_missing) }행")
        if target_invalid.any():
            errors.append(
                f"고장여부는 0 또는 1이어야 합니다: "
                f"{ _row_numbers(target_invalid) }행"
            )
        raise ValueError("\n".join(errors))

    labels = target.astype("int64")
    counts = labels.value_counts()
    if len(frame) < 10 or any(counts.get(label, 0) < 2 for label in (0, 1)):
        raise ValueError(
            "층화 80/20 분할을 위해 학습 자료가 10행 이상이고 "
            "정상(0)·고장(1)이 각각 2건 이상이어야 합니다."
        )
    return features, labels


def _fault_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    classifier = pipeline.named_steps["classifier"]
    classes = classifier.classes_.tolist()
    if 1 not in classes:
        raise ValueError("학습 모델에서 고장 클래스(1)를 찾을 수 없습니다.")
    fault_column = classes.index(1)
    return pipeline.predict_proba(features)[:, fault_column]


def train_model(frame: pd.DataFrame) -> ModelBundle:
    """Split, fit preprocessing on training rows only, and evaluate the model."""
    features, labels = validate_training_data(frame)
    x_train, x_eval, y_train, y_eval = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("product", OneHotEncoder(handle_unknown="ignore"), ["제품유형"]),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    scores = _fault_scores(pipeline, x_eval)
    predictions = (scores >= THRESHOLD).astype(int)
    confusion = confusion_matrix(y_eval, predictions, labels=[0, 1]).tolist()
    baseline_predictions = np.zeros(len(y_eval), dtype=int)
    baseline_confusion = confusion_matrix(
        y_eval, baseline_predictions, labels=[0, 1]
    ).tolist()
    evaluation = Evaluation(
        accuracy=float(accuracy_score(y_eval, predictions)),
        fault_recall=float(recall_score(y_eval, predictions, zero_division=0)),
        fault_precision=float(precision_score(y_eval, predictions, zero_division=0)),
        fault_f1=float(f1_score(y_eval, predictions, zero_division=0)),
        confusion=confusion,
        missed_faults=int(confusion[1][0]),
        false_alarms=int(confusion[0][1]),
        baseline_accuracy=float(accuracy_score(y_eval, baseline_predictions)),
        baseline_missed_faults=int(baseline_confusion[1][0]),
        baseline_false_alarms=int(baseline_confusion[0][1]),
    )
    numeric_ranges = {
        column: (float(x_train[column].min()), float(x_train[column].max()))
        for column in NUMERIC_FEATURES
    }
    return ModelBundle(
        pipeline=pipeline,
        numeric_ranges=numeric_ranges,
        evaluation=evaluation,
        training_rows=len(x_train),
        evaluation_rows=len(x_eval),
    )


def predict_dataframe(bundle: ModelBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict input rows and mark values outside the fitted training ranges."""
    features = validate_feature_data(frame)
    scores = _fault_scores(bundle.pipeline, features)
    range_notes: list[str] = []
    for _, row in features.iterrows():
        outside = [
            column
            for column, (minimum, maximum) in bundle.numeric_ranges.items()
            if not minimum <= float(row[column]) <= maximum
        ]
        range_notes.append(", ".join(outside) if outside else "없음")

    results = features.copy()
    if CASE_ID in frame.columns:
        results.insert(0, CASE_ID, frame[CASE_ID].reset_index(drop=True))
    results["고장 클래스 모델 점수"] = scores
    results["분류 결과"] = [
        "고장으로 예측" if score >= THRESHOLD else "정상으로 예측"
        for score in scores
    ]
    results["학습 범위 밖 항목"] = range_notes
    return results


def manual_input_frame(
    product_type: str,
    ambient_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
) -> pd.DataFrame:
    """Create one model input row from the six manual form values."""
    return pd.DataFrame(
        [
            {
                "제품유형": product_type,
                "대기온도_K": ambient_temperature,
                "공정온도_K": process_temperature,
                "회전속도_rpm": rotational_speed,
                "토크_Nm": torque,
                "공구사용시간_min": tool_wear,
            }
        ],
        columns=FEATURES,
    )


