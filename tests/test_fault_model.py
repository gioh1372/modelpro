import unittest
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from model import (
    FEATURES,
    load_csv_bytes,
    predict_dataframe,
    train_model,
    validate_feature_data,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"


class FaultModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.training_data = load_csv_bytes(
            (DATA_DIR / "설비_학습용.csv").read_bytes(), "설비_학습용.csv"
        )
        cls.model = train_model(cls.training_data)

    def test_real_training_and_unlabeled_prediction_files(self) -> None:
        self.assertEqual(len(self.training_data), 8000)
        self.assertEqual(int((self.training_data["고장여부"] == 0).sum()), 7729)
        self.assertEqual(int((self.training_data["고장여부"] == 1).sum()), 271)
        self.assertEqual(self.model.training_rows, 6400)
        self.assertEqual(self.model.evaluation_rows, 1600)
        self.assertEqual(sum(sum(row) for row in self.model.evaluation.confusion), 1600)
        self.assertEqual(
            self.model.pipeline.named_steps["preprocessor"].feature_names_in_.tolist(),
            FEATURES,
        )
        classifier = self.model.pipeline.named_steps["classifier"]
        self.assertEqual(classifier.max_depth, 4)
        self.assertEqual(classifier.min_samples_leaf, 20)
        self.assertEqual(classifier.class_weight, "balanced")
        self.assertEqual(classifier.random_state, 42)
        product_encoder = (
            self.model.pipeline.named_steps["preprocessor"]
            .named_transformers_["product"]
        )
        self.assertIsInstance(product_encoder, OneHotEncoder)
        self.assertEqual(set(product_encoder.categories_[0]), {"L", "M", "H"})

        new_data = load_csv_bytes(
            (DATA_DIR / "설비_새데이터_예측용.csv").read_bytes(),
            "설비_새데이터_예측용.csv",
        )
        predictions = predict_dataframe(self.model, new_data)
        self.assertEqual(len(predictions), 200)
        self.assertIn("사례ID", predictions.columns)
        self.assertNotIn("고장여부", predictions.columns)
        self.assertEqual(len(predictions["고장 클래스 모델 점수"]), 200)
        self.assertTrue(
            predictions["고장 클래스 모델 점수"].between(0, 1).all()
        )
        self.assertTrue(
            set(predictions["분류 결과"]).issubset({"정상으로 예측", "고장으로 예측"})
        )

    def test_error_check_file_reports_invalid_torque_value(self) -> None:
        error_data = load_csv_bytes(
            (DATA_DIR / "설비_오류확인용.csv").read_bytes(),
            "설비_오류확인용.csv",
        )
        with self.assertRaisesRegex(ValueError, "토크_Nm 숫자가 아닌 값: 2행"):
            validate_feature_data(error_data)

    def test_missing_and_invalid_feature_values_are_rejected(self) -> None:
        valid_row = {
            "제품유형": "M",
            "대기온도_K": 300,
            "공정온도_K": 310,
            "회전속도_rpm": 1500,
            "토크_Nm": 40,
            "공구사용시간_min": 100,
        }
        missing_column = pd.DataFrame(
            [{key: value for key, value in valid_row.items() if key != "토크_Nm"}]
        )
        invalid_product = pd.DataFrame([{**valid_row, "제품유형": "X"}])
        blank_value = pd.DataFrame([{**valid_row, "공구사용시간_min": None}])

        with self.assertRaisesRegex(ValueError, "필수 입력 열"):
            validate_feature_data(missing_column)
        with self.assertRaisesRegex(ValueError, "제품유형은 L/M/H"):
            validate_feature_data(invalid_product)
        with self.assertRaisesRegex(ValueError, "공구사용시간_min 빈값"):
            validate_feature_data(blank_value)

    def test_prediction_marks_values_outside_training_ranges(self) -> None:
        new_row = pd.DataFrame(
            [
                {
                    "제품유형": "L",
                    "대기온도_K": 999,
                    "공정온도_K": 310,
                    "회전속도_rpm": 1500,
                    "토크_Nm": 40,
                    "공구사용시간_min": 100,
                }
            ],
            columns=FEATURES,
        )
        prediction = predict_dataframe(self.model, new_row)
        self.assertIn("대기온도_K", prediction.loc[0, "학습 범위 밖 항목"])


if __name__ == "__main__":
    unittest.main()
