import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitWorkflowTests(unittest.TestCase):
    def test_training_gate_predictions_and_input_change_resets(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(
            next(button for button in app.button if button.label == "입력값 예측하기").disabled
        )
        self.assertTrue(
            next(button for button in app.button if button.label == "CSV 예측 실행").disabled
        )

        next(button for button in app.button if button.label == "모델 학습하기").click()
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.session_state["model_bundle"])

        next(button for button in app.button if button.label == "입력값 예측하기").click()
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.session_state["manual_result"])

        next(button for button in app.button if button.label == "CSV 예측 실행").click()
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["batch_result"]["results"]), 200)

        error_csv = (APP_PATH.parent / "data" / "설비_오류확인용.csv").read_bytes()
        app.file_uploader(key="prediction_file").upload("bad_input.csv", error_csv)
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["batch_result"])
        self.assertIsNotNone(app.session_state["model_bundle"])
        next(button for button in app.button if button.label == "CSV 예측 실행").click()
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(
            any("토크_Nm 숫자가 아닌 값" in error.value for error in app.error)
        )

        app.session_state["training_fingerprint"] = "changed-training"
        app.run(timeout=30)
        self.assertIsNone(app.session_state["model_bundle"])
        self.assertIsNone(app.session_state["manual_result"])
        self.assertIsNone(app.session_state["batch_result"])


if __name__ == "__main__":
    unittest.main()
