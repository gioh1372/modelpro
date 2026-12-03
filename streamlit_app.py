from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from fault_model import (
    FEATURES,
    TARGET,
    ModelBundle,
    load_csv_bytes,
    manual_input_frame,
    predict_dataframe,
    train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TRAINING_PATH = DATA_DIR / "설비_학습용.csv"
PREDICTION_PATH = DATA_DIR / "설비_새데이터_예측용.csv"
THRESHOLD = 0.5

st.set_page_config(page_title="설비 고장 분류 앱", page_icon=":material/build:", layout="wide")
st.title("설비 고장 분류 앱")
st.caption(
    "정상(0) / 고장(1)을 분류하는 학습용 도구입니다. "
    "고장까지 남은 시간 예측이나 설비 자동 조치는 하지 않습니다."
)
st.info(
    "모델 점수는 predict_proba 출력이며, 실제 고장 확률로 검증·보정된 값이 아닙니다. "
    "운영 설비에 적용하기 전 전문가의 확인이 필요합니다."
)

for key, default in (
    ("model_bundle", None),
    ("training_fingerprint", None),
    ("prediction_fingerprint", None),
    ("manual_result", None),
    ("batch_result", None),
    ("training_changed", False),
    ("prediction_changed", False),
):
    st.session_state.setdefault(key, default)


def show_prediction(result: pd.DataFrame, heading: str) -> None:
    st.subheader(heading)
    st.dataframe(
        result,
        hide_index=True,
        alt=f"{heading}: 입력 조건, 예측 결과, 모델 점수와 학습 범위 경고",
    )

    counts = (
        result["분류 결과"]
        .value_counts()
        .reindex(["정상으로 예측", "고장으로 예측"], fill_value=0)
        .rename_axis("분류 결과")
        .rename("행 수")
        .reset_index()
    )
    count_by_label = counts.set_index("분류 결과")["행 수"]
    normal_predictions = int(count_by_label["정상으로 예측"])
    fault_predictions = int(count_by_label["고장으로 예측"])
    chart_column, score_column = st.columns(2)
    with chart_column:
        st.markdown("**분류 결과 건수**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": counts},
                "xAxis": {"type": "category", "name": "분류 결과"},
                "yAxis": {"type": "value", "name": "행 수"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "분류 결과", "y": "행 수"},
                    }
                ],
            },
            alt=(
                f"정상 예측 {normal_predictions}건, "
                f"고장 예측 {fault_predictions}건입니다."
            ),
        )
    with score_column:
        st.markdown("**고장 클래스 모델 점수 분포**")
        score_bins = pd.cut(
            result["고장 클래스 모델 점수"],
            bins=[-0.001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.001],
            labels=[
                "0.0-0.1",
                "0.1-0.2",
                "0.2-0.3",
                "0.3-0.4",
                "0.4-0.5",
                "0.5-0.6",
                "0.6-0.7",
                "0.7-0.8",
                "0.8-0.9",
                "0.9-1.0",
            ],
            right=True,
        )
        histogram = (
            score_bins.value_counts(sort=False)
            .rename_axis("모델 점수 구간")
            .rename("행 수")
            .reset_index()
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": histogram},
                "xAxis": {"type": "category", "name": "모델 점수 구간"},
                "yAxis": {"type": "value", "name": "행 수"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "모델 점수 구간", "y": "행 수"},
                    }
                ],
            },
            alt=(
                "고장 클래스 모델 점수를 구간별 행 수로 나타냅니다. "
                "0.5 이상이면 고장으로 예측합니다."
            ),
        )
    st.download_button(
        "예측 결과 CSV 다운로드",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="설비_고장_예측결과.csv",
        mime="text/csv",
        key=f"download_{heading}",
    )
    st.caption(
        f"고장 점수가 {THRESHOLD:.1f} 이상이면 ‘고장으로 예측’, "
        "미만이면 ‘정상으로 예측’입니다."
    )


with st.sidebar:
    st.header("학습 자료")
    uploaded_training = st.file_uploader(
        "기본 학습 CSV 대신 사용할 파일 (선택)",
        type=["csv"],
        key="training_file",
    )
    st.caption(f"기본 파일: data\\{TRAINING_PATH.name}")

if uploaded_training is not None:
    training_bytes = uploaded_training.getvalue()
    training_name = uploaded_training.name
else:
    if not TRAINING_PATH.is_file():
        st.error(f"기본 학습 파일을 찾을 수 없습니다: {TRAINING_PATH}")
        st.stop()
    training_bytes = TRAINING_PATH.read_bytes()
    training_name = TRAINING_PATH.name

training_fingerprint = hashlib.sha256(training_bytes).hexdigest()
previous_training_fingerprint = st.session_state["training_fingerprint"]
if previous_training_fingerprint != training_fingerprint:
    changed = previous_training_fingerprint is not None
    st.session_state["model_bundle"] = None
    st.session_state["manual_result"] = None
    st.session_state["batch_result"] = None
    st.session_state["training_changed"] = changed
    st.session_state["training_fingerprint"] = training_fingerprint

try:
    training_data = load_csv_bytes(training_bytes, training_name)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if st.session_state["training_changed"]:
    st.warning("학습 자료가 바뀌어 이전 모델과 예측 결과를 초기화했습니다.")
    st.session_state["training_changed"] = False

st.header("1. 학습 자료 확인")
st.caption(f"현재 학습 자료: {training_name}")
if TARGET in training_data.columns:
    label_values = pd.to_numeric(training_data[TARGET], errors="coerce")
    normal_count = int((label_values == 0).sum())
    fault_count = int((label_values == 1).sum())
    other_count = len(training_data) - normal_count - fault_count
    metrics = st.columns(3)
    metrics[0].metric("전체 행 수", f"{len(training_data):,}")
    metrics[1].metric("정상 (0)", f"{normal_count:,}")
    metrics[2].metric("고장 (1)", f"{fault_count:,}")
    if other_count:
        st.warning(f"고장여부가 0/1이 아닌 행이 {other_count:,}건 있습니다.")
else:
    st.error(f"필수 정답 열 '{TARGET}'이 없습니다. 학습 CSV 열 이름을 확인해 주세요.")
st.dataframe(
    training_data,
    hide_index=True,
    alt="사례 ID, 설비 입력 6개와 고장여부가 들어 있는 학습 자료",
)

if st.button("모델 학습하기", type="primary"):
    try:
        with st.spinner("학습 자료를 나누고 모델을 학습하고 있습니다..."):
            trained = train_model(training_data)
        st.session_state["model_bundle"] = trained
        st.session_state["manual_result"] = None
        st.session_state["batch_result"] = None
        st.success(
            f"학습이 끝났습니다. 학습 {trained.training_rows:,}행, "
            f"평가 {trained.evaluation_rows:,}행입니다."
        )
    except ValueError as exc:
        st.error(f"모델을 학습할 수 없습니다: {exc}")

model: ModelBundle | None = st.session_state["model_bundle"]

if model is not None:
    evaluation = model.evaluation
    st.header("2. 별도 평가 자료 결과")
    st.caption(
        "전체 자료를 층화 방식으로 학습 80% / 평가 20%로 나눴으며, "
        "전처리는 학습 부분에서만 fit했습니다."
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("정확도", f"{evaluation.accuracy:.3f}")
    metric_columns[1].metric("고장 재현율", f"{evaluation.fault_recall:.3f}")
    metric_columns[2].metric("고장 정밀도", f"{evaluation.fault_precision:.3f}")
    metric_columns[3].metric("고장 F1", f"{evaluation.fault_f1:.3f}")

    confusion = pd.DataFrame(
        evaluation.confusion,
        index=["실제 정상", "실제 고장"],
        columns=["정상 예측", "고장 예측"],
    )
    comparison = pd.DataFrame(
        [
            [
                evaluation.accuracy,
                evaluation.missed_faults,
                evaluation.false_alarms,
            ],
            [
                evaluation.baseline_accuracy,
                evaluation.baseline_missed_faults,
                evaluation.baseline_false_alarms,
            ],
        ],
        columns=["정확도", "놓친 고장 건수", "오경보 건수"],
        index=["학습 모델", "전부 정상 기준"],
    )
    evaluation_columns = st.columns(2)
    with evaluation_columns[0]:
        st.subheader("혼동표")
        st.dataframe(
            confusion,
            hide_index=False,
            alt="실제 정상·고장별 정상·고장 예측 건수를 나타낸 혼동표",
        )
        st.caption("행은 실제 상태, 열은 모델 예측입니다.")
    with evaluation_columns[1]:
        st.subheader("전부 정상이라고 예측한 기준과 비교")
        st.dataframe(
            comparison,
            hide_index=False,
            alt="학습 모델과 전부 정상 기준의 정확도, 놓친 고장, 오경보 비교",
        )
        st.caption(
            f"평가 자료에서 모델은 고장을 {evaluation.missed_faults}건 놓치고 "
            f"정상을 고장으로 {evaluation.false_alarms}건 오경보했습니다. "
            f"전부 정상 기준은 각각 {evaluation.baseline_missed_faults}건, "
            f"{evaluation.baseline_false_alarms}건입니다."
        )

st.header("3. 새 자료 예측")
if model is None:
    st.warning("예측을 시작하려면 먼저 ‘모델 학습하기’를 눌러 주세요.")

st.subheader("조건을 직접 입력")
with st.form("manual_prediction_form"):
    product_type = st.selectbox("제품유형", ["L", "M", "H"])
    input_columns = st.columns(2)
    with input_columns[0]:
        ambient_temperature = st.number_input(
            "대기온도_K", value=300.0, step=0.1, format="%.2f"
        )
        process_temperature = st.number_input(
            "공정온도_K", value=310.0, step=0.1, format="%.2f"
        )
        rotational_speed = st.number_input(
            "회전속도_rpm", value=1500.0, step=1.0, format="%.2f"
        )
    with input_columns[1]:
        torque = st.number_input("토크_Nm", value=40.0, step=0.1, format="%.2f")
        tool_wear = st.number_input(
            "공구사용시간_min", value=100.0, step=1.0, format="%.2f"
        )
    manual_submit = st.form_submit_button(
        "입력값 예측하기", type="primary", disabled=model is None
    )
if manual_submit and model is not None:
    inputs = manual_input_frame(
        product_type,
        ambient_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear,
    )
    try:
        st.session_state["manual_result"] = predict_dataframe(model, inputs)
    except ValueError as exc:
        st.error(f"입력값을 확인해 주세요: {exc}")

manual_result = st.session_state["manual_result"]
if manual_result is not None:
    show_prediction(manual_result, "직접 입력 예측 결과")

st.subheader("새 CSV 파일로 한 번에 예측")
if not PREDICTION_PATH.is_file() and st.session_state.get("prediction_file") is None:
    st.error(f"기본 예측 파일을 찾을 수 없습니다: {PREDICTION_PATH}")
    uploaded_prediction = None
else:
    uploaded_prediction = st.file_uploader(
        "예측할 CSV 업로드 (미업로드 시 기본 새 데이터 파일 사용)",
        type=["csv"],
        key="prediction_file",
    )

if uploaded_prediction is not None:
    prediction_bytes = uploaded_prediction.getvalue()
    prediction_name = uploaded_prediction.name
elif PREDICTION_PATH.is_file():
    prediction_bytes = PREDICTION_PATH.read_bytes()
    prediction_name = PREDICTION_PATH.name
else:
    prediction_bytes = b""
    prediction_name = "예측 CSV"

prediction_fingerprint = hashlib.sha256(prediction_bytes).hexdigest()
previous_prediction_fingerprint = st.session_state["prediction_fingerprint"]
if previous_prediction_fingerprint != prediction_fingerprint:
    changed = previous_prediction_fingerprint is not None
    st.session_state["batch_result"] = None
    st.session_state["prediction_changed"] = changed
    st.session_state["prediction_fingerprint"] = prediction_fingerprint
if st.session_state["prediction_changed"]:
    st.info("예측 파일이 바뀌어 이전 일괄 예측 결과를 초기화했습니다.")
    st.session_state["prediction_changed"] = False

if st.button(
    "CSV 예측 실행",
    disabled=model is None or not prediction_bytes,
    key="run_batch_prediction",
) and model is not None:
    try:
        batch_data = load_csv_bytes(prediction_bytes, prediction_name)
        results = predict_dataframe(model, batch_data)
        st.session_state["batch_result"] = {
            "filename": prediction_name,
            "results": results,
        }
    except ValueError as exc:
        st.error(f"CSV 입력을 확인해 주세요: {exc}")

batch_result = st.session_state["batch_result"]
if batch_result is not None:
    st.caption(f"예측 파일: {batch_result['filename']}")
    show_prediction(batch_result["results"], "일괄 예측 결과")

with st.expander("입력 열과 범위 표시 안내"):
    st.write(f"필수 입력 열: {', '.join(FEATURES)}")
    st.write(
        "제품유형은 L/M/H만 허용합니다. 숫자 입력은 학습 자료의 학습 부분 최소·최대 "
        "범위를 벗어나면 ‘학습 범위 밖 항목’에 표시합니다. 범위 밖 값도 예측은 하지만 "
        "결과를 주의해서 확인해 주세요."
    )
    st.write(
        "예측용 CSV에 정답 열이 있어도 학습이나 예측 입력에 사용하지 않으며, "
        "정답이 없는 새 자료의 정확도는 계산하지 않습니다."
    )
