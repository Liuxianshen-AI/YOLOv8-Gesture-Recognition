from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detector import DetectionItem, YoloDetector
from src.services.database import DatabaseService
from src.services.http_client import HttpService
from src.services.mqtt_client import MqttService
from src.utils import list_image_files, safe_imread


st.set_page_config(page_title="YOLO 手势识别阶段检验", layout="wide")


def _init_state() -> None:
    if "detector" not in st.session_state:
        st.session_state.detector = None
    if "current_result" not in st.session_state:
        st.session_state.current_result = None
    if "loaded_paths" not in st.session_state:
        st.session_state.loaded_paths = []
    if "history_rows" not in st.session_state:
        st.session_state.history_rows = []
    if "mqtt_cfg" not in st.session_state:
        st.session_state.mqtt_cfg = {"host": "127.0.0.1", "port": 1883, "topic": "gesture/detect"}
    if "http_cfg" not in st.session_state:
        st.session_state.http_cfg = {"base_url": "http://127.0.0.1:8000"}


@st.cache_resource
def get_db() -> DatabaseService:
    return DatabaseService(db_path="data/gesture_yolo.db")


def _load_detector(model_path: str, conf: float, iou: float) -> None:
    st.session_state.detector = YoloDetector(model_path=model_path, conf=conf, iou=iou)


def _run_detection(image_bgr, source_type: str, source_path: str, image_name: str) -> None:
    detector: YoloDetector = st.session_state.detector
    if detector is None:
        st.error("请先在左侧加载 YOLO 模型。")
        return

    def _contains(items: List[DetectionItem], class_name: str) -> bool:
        return any(x.class_name == class_name for x in items)

    def _avg_conf(items: List[DetectionItem]) -> float:
        if not items:
            return 0.0
        return float(sum(x.confidence for x in items) / len(items))

    annotated, items, infer_ms = detector.detect(image_bgr)
    fallback_used = False
    effective_conf = detector.conf

    # Camera frames are often noisier/compressed; run a recall-focused retry.
    if source_type == "camera":
        retry_conf = max(0.05, float(detector.conf) * 0.5)
        annotated2, items2, infer_ms2 = detector.detect(
            image_bgr,
            override_conf=retry_conf,
            augment=True,
        )
        use_retry = False
        if len(items) == 0 and len(items2) > 0:
            use_retry = True
        elif (not _contains(items, "ok")) and _contains(items2, "ok"):
            use_retry = True
        elif len(items2) >= len(items) + 1 and _avg_conf(items2) >= (_avg_conf(items) - 0.08):
            use_retry = True

        if use_retry:
            annotated, items, infer_ms = annotated2, items2, infer_ms + infer_ms2
            fallback_used = True
            effective_conf = retry_conf

    st.session_state.current_result = {
        "image_bgr": image_bgr,
        "annotated_bgr": annotated,
        "items": items,
        "infer_ms": infer_ms,
        "source_type": source_type,
        "source_path": source_path,
        "image_name": image_name,
        "fallback_used": fallback_used,
        "effective_conf": effective_conf,
    }


def _items_to_df(items: List[DetectionItem]) -> pd.DataFrame:
    rows = []
    for x in items:
        rows.append(
            {
                "类别": x.class_name,
                "置信度(%)": round(x.confidence * 100, 2),
                "x_min": round(x.x1, 2),
                "y_min": round(x.y1, 2),
                "x_max": round(x.x2, 2),
                "y_max": round(x.y2, 2),
            }
        )
    return pd.DataFrame(rows)


def _render_detection_result(db: DatabaseService) -> None:
    result = st.session_state.current_result
    if not result:
        return

    items: List[DetectionItem] = result["items"]
    infer_ms = float(result["infer_ms"])
    summary = YoloDetector.summarize(items)
    categories = summary["categories"]

    st.subheader("目标检测结果展示")
    col1, col2 = st.columns(2)
    with col1:
        st.image(
            cv2.cvtColor(result["annotated_bgr"], cv2.COLOR_BGR2RGB),
            caption=f"检测结果 - {result['image_name']}",
            use_container_width=True,
        )
    with col2:
        st.metric("目标检测到的数量", int(summary["count"]))
        st.metric("目标检测的用时(ms)", f"{infer_ms:.2f}")
        st.write("实际检测阈值(conf):", f"{result.get('effective_conf', 0.25):.2f}")
        if result.get("fallback_used"):
            st.info("摄像头已启用低阈值增强重试，当前展示为重试后结果。")
        st.write("目标检测的类别:", ", ".join(categories) if categories else "无")
        if len(items):
            st.write(
                "目标检测的位置: 已在下方列表展示每个目标的 x_min/y_min/x_max/y_max 坐标。"
            )
        else:
            st.write("目标检测的位置: 无检测框。")

    st.write("检测结果与位置信息列表展示")
    df = _items_to_df(items)
    st.dataframe(df, use_container_width=True)

    transport_col1, transport_col2 = st.columns(2)
    with transport_col1:
        if st.button("通过 MQTT 传输图片元数据", use_container_width=True):
            cfg = st.session_state.mqtt_cfg
            ok, msg = MqttService(cfg["host"], int(cfg["port"]), cfg["topic"]).publish_image_meta(
                result["image_bgr"],
                extra={"source_path": result["source_path"], "detected_count": len(items)},
            )
            (st.success if ok else st.error)(msg)
    with transport_col2:
        if st.button("通过 HTTP 传输图片", use_container_width=True):
            cfg = st.session_state.http_cfg
            ok, msg = HttpService(cfg["base_url"]).send_image(result["image_bgr"])
            (st.success if ok else st.error)(msg)

    save_col, exit_col = st.columns(2)
    with save_col:
        if st.button("保存按钮", use_container_width=True):
            run_id = db.save_detection(
                image_bgr=result["image_bgr"],
                image_name=result["image_name"],
                source_type=result["source_type"],
                source_path=result["source_path"],
                infer_ms=result["infer_ms"],
                items=items,
            )
            st.success(f"已保存到数据库，run_id={run_id}")
    with exit_col:
        if st.button("退出按钮（不保存当前结果）", use_container_width=True):
            st.session_state.current_result = None
            st.info("已退出当前检测结果，不写入数据库。")


def _render_local_input() -> Dict | None:
    st.subheader("数据输入 - 本地图片/文件夹")
    folder_path = st.text_input("本地文件夹路径", value="data/images")
    single_path = st.text_input("本地单张图片路径", value="")

    if st.button("读取本地图片数据"):
        merged = []
        if folder_path.strip():
            merged.extend(list_image_files(folder_path.strip()))
        if single_path.strip():
            p = Path(single_path.strip())
            if p.exists() and p.is_file():
                merged.append(str(p.resolve()))
        st.session_state.loaded_paths = sorted(set(merged))

    if st.session_state.loaded_paths:
        st.write("已加载文件列表")
        st.dataframe(pd.DataFrame({"文件路径": st.session_state.loaded_paths}), use_container_width=True)
        selected = st.selectbox("选择待检测图片", st.session_state.loaded_paths)
        image_bgr = safe_imread(selected)
        if image_bgr is None:
            st.error("图片读取失败，请确认路径。")
            return None
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption=selected, use_container_width=True)
        return {
            "image_bgr": image_bgr,
            "source_type": "local_file",
            "source_path": selected,
            "image_name": Path(selected).name,
        }

    st.info("请先输入文件夹路径或单图路径，再点击“读取本地图片数据”。")
    return None


def _render_camera_input() -> Dict | None:
    st.subheader("数据输入 - 本地摄像头数据")
    camera_file = st.camera_input("调用本地摄像头并捕获图像")
    if camera_file is None:
        st.info("打开摄像头后拍摄一帧用于检测。")
        return None
    data = np.frombuffer(camera_file.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="摄像头图像", use_container_width=True)
    return {
        "image_bgr": image_bgr,
        "source_type": "camera",
        "source_path": "local_camera",
        "image_name": "camera_capture.jpg",
    }


def _render_db_input(db: DatabaseService) -> Dict | None:
    st.subheader("数据输入 - 数据库读取图片数据")
    rows = db.list_images(limit=200)
    if not rows:
        st.info("数据库暂无图片，请先检测并点击保存按钮。")
        return None
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    image_ids = [int(x["id"]) for x in rows]
    selected_id = st.selectbox("选择数据库图片ID", image_ids)
    obj = db.get_image(selected_id)
    if not obj:
        st.error("数据库图片读取失败。")
        return None
    image_bgr = obj["image_bgr"]
    st.image(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        caption=f"DB图片: id={selected_id}, name={obj['image_name']}",
        use_container_width=True,
    )
    return {
        "image_bgr": image_bgr,
        "source_type": "database_image",
        "source_path": obj.get("source_path") or f"db_image_id={selected_id}",
        "image_name": obj["image_name"],
    }


def _render_history(db: DatabaseService) -> None:
    st.subheader("历史数据查询")
    if st.button("查询检测过的历史数据"):
        st.session_state.history_rows = db.list_runs(limit=200)

    rows = st.session_state.history_rows
    if not rows:
        st.info("点击按钮查询历史检测结果。")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    run_id = st.selectbox("选择 run_id 查看明细", [int(x["id"]) for x in rows])
    items = db.list_items(run_id)
    st.write("检测明细")
    st.dataframe(pd.DataFrame(items), use_container_width=True)


def main() -> None:
    _init_state()
    db = get_db()

    st.title("基于 YOLO 的目标检测手势识别 - 阶段检验项目")
    st.caption("覆盖需求矩阵：数据输入、目标检测展示、历史查询、保存退出、MQTT/HTTP连接、数据库读写。")

    with st.sidebar:
        st.header("模型配置")
        model_path = st.text_input("YOLO模型权重路径", value="models/best.pt")
        conf = st.slider("置信度阈值", min_value=0.05, max_value=0.95, value=0.20, step=0.05)
        iou = st.slider("IoU阈值", min_value=0.05, max_value=0.95, value=0.45, step=0.05)
        if st.button("加载/重载 YOLO 模型"):
            try:
                _load_detector(model_path=model_path, conf=conf, iou=iou)
                st.success(f"模型加载成功: {model_path}")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.header("运行支持层")
        st.write("MQTT 建立连接")
        mqtt_host = st.text_input("MQTT Host", value="127.0.0.1")
        mqtt_port = st.number_input("MQTT Port", min_value=1, max_value=65535, value=1883, step=1)
        mqtt_topic = st.text_input("MQTT Topic", value="gesture/detect")
        st.session_state.mqtt_cfg = {"host": mqtt_host, "port": int(mqtt_port), "topic": mqtt_topic}
        if st.button("测试 MQTT 连接"):
            ok, msg = MqttService(mqtt_host, int(mqtt_port), mqtt_topic).test_connection()
            (st.success if ok else st.error)(msg)

        st.write("HTTP 建立连接")
        http_base = st.text_input("HTTP Base URL", value="http://127.0.0.1:8000")
        st.session_state.http_cfg = {"base_url": http_base}
        if st.button("测试 HTTP 连接"):
            ok, msg = HttpService(http_base).test_connection()
            (st.success if ok else st.error)(msg)

    tab_detect, tab_history, tab_notes = st.tabs(["在线检测", "历史查询", "阶段说明"])

    with tab_detect:
        source = st.radio(
            "选择数据输入来源",
            ["本地图片/文件夹", "本地摄像头数据", "数据库读取图片数据"],
            horizontal=True,
        )

        payload = None
        if source == "本地图片/文件夹":
            payload = _render_local_input()
        elif source == "本地摄像头数据":
            payload = _render_camera_input()
        elif source == "数据库读取图片数据":
            payload = _render_db_input(db)

        if payload and st.button("执行目标检测", type="primary"):
            _run_detection(
                image_bgr=payload["image_bgr"],
                source_type=payload["source_type"],
                source_path=payload["source_path"],
                image_name=payload["image_name"],
            )

        _render_detection_result(db)

    with tab_history:
        _render_history(db)

    with tab_notes:
        st.markdown(
            """
            - 本页面主要用于“目标检测产品需求矩阵”阶段检验。
            - 若需要训练 YOLO 模型，请使用 `scripts/train_yolo.py`。
            - 若要对接真实后端服务，可在 `src/services/http_client.py` 与 `src/services/mqtt_client.py` 扩展协议。
            """
        )


if __name__ == "__main__":
    main()
