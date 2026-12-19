import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class DetectionResult:
    """單幀推論結果"""
    has_accident: bool
    max_accident_conf: float
    accident_count: int
    annotated_frame: np.ndarray
    boxes_summary: List[Tuple[str, float, Tuple[int, int, int, int]]]
    yolo_lines: List[str] = field(default_factory=list)


def _map_to_yolo_class_id(class_name: str, raw_cls_id: int) -> Optional[int]:
    """對齊資料集類別編號（0: accident, 1: non-accident）"""
    lower = class_name.strip().lower()
    if lower == "accident":
        return 0
    if lower in ("non-accident", "non_accident", "not-accident", "not_accident"):
        return 1
    if raw_cls_id in (0, 1):
        return int(raw_cls_id)
    return None


class AccidentDetector:
    """YOLO 車禍偵測器（支援 FP16、動態卸載釋放 VRAM 與自動產生 YOLO 標註）"""

    def __init__(
        self,
        model_path: str = "weights/best.pt",
        imgsz: int = 640,
        accident_conf: float = 0.45,
        non_accident_conf: float = 0.50,
        logger: Optional[logging.Logger] = None,
    ):
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.accident_conf = float(accident_conf)
        self.non_accident_conf = float(non_accident_conf)
        self.logger = logger or logging.getLogger("CCTVMonitor")

        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device != "cpu"
        self.model: Optional[YOLO] = None
        self.is_loaded: bool = False

    def load(self) -> bool:
        """載入 YOLO 模型至 GPU (FP16) 或 CPU"""
        if self.is_loaded and self.model is not None:
            return True

        p = Path(self.model_path)
        if not p.exists():
            self.logger.error(f"[Detector] 找不到模型權重檔: {p.resolve()}")
            return False

        try:
            self.logger.info(
                f"[Detector] 正在載入模型: {p} (device={self.device}, half={self.use_half})"
            )
            self.model = YOLO(str(p))
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self.model.predict(
                dummy,
                imgsz=self.imgsz,
                conf=0.5,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )
            self.is_loaded = True
            self.logger.info(f"[Detector] 模型載入完成，類別對應: {self.model.names}")
            return True
        except Exception as e:
            self.logger.error(f"[Detector] 模型載入失敗: {e}")
            self.model = None
            self.is_loaded = False
            return False

    def unload(self) -> None:
        """卸載模型並徹底釋放 GPU 顯存"""
        if self.model is None and not self.is_loaded:
            return

        self.logger.info("[Detector] 正在卸載 YOLO 模型以釋放 GPU 顯存...")
        self.model = None
        self.is_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception as e:
                self.logger.warning(f"[Detector] 清理 CUDA 快取時發生警告: {e}")
        self.logger.info("[Detector] GPU 顯存已釋放。")

    def update_params(
        self,
        accident_conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        model_path: Optional[str] = None,
    ) -> None:
        if accident_conf is not None:
            self.accident_conf = float(accident_conf)
        if imgsz is not None:
            self.imgsz = int(imgsz)
        if model_path is not None and model_path != self.model_path:
            self.model_path = model_path
            if self.is_loaded:
                self.unload()
                self.load()

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """對單張 BGR 影像執行推論、繪製偵測框，並輸出 YOLO 格式標註行"""
        annotated = frame_bgr.copy()

        if not self.is_loaded or self.model is None:
            return DetectionResult(
                has_accident=False,
                max_accident_conf=0.0,
                accident_count=0,
                annotated_frame=annotated,
                boxes_summary=[],
                yolo_lines=[],
            )

        img_h, img_w = frame_bgr.shape[:2]
        base_conf = min(self.accident_conf, self.non_accident_conf)
        results = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=base_conf,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )

        has_accident = False
        max_accident_conf = 0.0
        accident_count = 0
        summary: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
        yolo_lines: List[str] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            clses = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(boxes, clses, confs):
                class_name = str(self.model.names.get(cls_id, cls_id))
                is_accident = class_name.lower() == "accident"
                conf_f = float(conf)

                if is_accident and conf_f < self.accident_conf:
                    continue
                if not is_accident and conf_f < self.non_accident_conf:
                    continue

                # 夾限在影像尺寸內，並轉為 YOLO 正規化座標
                bx1 = max(0.0, min(float(img_w), float(box[0])))
                by1 = max(0.0, min(float(img_h), float(box[1])))
                bx2 = max(0.0, min(float(img_w), float(box[2])))
                by2 = max(0.0, min(float(img_h), float(box[3])))

                x1, y1, x2, y2 = map(int, (bx1, by1, bx2, by2))
                summary.append((class_name, conf_f, (x1, y1, x2, y2)))

                bw = (bx2 - bx1) / max(1.0, float(img_w))
                bh = (by2 - by1) / max(1.0, float(img_h))
                yolo_cls = _map_to_yolo_class_id(class_name, int(cls_id))
                if yolo_cls is not None and bw > 0.0 and bh > 0.0:
                    xc = ((bx1 + bx2) / 2.0) / max(1.0, float(img_w))
                    yc = ((by1 + by2) / 2.0) / max(1.0, float(img_h))
                    yolo_lines.append(
                        f"{yolo_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                    )

                if is_accident:
                    has_accident = True
                    accident_count += 1
                    if conf_f > max_accident_conf:
                        max_accident_conf = conf_f

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    label = f"! ACCIDENT ! {conf_f * 100:.1f}%"
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                else:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    label = f"{class_name} {conf_f * 100:.1f}%"
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                    )

        return DetectionResult(
            has_accident=has_accident,
            max_accident_conf=max_accident_conf,
            accident_count=accident_count,
            annotated_frame=annotated,
            boxes_summary=summary,
            yolo_lines=yolo_lines,
        )