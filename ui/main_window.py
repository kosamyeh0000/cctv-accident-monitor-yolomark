import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.detector import AccidentDetector
from core.event_manager import EventManager, EventRecord, EventState, EventStatus
from core.notifier import WindowsNotifier
from core.recorder import EventRecorder
from core.resource_guard import ResourceGuard, ResourceSnapshot
from core.storage_guard import StorageGuard, setup_logger
from core.stream_guard import StreamGuard, StreamStatus
from core.stream_reader import StreamReader


class InferenceWorker(QObject):
    """背景推論執行緒：永遠只處理最新影格，並集中管理 YOLO 載入／卸載"""

    frame_processed = Signal(object, object, object, float)
    model_state_changed = Signal(bool, str)

    def __init__(
        self,
        detector: AccidentDetector,
        event_manager: EventManager,
        stream_guard: StreamGuard,
        logger,
    ):
        super().__init__()
        self.detector = detector
        self.event_manager = event_manager
        self.stream_guard = stream_guard
        self.logger = logger

        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._paused = True

        self._pending_frame: Optional[np.ndarray] = None
        self._cmd_load = False
        self._cmd_unload = False
        self._cmd_model_path: Optional[str] = None
        self._cmd_force_close_reason: Optional[str] = None
        self._cmd_reset_transient = False

        self._last_infer_ts: Optional[float] = None
        self._ema_fps: float = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="InferenceWorker"
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._running = False
            self._paused = True
            self._pending_frame = None
            self._cmd_force_close_reason = "程式關閉"
            self._cmd_unload = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def submit_frame(self, frame_bgr: np.ndarray) -> None:
        with self._cond:
            if not self._running or self._paused:
                return
            self._pending_frame = frame_bgr
            self._cond.notify()

    def request_resume(self) -> None:
        with self._cond:
            self._paused = False
            self._cmd_reset_transient = True
            if not self.detector.is_loaded:
                self._cmd_load = True
            self._cond.notify()

    def request_pause(self, unload_model: bool, reason: str) -> None:
        with self._cond:
            self._paused = True
            self._pending_frame = None
            self._cmd_force_close_reason = reason
            if unload_model:
                self._cmd_unload = True
            self._cond.notify()

    def request_model_change(self, new_model_path: str) -> None:
        with self._cond:
            self._cmd_model_path = new_model_path
            self._cond.notify()

    def request_reset_transient(self) -> None:
        with self._cond:
            self._pending_frame = None
            self._cmd_reset_transient = True
            self._cond.notify()

    def update_conf_and_imgsz(self, accident_conf: float, imgsz: int) -> None:
        with self._cond:
            self.detector.accident_conf = float(accident_conf)
            self.detector.imgsz = int(imgsz)

    def _loop(self) -> None:
        while True:
            frame: Optional[np.ndarray] = None
            do_load = False
            do_unload = False
            new_model_path: Optional[str] = None
            force_close_reason: Optional[str] = None
            do_reset_transient = False
            is_running = False
            is_paused = True

            with self._cond:
                while (
                    self._running
                    and not self._cmd_load
                    and not self._cmd_unload
                    and self._cmd_model_path is None
                    and self._cmd_force_close_reason is None
                    and not self._cmd_reset_transient
                    and (self._paused or self._pending_frame is None)
                ):
                    self._cond.wait(timeout=0.5)

                is_running = self._running
                is_paused = self._paused

                if self._cmd_force_close_reason is not None:
                    force_close_reason = self._cmd_force_close_reason
                    self._cmd_force_close_reason = None

                if self._cmd_reset_transient:
                    do_reset_transient = True
                    self._cmd_reset_transient = False

                if self._cmd_model_path is not None:
                    new_model_path = self._cmd_model_path
                    self._cmd_model_path = None

                if self._cmd_unload:
                    do_unload = True
                    self._cmd_unload = False

                if self._cmd_load:
                    do_load = True
                    self._cmd_load = False

                if not is_paused and self._pending_frame is not None:
                    frame = self._pending_frame
                    self._pending_frame = None

            if force_close_reason is not None:
                self.event_manager.force_close_active_event(force_close_reason)

            if do_reset_transient:
                self.event_manager.reset_transient_state(clear_buffer=False)
                self._last_infer_ts = None

            if new_model_path is not None:
                self.detector.model_path = new_model_path
                if self.detector.is_loaded:
                    self.detector.unload()
                    self.model_state_changed.emit(False, "正在切換模型...")
                if is_running and not is_paused:
                    ok = self.detector.load()
                    msg = f"已載入：{Path(new_model_path).name}" if ok else "模型載入失敗"
                    self.model_state_changed.emit(ok, msg)

            if do_unload:
                self.detector.unload()
                self._ema_fps = 0.0
                self._last_infer_ts = None
                self.model_state_changed.emit(False, "已卸載模型釋放 VRAM")

            if not is_running:
                break

            if do_load and not is_paused:
                ok = self.detector.load()
                msg = (
                    f"已載入：{Path(self.detector.model_path).name}"
                    if ok
                    else "模型載入失敗（請檢查權重路徑）"
                )
                self.model_state_changed.emit(ok, msg)

            if frame is None or is_paused:
                continue

            stream_status = self.stream_guard.check_frame(frame)

            if not self.detector.is_loaded:
                status = self.event_manager.get_status()
                self.frame_processed.emit(frame, status, stream_status, 0.0)
                continue

            try:
                det_res = self.detector.detect(frame)
            except Exception as e:
                self.logger.error(f"[InferenceWorker] 推論過程發生錯誤: {e}")
                continue

            if not stream_status.healthy and stream_status.need_reload:
                event_status = self.event_manager.get_status()
            else:
                event_status = self.event_manager.process_frame(frame, det_res)

            now = time.monotonic()
            if self._last_infer_ts is not None:
                dt = max(1e-3, now - self._last_infer_ts)
                inst_fps = 1.0 / dt
                self._ema_fps = (
                    inst_fps
                    if self._ema_fps == 0.0
                    else (self._ema_fps * 0.8 + inst_fps * 0.2)
                )
            self._last_infer_ts = now

            self.frame_processed.emit(
                det_res.annotated_frame, event_status, stream_status, self._ema_fps
            )


class ResourceMonitorThread(QObject):
    """背景監控系統資源、腳本黑名單與硬碟容量"""

    resource_updated = Signal(object)
    storage_updated = Signal(float)

    def __init__(
        self,
        resource_guard: ResourceGuard,
        storage_guard: StorageGuard,
        check_interval_sec: float = 2.0,
        storage_check_interval_sec: int = 60,
    ):
        super().__init__()
        self.resource_guard = resource_guard
        self.storage_guard = storage_guard
        self.check_interval_sec = max(1.0, float(check_interval_sec))
        self.storage_check_interval_sec = max(10, int(storage_check_interval_sec))

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="ResourceMonitor"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        try:
            _, used_gb = self.storage_guard.check_and_cleanup(
                force=True, interval_sec=self.storage_check_interval_sec
            )
            self.storage_updated.emit(used_gb)
        except Exception:
            pass

        while not self._stop_evt.is_set():
            snap = self.resource_guard.check()
            self.resource_updated.emit(snap)

            deleted, used_gb = self.storage_guard.check_and_cleanup(
                force=False, interval_sec=self.storage_check_interval_sec
            )
            if deleted > 0 or used_gb >= 0:
                self.storage_updated.emit(used_gb)

            self._stop_evt.wait(self.check_interval_sec)


class MainWindow(QMainWindow):
    """路口車禍即時偵測系統主視窗（單一視窗 PySide6 + FFmpeg FLV 直連）"""

    event_started_sig = Signal(str, str, str)
    event_finished_sig = Signal(object)
    storage_updated_sig = Signal(float)
    stream_status_sig = Signal(str, bool, str)

    def __init__(self, config_path: str = "config.json"):
        super().__init__()
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = self._load_config()
        self.logger = setup_logger("logs", "app.log")

        self.setWindowTitle("路口車禍即時偵測系統（24hr 掛機監控版）")
        self.resize(1480, 900)
        self.setMinimumSize(1180, 720)

        self._is_monitoring: bool = False
        self._paused_for_resource: bool = False
        self._last_reconnect_ts: float = 0.0
        self._no_frame_streak: int = 0
        self._no_frame_alert_sent: bool = False
        self._next_refresh_remaining: int = int(
            self.config.get("refresh_interval_sec", 600)
        )
        self._last_resource_snap: Optional[ResourceSnapshot] = None
        self._current_fps: float = 0.0
        self._last_storage_used_gb: float = 0.0
        self._max_table_rows: int = 200

        self._init_core_modules()
        self._build_ui()
        self._apply_dark_theme()
        self._connect_signals()

        self.recorder.start()
        self.inference_worker.start()
        self.resource_monitor.start()

        self.capture_timer = QTimer(self)
        self.capture_timer.setInterval(100)
        self.capture_timer.timeout.connect(self._on_capture_tick)

        self.tick_timer = QTimer(self)
        self.tick_timer.setInterval(1000)
        self.tick_timer.timeout.connect(self._on_second_tick)
        self.tick_timer.start()

        self._update_status_badge("待命中（按下「啟動監控」開始分析）", "#64748B")
        self.logger.info("[MainWindow] 系統初始化完成（直連 FLV + 自動標註模式），等待啟動監控。")

    def _load_config(self) -> Dict[str, Any]:
        default_cfg: Dict[str, Any] = {
            "cctv_url": "https://atis.ntpc.gov.tw/ATIS/ShowFrame4CCTV/C000596",
            "model_path": "weights/best.pt",
            "refresh_interval_sec": 600,
            "imgsz": 640,
            "accident_conf": 0.45,
            "confirm_seconds": 1.0,
            "false_positive_buffer_sec": 2.0,
            "pre_event_seconds": 30,
            "post_event_seconds": 30,
            "max_event_duration_enabled": True,
            "max_event_duration_min": 10,
            "snapshot_interval_sec": 5,
            "auto_label": {
                "enabled": True,
                "filename_prefix": "cctv_",
                "filename_suffix": "00000",
            },
            "storage_guard": {
                "output_dir": "outputs",
                "max_gb": 30.0,
                "check_interval_sec": 60,
                "cleanup_policy": "oldest_first",
            },
            "stream_guard": {
                "stale_seconds": 25,
                "black_brightness_threshold": 12.0,
                "diff_threshold": 0.8,
                "max_consecutive_reloads": 3,
            },
            "resource_guard": {
                "enabled": True,
                "check_interval_sec": 2,
                "pause_debounce_sec": 5,
                "resume_stable_sec": 20,
                "cpu_pause_pct": 80,
                "cpu_resume_pct": 50,
                "ram_pause_pct": 85,
                "ram_resume_pct": 65,
                "gpu_pause_pct": 85,
                "gpu_resume_pct": 40,
                "vram_free_pause_mb": 800,
                "vram_free_resume_mb": 1800,
                "unload_model_on_pause": True,
                "blacklist_processes": [""],
            },
        }
        if not self.config_path.exists():
            return default_cfg
        try:
            loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
            for k, v in loaded.items():
                if isinstance(v, dict) and isinstance(default_cfg.get(k), dict):
                    default_cfg[k].update(v)
                else:
                    default_cfg[k] = v
        except Exception as e:
            print(f"讀取 config.json 失敗，改用預設值: {e}")
        return default_cfg

    def _save_config(self) -> None:
        self.config["cctv_url"] = self.url_input.text().strip()
        self.config["model_path"] = self.model_path_input.text().strip()
        self.config["refresh_interval_sec"] = int(self.refresh_min_spin.value() * 60)
        self.config["accident_conf"] = round(self.conf_slider.value() / 100.0, 2)
        self.config["confirm_seconds"] = round(float(self.confirm_spin.value()), 1)
        self.config["false_positive_buffer_sec"] = round(
            float(self.fp_buffer_spin.value()), 1
        )
        self.config["pre_event_seconds"] = int(self.pre_sec_spin.value())
        self.config["post_event_seconds"] = int(self.post_sec_spin.value())
        self.config["max_event_duration_enabled"] = self.max_dur_chk.isChecked()
        self.config["max_event_duration_min"] = int(self.max_dur_min_spin.value())

        self.config["auto_label"]["enabled"] = self.auto_label_chk.isChecked()
        self.config["storage_guard"]["output_dir"] = str(self.storage_guard.output_dir)

        if not self._apply_storage_max_gb():
            return
        self.config["storage_guard"]["max_gb"] = round(self.storage_guard.max_gb, 1)

        rg_cfg = self.config["resource_guard"]
        rg_cfg["enabled"] = self.rg_enable_chk.isChecked()
        rg_cfg["unload_model_on_pause"] = self.rg_unload_chk.isChecked()
        rg_cfg["blacklist_processes"] = self._get_blacklist_items()

        try:
            self.config_path.write_text(
                json.dumps(self.config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.logger.info(f"[MainWindow] 設定已儲存至 {self.config_path}")
            QMessageBox.information(self, "儲存成功", "設定已儲存至 config.json。")
        except Exception as e:
            self.logger.error(f"[MainWindow] 儲存 config.json 失敗: {e}")
            QMessageBox.critical(self, "儲存失敗", f"無法寫入設定檔：\n{e}")

    def _init_core_modules(self) -> None:
        sg_cfg = self.config["storage_guard"]
        st_cfg = self.config["stream_guard"]
        rg_cfg = self.config["resource_guard"]
        al_cfg = self.config["auto_label"]

        self.storage_guard = StorageGuard(
            output_dir=sg_cfg.get("output_dir", "outputs"),
            max_gb=float(sg_cfg.get("max_gb", 30.0)),
            logger=self.logger,
        )
        self.notifier = WindowsNotifier(logger=self.logger)
        self.stream_guard = StreamGuard(
            stale_seconds=float(st_cfg.get("stale_seconds", 25)),
            black_brightness_threshold=float(
                st_cfg.get("black_brightness_threshold", 12.0)
            ),
            diff_threshold=float(st_cfg.get("diff_threshold", 0.8)),
            max_consecutive_reloads=int(st_cfg.get("max_consecutive_reloads", 3)),
            logger=self.logger,
        )
        self.stream_reader = StreamReader(
            on_status=lambda text, ok, url: self.stream_status_sig.emit(text, ok, url),
            logger=self.logger,
        )
        self.resource_guard = ResourceGuard(
            enabled=bool(rg_cfg.get("enabled", True)),
            pause_debounce_sec=float(rg_cfg.get("pause_debounce_sec", 5)),
            resume_stable_sec=float(rg_cfg.get("resume_stable_sec", 20)),
            cpu_pause_pct=float(rg_cfg.get("cpu_pause_pct", 80)),
            cpu_resume_pct=float(rg_cfg.get("cpu_resume_pct", 50)),
            ram_pause_pct=float(rg_cfg.get("ram_pause_pct", 85)),
            ram_resume_pct=float(rg_cfg.get("ram_resume_pct", 65)),
            gpu_pause_pct=float(rg_cfg.get("gpu_pause_pct", 85)),
            gpu_resume_pct=float(rg_cfg.get("gpu_resume_pct", 40)),
            vram_free_pause_mb=float(rg_cfg.get("vram_free_pause_mb", 800)),
            vram_free_resume_mb=float(rg_cfg.get("vram_free_resume_mb", 1800)),
            blacklist_processes=list(rg_cfg.get("blacklist_processes", [])),
            logger=self.logger,
        )
        self.detector = AccidentDetector(
            model_path=self.config.get("model_path", "weights/best.pt"),
            imgsz=int(self.config.get("imgsz", 640)),
            accident_conf=float(self.config.get("accident_conf", 0.45)),
            logger=self.logger,
        )
        self.recorder = EventRecorder(
            output_dir=sg_cfg.get("output_dir", "outputs"),
            on_video_closed=self._on_video_closed_bg,
            logger=self.logger,
        )
        self.event_manager = EventManager(
            recorder=self.recorder,
            notifier=self.notifier,
            confirm_seconds=float(self.config.get("confirm_seconds", 1.0)),
            false_positive_buffer_sec=float(
                self.config.get("false_positive_buffer_sec", 2.0)
            ),
            pre_event_seconds=float(self.config.get("pre_event_seconds", 30)),
            post_event_seconds=float(self.config.get("post_event_seconds", 30)),
            max_event_duration_enabled=bool(
                self.config.get("max_event_duration_enabled", True)
            ),
            max_event_duration_sec=float(
                self.config.get("max_event_duration_min", 10)
            )
            * 60.0,
            snapshot_interval_sec=int(self.config.get("snapshot_interval_sec", 5)),
            auto_label_enabled=bool(al_cfg.get("enabled", True)),
            label_prefix=str(al_cfg.get("filename_prefix", "cctv_")),
            label_suffix=str(al_cfg.get("filename_suffix", "00000")),
            on_event_started=lambda eid, ts, d: self.event_started_sig.emit(
                eid, ts, str(d)
            ),
            on_event_finished=lambda rec: self.event_finished_sig.emit(rec),
            logger=self.logger,
        )
        self.inference_worker = InferenceWorker(
            detector=self.detector,
            event_manager=self.event_manager,
            stream_guard=self.stream_guard,
            logger=self.logger,
        )
        self.resource_monitor = ResourceMonitorThread(
            resource_guard=self.resource_guard,
            storage_guard=self.storage_guard,
            check_interval_sec=float(rg_cfg.get("check_interval_sec", 2)),
            storage_check_interval_sec=int(sg_cfg.get("check_interval_sec", 60)),
        )

    def _on_video_closed_bg(self, _event_dir: Path) -> None:
        _, used_gb = self.storage_guard.check_and_cleanup(force=True)
        self.storage_updated_sig.emit(used_gb)

    # ==================== UI 建置 ====================
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        # --- 1. 頂部工具列 ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        url_label = QLabel("CCTV 網址：")
        self.url_input = QLineEdit(self.config.get("cctv_url", ""))
        self.url_input.setPlaceholderText(
            "ATIS 網頁網址、FLV / RTSP / HLS 串流網址或本機影片路徑"
        )

        self.start_btn = QPushButton("啟動監控")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.setMinimumWidth(100)

        self.reload_btn = QPushButton("立即重連")
        self.reload_btn.setMinimumWidth(90)

        self.countdown_label = QLabel("下次重連：--:--")
        self.countdown_label.setObjectName("chipLabel")

        self.storage_label = QLabel(
            f"硬碟：0.00 / {self.storage_guard.max_gb:.1f} GB"
        )
        self.storage_label.setObjectName("chipLabel")

        top_bar.addWidget(url_label)
        top_bar.addWidget(self.url_input, stretch=1)
        top_bar.addWidget(self.start_btn)
        top_bar.addWidget(self.reload_btn)
        top_bar.addWidget(self.countdown_label)
        top_bar.addWidget(self.storage_label)
        root_layout.addLayout(top_bar)

        # --- 2. 中間主要區 ---
        v_splitter = QSplitter(Qt.Orientation.Vertical)

        upper_widget = QWidget()
        upper_layout = QHBoxLayout(upper_widget)
        upper_layout.setContentsMargins(0, 0, 0, 0)
        upper_layout.setSpacing(8)

        video_splitter = QSplitter(Qt.Orientation.Horizontal)

        # (左) 原始 CCTV 串流畫面
        raw_box = QGroupBox("原始 CCTV 串流畫面（FFmpeg 直連・定期重連）")
        raw_layout = QVBoxLayout(raw_box)
        raw_layout.setContentsMargins(6, 10, 6, 6)

        self.raw_view_label = QLabel("等待啟動監控...")
        self.raw_view_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.raw_view_label.setMinimumSize(420, 300)
        self.raw_view_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.raw_view_label.setStyleSheet(
            "background-color: #0D1015; border: 1px solid #30363D; border-radius: 6px; color: #9AA4B2;"
        )
        raw_layout.addWidget(self.raw_view_label, stretch=1)

        raw_info_strip = QHBoxLayout()
        self.conn_status_label = QLabel("連線：待命")
        self.conn_status_label.setStyleSheet("color: #9AA4B2;")
        self.resolved_url_label = QLabel("串流來源：-")
        self.resolved_url_label.setStyleSheet(
            "color: #64748B; font-family: Consolas; font-size: 11px;"
        )
        raw_info_strip.addWidget(self.conn_status_label)
        raw_info_strip.addStretch()
        raw_info_strip.addWidget(self.resolved_url_label)
        raw_layout.addLayout(raw_info_strip)

        # (右) AI 即時分析預覽
        ai_box = QGroupBox("AI 即時分析畫面")
        ai_layout = QVBoxLayout(ai_box)
        ai_layout.setContentsMargins(6, 10, 6, 6)

        self.ai_view_label = QLabel("等待啟動監控...")
        self.ai_view_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ai_view_label.setMinimumSize(420, 300)
        self.ai_view_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.ai_view_label.setStyleSheet(
            "background-color: #0D1015; border: 1px solid #30363D; border-radius: 6px; color: #9AA4B2;"
        )
        ai_layout.addWidget(self.ai_view_label, stretch=1)

        info_strip = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0.0")
        self.model_status_label = QLabel("模型：未載入")
        self.stream_health_label = QLabel("串流：待命")
        self.stream_health_label.setStyleSheet("color: #9AA4B2;")
        info_strip.addWidget(self.fps_label)
        info_strip.addStretch()
        info_strip.addWidget(self.stream_health_label)
        info_strip.addStretch()
        info_strip.addWidget(self.model_status_label)
        ai_layout.addLayout(info_strip)

        video_splitter.addWidget(raw_box)
        video_splitter.addWidget(ai_box)
        video_splitter.setStretchFactor(0, 1)
        video_splitter.setStretchFactor(1, 1)

        upper_layout.addWidget(video_splitter, stretch=1)

        # (右) 控制側邊欄
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setFixedWidth(350)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        side_container = QWidget()
        side_layout = QVBoxLayout(side_container)
        side_layout.setContentsMargins(4, 0, 6, 0)
        side_layout.setSpacing(10)

        # 狀態卡
        status_group = QGroupBox("系統狀態與資源")
        status_layout = QVBoxLayout(status_group)
        self.status_badge = QLabel("待命中")
        self.status_badge.setWordWrap(True)
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_badge.setMinimumHeight(44)
        self.event_detail_label = QLabel("尚無進行中事件")
        self.event_detail_label.setWordWrap(True)
        self.event_detail_label.setStyleSheet("color: #CBD5E1; font-size: 12px;")

        self.resource_stats_label = QLabel(
            "CPU: --% | RAM: --% | GPU: --% | VRAM 空餘: -- MB"
        )
        self.resource_stats_label.setWordWrap(True)
        self.resource_stats_label.setStyleSheet(
            "color: #93C5FD; font-family: Consolas; font-size: 11px;"
        )
        status_layout.addWidget(self.status_badge)
        status_layout.addWidget(self.event_detail_label)
        status_layout.addWidget(self.resource_stats_label)
        side_layout.addWidget(status_group)

        # 模型與偵測設定卡
        det_group = QGroupBox("模型、錄影緩衝與自動標註")
        det_layout = QVBoxLayout(det_group)

        model_row = QHBoxLayout()
        self.model_path_input = QLineEdit(self.config.get("model_path", "weights/best.pt"))
        self.browse_model_btn = QPushButton("選擇")
        self.browse_model_btn.setFixedWidth(56)
        model_row.addWidget(self.model_path_input)
        model_row.addWidget(self.browse_model_btn)
        det_layout.addWidget(QLabel("模型權重檔 (.pt)："))
        det_layout.addLayout(model_row)

        init_conf = int(round(float(self.config.get("accident_conf", 0.45)) * 100))
        self.conf_label = QLabel(f"accident 信心門檻：{init_conf / 100:.2f}")
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(15, 95)
        self.conf_slider.setValue(init_conf)
        det_layout.addWidget(self.conf_label)
        det_layout.addWidget(self.conf_slider)

        confirm_row = QHBoxLayout()
        confirm_row.addWidget(QLabel("觸發確認秒數："))
        self.confirm_spin = QDoubleSpinBox()
        self.confirm_spin.setRange(0.0, 10.0)
        self.confirm_spin.setSingleStep(0.1)
        self.confirm_spin.setValue(float(self.config.get("confirm_seconds", 1.0)))
        self.confirm_spin.setSuffix(" 秒")
        self.confirm_spin.setToolTip("開始錄影前，accident 需連續出現的秒數")
        confirm_row.addWidget(self.confirm_spin)
        det_layout.addLayout(confirm_row)

        fp_row = QHBoxLayout()
        fp_row.addWidget(QLabel("誤判緩衝時間："))
        self.fp_buffer_spin = QDoubleSpinBox()
        self.fp_buffer_spin.setRange(0.0, 15.0)
        self.fp_buffer_spin.setSingleStep(0.1)
        self.fp_buffer_spin.setValue(
            float(self.config.get("false_positive_buffer_sec", 2.0))
        )
        self.fp_buffer_spin.setSuffix(" 秒")
        self.fp_buffer_spin.setToolTip(
            "結束後倒數期間，短暫於此秒數內的 accident 閃爍將視為誤判忽略，不會重置倒數"
        )
        fp_row.addWidget(self.fp_buffer_spin)
        det_layout.addLayout(fp_row)

        buf_row = QHBoxLayout()
        buf_row.addWidget(QLabel("錄影前："))
        self.pre_sec_spin = QSpinBox()
        self.pre_sec_spin.setRange(5, 120)
        self.pre_sec_spin.setValue(int(self.config.get("pre_event_seconds", 30)))
        self.pre_sec_spin.setSuffix(" 秒")
        buf_row.addWidget(self.pre_sec_spin)

        buf_row.addWidget(QLabel("錄影後："))
        self.post_sec_spin = QSpinBox()
        self.post_sec_spin.setRange(5, 120)
        self.post_sec_spin.setValue(int(self.config.get("post_event_seconds", 30)))
        self.post_sec_spin.setSuffix(" 秒")
        buf_row.addWidget(self.post_sec_spin)
        det_layout.addLayout(buf_row)

        max_dur_row = QHBoxLayout()
        self.max_dur_chk = QCheckBox("單一事件上限：")
        max_dur_on = bool(self.config.get("max_event_duration_enabled", True))
        self.max_dur_chk.setChecked(max_dur_on)
        self.max_dur_min_spin = QSpinBox()
        self.max_dur_min_spin.setRange(1, 120)
        self.max_dur_min_spin.setValue(
            max(1, int(self.config.get("max_event_duration_min", 10)))
        )
        self.max_dur_min_spin.setSuffix(" 分鐘")
        self.max_dur_min_spin.setEnabled(max_dur_on)
        max_dur_row.addWidget(self.max_dur_chk)
        max_dur_row.addWidget(self.max_dur_min_spin)
        det_layout.addLayout(max_dur_row)

        self.auto_label_chk = QCheckBox("自動產生 YOLO 標註（images/ 與 labels/）")
        self.auto_label_chk.setChecked(
            bool(self.config["auto_label"].get("enabled", True))
        )
        self.auto_label_chk.setToolTip(
            "儲存乾淨原圖與同名 .txt（0: accident, 1: non-accident），不產生 classes.txt"
        )
        det_layout.addWidget(self.auto_label_chk)

        refresh_row = QHBoxLayout()
        refresh_row.addWidget(QLabel("自動重連間隔："))
        self.refresh_min_spin = QSpinBox()
        self.refresh_min_spin.setRange(1, 120)
        self.refresh_min_spin.setValue(
            max(1, int(self.config.get("refresh_interval_sec", 600) // 60))
        )
        self.refresh_min_spin.setSuffix(" 分鐘")
        refresh_row.addWidget(self.refresh_min_spin)
        det_layout.addLayout(refresh_row)

        side_layout.addWidget(det_group)

        # 效能保護（腳本避讓）卡
        rg_group = QGroupBox("效能保護（腳本自動暫停）")
        rg_layout = QVBoxLayout(rg_group)
        rg_cfg = self.config["resource_guard"]

        self.rg_enable_chk = QCheckBox("啟用資源不足／腳本自動暫停")
        self.rg_enable_chk.setChecked(bool(rg_cfg.get("enabled", True)))
        self.rg_unload_chk = QCheckBox("暫停時卸載模型釋放 VRAM")
        self.rg_unload_chk.setChecked(bool(rg_cfg.get("unload_model_on_pause", True)))
        rg_layout.addWidget(self.rg_enable_chk)
        rg_layout.addWidget(self.rg_unload_chk)

        rg_layout.addWidget(QLabel("腳本黑名單 (.exe)："))
        self.blacklist_widget = QListWidget()
        self.blacklist_widget.setMaximumHeight(90)
        for proc in rg_cfg.get("blacklist_processes", []):
            self.blacklist_widget.addItem(str(proc))
        rg_layout.addWidget(self.blacklist_widget)

        bl_input_row = QHBoxLayout()
        self.bl_input = QLineEdit()
        self.bl_input.setPlaceholderText("例如 script.exe")
        self.bl_add_btn = QPushButton("新增")
        self.bl_del_btn = QPushButton("刪除")
        self.bl_add_btn.setFixedWidth(48)
        self.bl_del_btn.setFixedWidth(48)
        bl_input_row.addWidget(self.bl_input)
        bl_input_row.addWidget(self.bl_add_btn)
        bl_input_row.addWidget(self.bl_del_btn)
        rg_layout.addLayout(bl_input_row)

        side_layout.addWidget(rg_group)

        # 事件儲存與日誌管理卡
        storage_group = QGroupBox("事件儲存與日誌")
        storage_layout = QVBoxLayout(storage_group)

        cur_out = str(self.storage_guard.output_dir.resolve())
        self.storage_dir_label = QLabel(f"目前路徑：{cur_out}")
        self.storage_dir_label.setWordWrap(True)
        self.storage_dir_label.setStyleSheet(
            "color: #9AA4B2; font-family: Consolas; font-size: 11px;"
        )
        self.storage_dir_label.setToolTip(cur_out)
        storage_layout.addWidget(self.storage_dir_label)

        self.change_out_btn = QPushButton("調整事件儲存路徑（影片與截圖）")
        storage_layout.addWidget(self.change_out_btn)

        max_gb_row = QHBoxLayout()
        max_gb_row.addWidget(QLabel("容量上限："))
        self.storage_max_gb_spin = QDoubleSpinBox()
        self.storage_max_gb_spin.setRange(1.0, 500.0)
        self.storage_max_gb_spin.setSingleStep(1.0)
        self.storage_max_gb_spin.setDecimals(1)
        self.storage_max_gb_spin.setValue(self.storage_guard.max_gb)
        self.storage_max_gb_spin.setSuffix(" GB")
        self.storage_max_gb_spin.setToolTip(
            "超過上限時自動刪除最舊事件資料夾（調整後按「套用」或「儲存設定」生效）"
        )
        self.apply_max_gb_btn = QPushButton("套用")
        self.apply_max_gb_btn.setFixedWidth(56)
        max_gb_row.addWidget(self.storage_max_gb_spin, stretch=1)
        max_gb_row.addWidget(self.apply_max_gb_btn)
        storage_layout.addLayout(max_gb_row)

        quick_row = QHBoxLayout()
        self.open_events_btn = QPushButton("開啟事件資料夾")
        self.open_log_btn = QPushButton("開啟 logs")
        quick_row.addWidget(self.open_events_btn)
        quick_row.addWidget(self.open_log_btn)
        storage_layout.addLayout(quick_row)

        self.save_cfg_btn = QPushButton("儲存設定")
        storage_layout.addWidget(self.save_cfg_btn)

        side_layout.addWidget(storage_group)
        side_layout.addStretch()

        side_scroll.setWidget(side_container)
        upper_layout.addWidget(side_scroll)

        # --- 3. 下方事件紀錄表 ---
        table_box = QGroupBox("事件紀錄表（雙擊列可直接開啟事件資料夾）")
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(6, 10, 6, 6)

        self.event_table = QTableWidget(0, 7)
        self.event_table.setHorizontalHeaderLabels(
            ["事件編號", "開始時間", "持續(秒)", "最高信心度", "截圖標註組數", "狀態", "操作"]
        )
        self.event_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.event_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.event_table.verticalHeader().setVisible(False)
        header = self.event_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.event_table.setColumnWidth(6, 100)
        table_layout.addWidget(self.event_table)

        v_splitter.addWidget(upper_widget)
        v_splitter.addWidget(table_box)
        v_splitter.setStretchFactor(0, 3)
        v_splitter.setStretchFactor(1, 1)

        root_layout.addWidget(v_splitter, stretch=1)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #16181D;
                color: #E6EDF3;
                font-family: "Microsoft JhengHei", sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                background-color: #1E2128;
                border: 1px solid #30363D;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: bold;
                color: #F1F5F9;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget, QTableWidget {
                background-color: #101216;
                border: 1px solid #353B48;
                border-radius: 4px;
                padding: 4px 6px;
                color: #E6EDF3;
            }
            QHeaderView::section {
                background-color: #262A34;
                color: #E6EDF3;
                border: 1px solid #30363D;
                padding: 4px;
                font-weight: bold;
            }
            QPushButton {
                background-color: #2F3542;
                border: 1px solid #3E4554;
                border-radius: 5px;
                padding: 5px 8px;
                font-weight: bold;
                color: #FFFFFF;
            }
            QPushButton:hover {
                background-color: #3D4556;
            }
            QPushButton#primaryBtn {
                background-color: #238636;
                border: 1px solid #2EA043;
            }
            QPushButton#primaryBtn:hover {
                background-color: #2EA043;
            }
            QLabel#chipLabel {
                background-color: #262A34;
                border: 1px solid #353B48;
                border-radius: 4px;
                padding: 4px 8px;
                font-family: Consolas;
                color: #FFD60A;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            """
        )

    def _connect_signals(self) -> None:
        self.start_btn.clicked.connect(self._toggle_monitoring)
        self.reload_btn.clicked.connect(
            lambda: self._trigger_stream_reconnect(is_abnormal=False)
        )

        self.browse_model_btn.clicked.connect(self._browse_model_file)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        self.confirm_spin.valueChanged.connect(
            lambda val: self.event_manager.update_params(confirm_seconds=val)
        )
        self.fp_buffer_spin.valueChanged.connect(
            lambda val: self.event_manager.update_params(false_positive_buffer_sec=val)
        )
        self.pre_sec_spin.valueChanged.connect(
            lambda val: self.event_manager.update_params(pre_event_seconds=val)
        )
        self.post_sec_spin.valueChanged.connect(
            lambda val: self.event_manager.update_params(post_event_seconds=val)
        )
        self.max_dur_chk.toggled.connect(self._on_max_dur_toggled)
        self.max_dur_min_spin.valueChanged.connect(
            lambda val: self.event_manager.update_params(max_event_duration_sec=val * 60.0)
        )
        self.auto_label_chk.toggled.connect(
            lambda checked: self.event_manager.update_params(auto_label_enabled=checked)
        )
        self.refresh_min_spin.valueChanged.connect(self._on_refresh_interval_changed)

        self.rg_enable_chk.toggled.connect(self._on_rg_enabled_toggled)
        self.bl_add_btn.clicked.connect(self._add_blacklist_proc)
        self.bl_del_btn.clicked.connect(self._remove_blacklist_proc)
        self.bl_input.returnPressed.connect(self._add_blacklist_proc)

        self.change_out_btn.clicked.connect(self._choose_output_dir)
        self.apply_max_gb_btn.clicked.connect(self._apply_storage_max_gb)
        self.open_events_btn.clicked.connect(
            lambda: self._open_folder(self.storage_guard.output_dir)
        )
        self.open_log_btn.clicked.connect(lambda: self._open_folder(Path("logs")))
        self.save_cfg_btn.clicked.connect(self._save_config)
        self.event_table.cellDoubleClicked.connect(self._on_table_double_clicked)

        self.inference_worker.frame_processed.connect(self._on_frame_processed)
        self.inference_worker.model_state_changed.connect(self._on_model_state_changed)
        self.resource_monitor.resource_updated.connect(self._on_resource_snapshot)
        self.resource_monitor.storage_updated.connect(self._on_storage_updated)
        self.storage_updated_sig.connect(self._on_storage_updated)
        self.event_started_sig.connect(self._on_event_started_ui)
        self.event_finished_sig.connect(self._on_event_finished_ui)
        self.stream_status_sig.connect(self._on_stream_reader_status)

    # ==================== 監控啟停與串流重連 ====================
    def _toggle_monitoring(self) -> None:
        if not self._is_monitoring:
            self._start_monitoring()
        else:
            self._stop_monitoring()

    def _start_monitoring(self) -> None:
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.warning(self, "網址空白", "請先輸入 CCTV 網址。")
            return

        self._is_monitoring = True
        self._no_frame_streak = 0
        self._no_frame_alert_sent = False
        self.start_btn.setText("停止監控")
        self.start_btn.setStyleSheet(
            "background-color: #DA3633; border: 1px solid #F85149;"
        )
        self._next_refresh_remaining = int(self.refresh_min_spin.value() * 60)

        if self._last_resource_snap is not None and self._last_resource_snap.should_pause:
            self._enter_resource_pause(self._last_resource_snap.reason)
            return

        self._paused_for_resource = False
        self._last_reconnect_ts = time.monotonic()
        self.stream_guard.reset_timers(reset_reload_count=True)
        self.raw_view_label.clear()
        self.raw_view_label.setText("正在連線至 CCTV 串流...")
        self.ai_view_label.clear()
        self.ai_view_label.setText("等待串流畫面與模型載入...")

        self.stream_reader.start(url)
        self.inference_worker.request_resume()
        self.capture_timer.start()
        self._update_status_badge("監控啟動中（連線串流）...", "#0A84FF")
        self.logger.info(f"[MainWindow] 啟動監控：{url}")

    def _stop_monitoring(self) -> None:
        self._is_monitoring = False
        self._paused_for_resource = False
        self._no_frame_streak = 0
        self._no_frame_alert_sent = False

        self.capture_timer.stop()
        self.stream_reader.stop()
        self.inference_worker.request_pause(unload_model=False, reason="使用者手動停止")
        self.stream_guard.reset_timers(reset_reload_count=True)

        self.start_btn.setText("啟動監控")
        self.start_btn.setStyleSheet("")
        self.countdown_label.setText("下次重連：--:--")
        self.fps_label.setText("FPS: 0.0")
        self.stream_health_label.setText("串流：待命")
        self.stream_health_label.setStyleSheet("color: #9AA4B2;")
        self.conn_status_label.setText("連線：待命")
        self.conn_status_label.setStyleSheet("color: #9AA4B2;")
        self.resolved_url_label.setText("串流來源：-")

        self.raw_view_label.clear()
        self.raw_view_label.setText("已停止監控")
        self.ai_view_label.clear()
        self.ai_view_label.setText("已停止監控")
        self._update_status_badge("已停止監控", "#64748B")
        self.event_detail_label.setText("尚無進行中事件")
        self.logger.info("[MainWindow] 已停止監控。")

    def _trigger_stream_reconnect(self, is_abnormal: bool = False) -> None:
        url = self.url_input.text().strip()
        if not url or not self._is_monitoring or self._paused_for_resource:
            return

        if is_abnormal:
            self.stream_guard.mark_reload_triggered()
            self._update_status_badge("串流異常，正在重新連線...", "#E37400")
        else:
            self.stream_guard.reset_timers(reset_reload_count=True)
            self._no_frame_streak = 0
            self._no_frame_alert_sent = False
            self.logger.info("[MainWindow] 執行定期/手動重連 CCTV 串流。")

        self._last_reconnect_ts = time.monotonic()
        self._next_refresh_remaining = int(self.refresh_min_spin.value() * 60)
        self.inference_worker.request_reset_transient()
        self.raw_view_label.clear()
        self.raw_view_label.setText("正在重新連線至 CCTV 串流...")
        self.stream_reader.reconnect(url)

    def _on_stream_reader_status(
        self, status_text: str, is_connected: bool, resolved_url: str
    ) -> None:
        self.conn_status_label.setText(f"連線：{status_text}")
        self.conn_status_label.setStyleSheet(
            "color: #32D74B;" if is_connected else "color: #FF9F0A;"
        )
        if resolved_url:
            short_url = (
                resolved_url
                if len(resolved_url) <= 46
                else (resolved_url[:43] + "...")
            )
            self.resolved_url_label.setText(f"串流來源：{short_url}")
            self.resolved_url_label.setToolTip(resolved_url)

    # ==================== 畫面擷取與回傳顯示 ====================
    def _set_label_bgr(self, label: QLabel, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        label.setPixmap(pixmap)

    def _on_capture_tick(self) -> None:
        if not self._is_monitoring or self._paused_for_resource:
            return
        frame = self.stream_reader.get_latest_frame()
        if frame is None:
            return

        self._no_frame_streak = 0
        self._no_frame_alert_sent = False
        self._set_label_bgr(self.raw_view_label, frame)
        self.inference_worker.submit_frame(frame)

    def _on_second_tick(self) -> None:
        if not self._is_monitoring or self._paused_for_resource:
            return

        stale_sec = float(self.config["stream_guard"].get("stale_seconds", 25))
        max_reloads = int(self.config["stream_guard"].get("max_consecutive_reloads", 3))
        if (
            self.stream_reader.last_frame_monotonic == 0.0
            and (time.monotonic() - self._last_reconnect_ts) >= stale_sec
        ):
            self._no_frame_streak += 1
            self.stream_health_label.setText(
                f"串流異常：長時間無畫面 (重試 {self._no_frame_streak} 次)"
            )
            self.stream_health_label.setStyleSheet("color: #FF9F0A;")
            if self._no_frame_streak >= max_reloads and not self._no_frame_alert_sent:
                self._no_frame_alert_sent = True
                self.notifier.send_stream_warning(
                    reload_count=self._no_frame_streak,
                    reason="無法從串流取得任何影格",
                )
            self._trigger_stream_reconnect(is_abnormal=True)
            return

        if self._next_refresh_remaining > 0:
            self._next_refresh_remaining -= 1
        mins, secs = divmod(self._next_refresh_remaining, 60)
        if self._next_refresh_remaining == 0:
            if self.event_manager.is_recording_or_cooldown:
                self._next_refresh_remaining = 5
                self.countdown_label.setText("延後重連 (錄影中)")
                return
            self._trigger_stream_reconnect(is_abnormal=False)
            mins, secs = divmod(self._next_refresh_remaining, 60)
        self.countdown_label.setText(f"下次重連：{mins:02d}:{secs:02d}")

    def _on_frame_processed(
        self,
        annotated_bgr: np.ndarray,
        event_status: EventStatus,
        stream_status: StreamStatus,
        fps: float,
    ) -> None:
        if not self._is_monitoring or self._paused_for_resource:
            return

        self._current_fps = fps
        self.fps_label.setText(f"FPS: {fps:.1f}")
        self.event_detail_label.setText(event_status.display_text)

        if stream_status.healthy:
            self.stream_health_label.setText(
                f"串流：正常 (亮度 {stream_status.brightness:.0f})"
            )
            self.stream_health_label.setStyleSheet("color: #32D74B;")
        else:
            self.stream_health_label.setText(f"串流異常：{stream_status.reason}")
            self.stream_health_label.setStyleSheet("color: #FF9F0A;")

        in_reconnect_grace = (time.monotonic() - self._last_reconnect_ts) < 10.0
        if stream_status.need_alert and not in_reconnect_grace:
            self.notifier.send_stream_warning(
                reload_count=stream_status.consecutive_reloads,
                reason=stream_status.reason,
            )
        if stream_status.need_reload and not in_reconnect_grace:
            self._trigger_stream_reconnect(is_abnormal=True)

        if not stream_status.healthy and stream_status.need_reload:
            self._update_status_badge("串流異常，準備重連...", "#E37400")
        elif event_status.state == EventState.RECORDING:
            self._update_status_badge("偵測到車禍！錄影與自動標註中", "#DA3633")
        elif event_status.state == EventState.COOLDOWN:
            self._update_status_badge(
                f"事故結束緩衝中 (剩 {event_status.cooldown_remaining:.0f}s)", "#D97706"
            )
        elif event_status.confirm_elapsed > 0:
            self._update_status_badge("疑似車禍確認中...", "#EA580C")
        else:
            self._update_status_badge("正常監控中", "#238636")

        self._set_label_bgr(self.ai_view_label, annotated_bgr)

    # ==================== 效能保護暫停／恢復 ====================
    def _on_resource_snapshot(self, snap: ResourceSnapshot) -> None:
        self._last_resource_snap = snap
        gpu_text = f"{snap.gpu_pct:.0f}%" if snap.gpu_pct is not None else "N/A"
        vram_text = (
            f"{snap.vram_free_mb:.0f} MB" if snap.vram_free_mb is not None else "N/A"
        )
        self.resource_stats_label.setText(
            f"CPU: {snap.cpu_pct:.0f}% | RAM: {snap.ram_pct:.0f}% | "
            f"GPU: {gpu_text} | VRAM 空餘: {vram_text}"
        )

        if not self._is_monitoring:
            return

        if snap.should_pause and not self._paused_for_resource:
            self._enter_resource_pause(snap.reason)
        elif snap.should_pause and self._paused_for_resource:
            self._update_status_badge(f"資源保護暫停中\n{snap.reason}", "#B45309")
        elif not snap.should_pause and self._paused_for_resource:
            self._exit_resource_pause()

    def _enter_resource_pause(self, reason: str) -> None:
        self._paused_for_resource = True
        self.capture_timer.stop()
        self.stream_reader.stop()

        unload_model = self.rg_unload_chk.isChecked()
        self.inference_worker.request_pause(unload_model=unload_model, reason=reason)
        self.stream_guard.reset_timers(reset_reload_count=True)

        self.fps_label.setText("FPS: 0.0 (已暫停)")
        self.countdown_label.setText("已暫停 (讓出資源)")
        self.stream_health_label.setText("串流：已暫停（讓出資源）")
        self.stream_health_label.setStyleSheet("color: #9AA4B2;")
        self.raw_view_label.clear()
        self.raw_view_label.setText(f"已暫停拉流以讓出系統資源\n原因：{reason}")
        self.ai_view_label.clear()
        self.ai_view_label.setText(f"已暫停分析以讓出系統資源\n原因：{reason}")
        self._update_status_badge(f"資源保護暫停中\n{reason}", "#B45309")
        self.notifier.send_info("監控已自動暫停", f"原因：{reason}")

    def _exit_resource_pause(self) -> None:
        self._paused_for_resource = False
        self._no_frame_streak = 0
        self._no_frame_alert_sent = False
        self._last_reconnect_ts = time.monotonic()
        self._next_refresh_remaining = int(self.refresh_min_spin.value() * 60)

        self.stream_guard.reset_timers(reset_reload_count=True)
        self.raw_view_label.clear()
        self.raw_view_label.setText("資源已恢復，正在重新連線串流...")
        self.stream_reader.start(self.url_input.text().strip())
        self.inference_worker.request_resume()
        self.capture_timer.start()
        self._update_status_badge("資源已恢復，正在重啟監控...", "#0A84FF")
        self.notifier.send_info("監控已自動恢復", "系統資源已穩定，重新載入模型與 CCTV。")

    # ==================== 設定控制項事件 ====================
    def _on_model_state_changed(self, is_loaded: bool, message: str) -> None:
        self.model_status_label.setText(f"模型：{message}")
        color = "#32D74B" if is_loaded else "#9AA4B2"
        self.model_status_label.setStyleSheet(f"color: {color};")

    def _on_storage_updated(self, used_gb: float) -> None:
        self._last_storage_used_gb = used_gb
        max_gb = self.storage_guard.max_gb
        self.storage_label.setText(f"硬碟：{used_gb:.2f} / {max_gb:.1f} GB")

    def _apply_storage_max_gb(self) -> bool:
        new_max_gb = round(float(self.storage_max_gb_spin.value()), 1)
        used_gb = self.storage_guard.get_usage_gb()
        self._last_storage_used_gb = used_gb

        if abs(new_max_gb - self.storage_guard.max_gb) < 1e-6:
            self._on_storage_updated(used_gb)
            return True

        if used_gb > new_max_gb:
            reply = QMessageBox.question(
                self,
                "確認調降容量上限",
                f"目前事件資料夾已使用 {used_gb:.2f} GB，超過新上限 {new_max_gb:.1f} GB。\n"
                f"套用後會立即依建立時間自動刪除最舊的事件資料夾（清至約 {new_max_gb * 0.92:.1f} GB 以下）。\n\n"
                f"確定要套用嗎？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.storage_max_gb_spin.setValue(self.storage_guard.max_gb)
                return False

        self.storage_guard.set_max_gb(new_max_gb)
        self.config["storage_guard"]["max_gb"] = new_max_gb
        self._on_storage_updated(used_gb)

        if used_gb > new_max_gb:
            def _cleanup_now() -> None:
                _, updated_gb = self.storage_guard.check_and_cleanup(force=True)
                self.storage_updated_sig.emit(updated_gb)

            threading.Thread(target=_cleanup_now, daemon=True).start()
        return True

    def _on_max_dur_toggled(self, checked: bool) -> None:
        self.max_dur_min_spin.setEnabled(checked)
        self.event_manager.update_params(max_event_duration_enabled=checked)

    def _choose_output_dir(self) -> None:
        start_dir = str(self.storage_guard.output_dir.resolve())
        folder = QFileDialog.getExistingDirectory(
            self, "選擇事件儲存資料夾（影片與截圖）", start_dir
        )
        if not folder:
            return

        new_path = Path(folder).resolve()
        max_gb = self.storage_guard.max_gb
        reply = QMessageBox.question(
            self,
            "確認切換事件儲存路徑",
            f"確定將新事件的影片與截圖改存至：\n{new_path}\n\n"
            f"注意：此資料夾將納入 {max_gb:.1f} GB 上限監控，超過上限時會自動刪除裡面最舊的子資料夾。\n"
            f"（系統執行日誌 logs/app.log 維持原位不會更動）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.storage_guard.set_output_dir(str(new_path))
        self.recorder.set_output_dir(str(new_path))
        self.config["storage_guard"]["output_dir"] = str(new_path)
        self.storage_dir_label.setText(f"目前路徑：{new_path}")
        self.storage_dir_label.setToolTip(str(new_path))

        def _refresh_usage() -> None:
            _, used_gb = self.storage_guard.check_and_cleanup(force=True)
            self.storage_updated_sig.emit(used_gb)

        threading.Thread(target=_refresh_usage, daemon=True).start()

    def _browse_model_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "選擇 YOLO 模型權重檔", "weights", "PyTorch Weights (*.pt)"
        )
        if not path_str:
            return
        self.model_path_input.setText(path_str)
        self.inference_worker.request_model_change(path_str)

    def _on_conf_changed(self, value: int) -> None:
        conf = value / 100.0
        self.conf_label.setText(f"accident 信心門檻：{conf:.2f}")
        self.inference_worker.update_conf_and_imgsz(
            accident_conf=conf, imgsz=int(self.config.get("imgsz", 640))
        )

    def _on_refresh_interval_changed(self, minutes: int) -> None:
        sec = int(minutes * 60)
        if self._next_refresh_remaining > sec:
            self._next_refresh_remaining = sec

    def _on_rg_enabled_toggled(self, checked: bool) -> None:
        self.resource_guard.enabled = checked
        self.logger.info(f"[MainWindow] 效能保護狀態切換為: {checked}")

    def _get_blacklist_items(self) -> List[str]:
        return [
            self.blacklist_widget.item(i).text().strip()
            for i in range(self.blacklist_widget.count())
            if self.blacklist_widget.item(i).text().strip()
        ]

    def _add_blacklist_proc(self) -> None:
        name = self.bl_input.text().strip()
        if not name:
            return
        existing = {p.lower() for p in self._get_blacklist_items()}
        if name.lower() not in existing:
            self.blacklist_widget.addItem(name)
            self.resource_guard.update_blacklist(self._get_blacklist_items())
        self.bl_input.clear()

    def _remove_blacklist_proc(self) -> None:
        row = self.blacklist_widget.currentRow()
        if row >= 0:
            self.blacklist_widget.takeItem(row)
            self.resource_guard.update_blacklist(self._get_blacklist_items())

    def _update_status_badge(self, text: str, bg_hex: str) -> None:
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(
            f"background-color: {bg_hex}; color: #FFFFFF; border-radius: 6px; "
            f"padding: 6px; font-weight: bold; font-size: 13px;"
        )

    # ==================== 事件紀錄表 ====================
    def _find_event_row(self, event_id: str) -> int:
        for r in range(self.event_table.rowCount()):
            item = self.event_table.item(r, 0)
            if item is not None and item.text() == event_id:
                return r
        return -1

    def _on_event_started_ui(self, event_id: str, start_time: str, event_dir: str) -> None:
        self.event_table.insertRow(0)
        id_item = QTableWidgetItem(event_id)
        id_item.setData(Qt.ItemDataRole.UserRole, event_dir)
        self.event_table.setItem(0, 0, id_item)
        self.event_table.setItem(0, 1, QTableWidgetItem(start_time))
        self.event_table.setItem(0, 2, QTableWidgetItem("-"))
        self.event_table.setItem(0, 3, QTableWidgetItem("-"))
        self.event_table.setItem(0, 4, QTableWidgetItem("-"))
        self.event_table.setItem(0, 5, QTableWidgetItem("錄影進行中..."))

        open_btn = QPushButton("開啟資料夾")
        open_btn.clicked.connect(lambda _=False, p=event_dir: self._open_folder(Path(p)))
        self.event_table.setCellWidget(0, 6, open_btn)

        while self.event_table.rowCount() > self._max_table_rows:
            self.event_table.removeRow(self.event_table.rowCount() - 1)

    def _on_event_finished_ui(self, record: EventRecord) -> None:
        row = self._find_event_row(record.event_id)
        if row < 0:
            self._on_event_started_ui(
                record.event_id, record.start_time_str, str(record.event_dir)
            )
            row = 0

        self.event_table.setItem(row, 2, QTableWidgetItem(f"{record.duration_sec:.1f}"))
        self.event_table.setItem(
            row, 3, QTableWidgetItem(f"{record.max_confidence * 100:.1f}%")
        )
        self.event_table.setItem(row, 4, QTableWidgetItem(str(record.snapshot_count)))
        self.event_table.setItem(row, 5, QTableWidgetItem(record.stop_reason))

    def _on_table_double_clicked(self, row: int, _col: int) -> None:
        item = self.event_table.item(row, 0)
        if item is None:
            return
        folder = item.data(Qt.ItemDataRole.UserRole)
        if folder:
            self._open_folder(Path(str(folder)))

    def _open_folder(self, path: Path) -> None:
        target = path.resolve()
        target.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(target))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except Exception as e:
            self.logger.warning(f"[MainWindow] 無法開啟資料夾 ({target}): {e}")

    # ==================== 視窗關閉安全清理 ====================
    def closeEvent(self, event) -> None:
        self.logger.info("[MainWindow] 正在關閉系統並封存資源...")
        self.capture_timer.stop()
        self.tick_timer.stop()
        self.stream_reader.stop()
        self.resource_monitor.stop()
        self.resource_guard.shutdown()
        self.inference_worker.stop(timeout=10.0)
        self.recorder.shutdown(timeout=15.0)
        super().closeEvent(event)