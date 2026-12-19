import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np

from core.detector import DetectionResult
from core.notifier import WindowsNotifier
from core.recorder import EventRecorder


class EventState(str, Enum):
    """事件偵測狀態機狀態"""
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    COOLDOWN = "COOLDOWN"


@dataclass
class EventRecord:
    """已完成（或強制封存）的事件紀錄，供 UI 表格顯示"""
    event_id: str
    start_time_str: str
    end_time_str: str
    duration_sec: float
    max_confidence: float
    snapshot_count: int
    event_dir: Path
    forced_stop: bool = False
    stop_reason: str = "已完成"


@dataclass
class EventStatus:
    """當下事件狀態快照，供 UI 即時顯示"""
    state: EventState
    event_id: Optional[str]
    confirm_elapsed: float
    retrigger_elapsed: float
    cooldown_remaining: float
    active_duration: float
    snapshot_count: int
    buffer_seconds: float
    buffer_frame_count: int
    peak_conf: float
    display_text: str


class _ActiveEvent:
    """進行中的事件上下文"""

    def __init__(
        self,
        event_id: str,
        event_dir: Path,
        start_dt: datetime,
        start_monotonic: float,
        peak_conf: float,
    ):
        self.event_id = event_id
        self.event_dir = event_dir
        self.start_dt = start_dt
        self.start_monotonic = start_monotonic
        self.peak_conf = peak_conf
        self.last_accident_monotonic = start_monotonic
        self.cooldown_since: Optional[float] = None
        self.retrigger_since: Optional[float] = None
        self.retrigger_last_seen: Optional[float] = None
        self.retrigger_peak_conf: float = 0.0
        self.next_snapshot_sec: int = 0
        self.snapshot_count: int = 0


class EventManager:
    """事件狀態機與動態環形緩衝區管理器"""

    def __init__(
        self,
        recorder: EventRecorder,
        notifier: WindowsNotifier,
        confirm_seconds: float = 1.0,
        confirm_grace_sec: float = 0.3,
        false_positive_buffer_sec: float = 2.0,
        pre_event_seconds: float = 30.0,
        post_event_seconds: float = 30.0,
        max_event_duration_enabled: bool = True,
        max_event_duration_sec: float = 600.0,
        snapshot_interval_sec: int = 5,
        auto_label_enabled: bool = True,
        label_prefix: str = "cctv_",
        label_suffix: str = "00000",
        buffer_jpeg_quality: int = 75,
        buffer_min_interval_sec: float = 0.08,
        buffer_max_width: int = 1280,
        record_annotated: bool = True,
        on_event_started: Optional[Callable[[str, str, Path], None]] = None,
        on_event_finished: Optional[Callable[[EventRecord], None]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.recorder = recorder
        self.notifier = notifier
        self.confirm_seconds = float(confirm_seconds)
        self.confirm_grace_sec = float(confirm_grace_sec)
        self.false_positive_buffer_sec = max(0.0, float(false_positive_buffer_sec))
        self.pre_event_seconds = max(5.0, float(pre_event_seconds))
        self.post_event_seconds = max(5.0, float(post_event_seconds))
        self.max_event_duration_enabled = bool(max_event_duration_enabled)
        self.max_event_duration_sec = max(60.0, float(max_event_duration_sec))
        self.snapshot_interval_sec = max(1, int(snapshot_interval_sec))
        self.auto_label_enabled = bool(auto_label_enabled)
        self.label_prefix = str(label_prefix)
        self.label_suffix = str(label_suffix)
        self.buffer_jpeg_quality = int(max(50, min(95, buffer_jpeg_quality)))
        self.buffer_min_interval_sec = max(0.0, float(buffer_min_interval_sec))
        self.buffer_max_width = int(buffer_max_width)
        self.record_annotated = bool(record_annotated)

        self.on_event_started = on_event_started
        self.on_event_finished = on_event_finished
        self.logger = logger or logging.getLogger("CCTVMonitor")

        self._buffer: Deque[Tuple[float, bytes]] = deque()
        self._buffer_lock = threading.Lock()
        self._last_buffer_time: float = 0.0

        self.state: EventState = EventState.IDLE
        self._confirm_since: Optional[float] = None
        self._confirm_last_seen: Optional[float] = None
        self._confirm_peak_conf: float = 0.0
        self._active_event: Optional[_ActiveEvent] = None

    def update_params(
        self,
        confirm_seconds: Optional[float] = None,
        false_positive_buffer_sec: Optional[float] = None,
        pre_event_seconds: Optional[float] = None,
        post_event_seconds: Optional[float] = None,
        max_event_duration_enabled: Optional[bool] = None,
        max_event_duration_sec: Optional[float] = None,
        snapshot_interval_sec: Optional[int] = None,
        auto_label_enabled: Optional[bool] = None,
        label_prefix: Optional[str] = None,
        label_suffix: Optional[str] = None,
    ) -> None:
        if confirm_seconds is not None:
            self.confirm_seconds = max(0.0, float(confirm_seconds))
        if false_positive_buffer_sec is not None:
            self.false_positive_buffer_sec = max(0.0, float(false_positive_buffer_sec))
        if pre_event_seconds is not None:
            self.pre_event_seconds = max(5.0, float(pre_event_seconds))
            cutoff = time.monotonic() - self.pre_event_seconds
            with self._buffer_lock:
                while self._buffer and self._buffer[0][0] < cutoff:
                    self._buffer.popleft()
        if post_event_seconds is not None:
            self.post_event_seconds = max(5.0, float(post_event_seconds))
        if max_event_duration_enabled is not None:
            self.max_event_duration_enabled = bool(max_event_duration_enabled)
        if max_event_duration_sec is not None:
            self.max_event_duration_sec = max(60.0, float(max_event_duration_sec))
        if snapshot_interval_sec is not None:
            self.snapshot_interval_sec = max(1, int(snapshot_interval_sec))
        if auto_label_enabled is not None:
            self.auto_label_enabled = bool(auto_label_enabled)
        if label_prefix is not None:
            self.label_prefix = str(label_prefix)
        if label_suffix is not None:
            self.label_suffix = str(label_suffix)

    @property
    def is_recording_or_cooldown(self) -> bool:
        return self.state in (EventState.RECORDING, EventState.COOLDOWN)

    def push_buffer_frame(
        self,
        frame_bgr: np.ndarray,
        now_monotonic: Optional[float] = None,
    ) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return

        now = time.monotonic() if now_monotonic is None else now_monotonic
        if self.buffer_min_interval_sec > 0 and (now - self._last_buffer_time) < self.buffer_min_interval_sec:
            return

        img = frame_bgr
        h, w = img.shape[:2]
        if self.buffer_max_width > 0 and w > self.buffer_max_width:
            scale = self.buffer_max_width / float(w)
            img = cv2.resize(
                img,
                (self.buffer_max_width, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        ok, buf = cv2.imencode(
            ".jpg",
            img,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.buffer_jpeg_quality],
        )
        if not ok:
            return

        jpg_bytes = buf.tobytes()
        cutoff = now - self.pre_event_seconds

        with self._buffer_lock:
            self._buffer.append((now, jpg_bytes))
            self._last_buffer_time = now
            while self._buffer and self._buffer[0][0] < cutoff:
                self._buffer.popleft()

    def clear_buffer(self) -> None:
        with self._buffer_lock:
            self._buffer.clear()
            self._last_buffer_time = 0.0

    def _drain_buffer(self) -> List[Tuple[float, bytes]]:
        with self._buffer_lock:
            frames = list(self._buffer)
            self._buffer.clear()
        return frames

    def reset_transient_state(self, clear_buffer: bool = False) -> None:
        self._confirm_since = None
        self._confirm_last_seen = None
        self._confirm_peak_conf = 0.0
        if clear_buffer:
            self.clear_buffer()

    def _clear_retrigger(self, event: _ActiveEvent) -> None:
        event.retrigger_since = None
        event.retrigger_last_seen = None
        event.retrigger_peak_conf = 0.0

    def _check_max_duration(self, event: _ActiveEvent, now: float) -> bool:
        if not self.max_event_duration_enabled:
            return False
        if (now - event.start_monotonic) >= self.max_event_duration_sec:
            mins = self.max_event_duration_sec / 60.0
            self._finish_event(
                now,
                wait_flush=False,
                forced_stop=True,
                reason=f"已達最長錄影上限 {mins:.0f} 分鐘",
                clear_buf=True,
            )
            return True
        return False

    def process_frame(
        self,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        now_monotonic: Optional[float] = None,
    ) -> EventStatus:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        frame_for_video = (
            detection.annotated_frame if self.record_annotated else raw_frame
        )

        if self.state == EventState.IDLE:
            self._handle_idle(raw_frame, detection, now)
            self.push_buffer_frame(raw_frame, now)
        elif self.state == EventState.RECORDING:
            self._handle_recording(raw_frame, detection, frame_for_video, now)
        elif self.state == EventState.COOLDOWN:
            self._handle_cooldown(raw_frame, detection, frame_for_video, now)
            if self.state == EventState.COOLDOWN:
                self.push_buffer_frame(raw_frame, now)

        return self.get_status(now)

    def _handle_idle(
        self,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        now: float,
    ) -> None:
        if detection.has_accident:
            if self._confirm_since is None:
                self._confirm_since = now
                self._confirm_peak_conf = detection.max_accident_conf
            else:
                self._confirm_peak_conf = max(
                    self._confirm_peak_conf, detection.max_accident_conf
                )
            self._confirm_last_seen = now

            if (now - self._confirm_since) >= self.confirm_seconds:
                self._start_event(raw_frame, detection, now)
        else:
            if self._confirm_last_seen is not None:
                if (now - self._confirm_last_seen) > self.confirm_grace_sec:
                    self.reset_transient_state(clear_buffer=False)

    def _start_event(
        self,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        now: float,
    ) -> None:
        start_dt = datetime.now()
        event_dir = self.recorder.create_event_dir(start_dt)
        event_id = event_dir.name
        peak_conf = max(self._confirm_peak_conf, detection.max_accident_conf)
        pre_frames = self._drain_buffer()

        event = _ActiveEvent(
            event_id=event_id,
            event_dir=event_dir,
            start_dt=start_dt,
            start_monotonic=now,
            peak_conf=peak_conf,
        )
        self._active_event = event
        self.state = EventState.RECORDING
        self.reset_transient_state(clear_buffer=False)

        self.logger.warning(
            f"[EventManager] 確認車禍事件！ID={event_id}, "
            f"最高信心度={peak_conf * 100:.1f}%, 前緩衝幀數={len(pre_frames)}"
        )

        self.recorder.start_video(event_id, event_dir, pre_frames)
        frame_for_video = (
            detection.annotated_frame if self.record_annotated else raw_frame
        )
        self.recorder.write_frame(event_id, frame_for_video)

        self.recorder.save_snapshot_pair(
            event_dir=event_dir,
            elapsed_sec=0,
            raw_frame=raw_frame,
            boxed_frame=detection.annotated_frame,
            yolo_lines=detection.yolo_lines,
            auto_label=self.auto_label_enabled,
            label_prefix=self.label_prefix,
            label_suffix=self.label_suffix,
        )
        event.snapshot_count = 1
        event.next_snapshot_sec = self.snapshot_interval_sec

        time_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")
        max_dur_min = (
            self.max_event_duration_sec / 60.0
            if self.max_event_duration_enabled
            else None
        )
        self.notifier.send_accident_alert(
            event_time_str=time_str,
            confidence=peak_conf,
            event_dir=str(event_dir),
            pre_event_seconds=self.pre_event_seconds,
            post_event_seconds=self.post_event_seconds,
            snapshot_interval_sec=self.snapshot_interval_sec,
            auto_label_enabled=self.auto_label_enabled,
            max_event_duration_min=max_dur_min,
        )

        if self.on_event_started is not None:
            try:
                self.on_event_started(event_id, time_str, event_dir)
            except Exception as e:
                self.logger.warning(f"[EventManager] on_event_started 回呼失敗: {e}")

    def _maybe_save_snapshot(
        self,
        event: _ActiveEvent,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        now: float,
    ) -> None:
        elapsed = now - event.start_monotonic
        if elapsed >= event.next_snapshot_sec:
            snap_sec = event.next_snapshot_sec
            self.recorder.save_snapshot_pair(
                event_dir=event.event_dir,
                elapsed_sec=snap_sec,
                raw_frame=raw_frame,
                boxed_frame=detection.annotated_frame,
                yolo_lines=detection.yolo_lines,
                auto_label=self.auto_label_enabled,
                label_prefix=self.label_prefix,
                label_suffix=self.label_suffix,
            )
            event.snapshot_count += 1
            while event.next_snapshot_sec <= elapsed:
                event.next_snapshot_sec += self.snapshot_interval_sec

    def _handle_recording(
        self,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        frame_for_video: np.ndarray,
        now: float,
    ) -> None:
        event = self._active_event
        if event is None:
            self.state = EventState.IDLE
            return

        self.recorder.write_frame(event.event_id, frame_for_video)
        if self._check_max_duration(event, now):
            return

        if detection.has_accident:
            event.last_accident_monotonic = now
            event.peak_conf = max(event.peak_conf, detection.max_accident_conf)
            self._maybe_save_snapshot(event, raw_frame, detection, now)
        elif (now - event.last_accident_monotonic) > self.confirm_grace_sec:
            event.cooldown_since = now
            self._clear_retrigger(event)
            self.state = EventState.COOLDOWN
            self.logger.info(
                f"[EventManager] 事件 {event.event_id} 暫無偵測到車禍，"
                f"進入結束後 {self.post_event_seconds:.0f}s 緩衝倒數"
                f"（誤判緩衝={self.false_positive_buffer_sec:.1f}s）。"
            )

    def _handle_cooldown(
        self,
        raw_frame: np.ndarray,
        detection: DetectionResult,
        frame_for_video: np.ndarray,
        now: float,
    ) -> None:
        event = self._active_event
        if event is None:
            self.state = EventState.IDLE
            return

        self.recorder.write_frame(event.event_id, frame_for_video)
        if self._check_max_duration(event, now):
            return

        # 誤判緩衝邏輯：短暫閃爍的 accident 不重置結束後倒數，需連續達門檻才重新切回 RECORDING
        if detection.has_accident:
            if event.retrigger_since is None:
                event.retrigger_since = now
                event.retrigger_peak_conf = detection.max_accident_conf
            else:
                event.retrigger_peak_conf = max(
                    event.retrigger_peak_conf, detection.max_accident_conf
                )
            event.retrigger_last_seen = now

            if (now - event.retrigger_since) >= self.false_positive_buffer_sec:
                event.cooldown_since = None
                event.last_accident_monotonic = now
                event.peak_conf = max(event.peak_conf, event.retrigger_peak_conf)
                self._clear_retrigger(event)
                self.state = EventState.RECORDING
                self.logger.info(
                    f"[EventManager] 事件 {event.event_id} 持續偵測超過誤判緩衝 "
                    f"({self.false_positive_buffer_sec:.1f}s)，恢復錄影狀態。"
                )
                self._maybe_save_snapshot(event, raw_frame, detection, now)
                return
        else:
            if event.retrigger_last_seen is not None:
                if (now - event.retrigger_last_seen) > self.confirm_grace_sec:
                    self._clear_retrigger(event)

        cooldown_since = event.cooldown_since or now
        if (now - cooldown_since) >= self.post_event_seconds:
            self._finish_event(
                now,
                wait_flush=False,
                forced_stop=False,
                reason="已完成",
                clear_buf=False,
            )

    def _finish_event(
        self,
        now: float,
        wait_flush: bool = False,
        forced_stop: bool = False,
        reason: str = "已完成",
        clear_buf: bool = False,
    ) -> Optional[EventRecord]:
        event = self._active_event
        self._active_event = None
        self.state = EventState.IDLE
        self.reset_transient_state(clear_buffer=clear_buf)

        if event is None:
            return None

        self.recorder.close_video(event.event_id, wait_flush=wait_flush)

        end_dt = datetime.now()
        duration_sec = max(0.0, now - event.start_monotonic)
        stop_label = f"已封存（{reason}）" if forced_stop else reason
        record = EventRecord(
            event_id=event.event_id,
            start_time_str=event.start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            end_time_str=end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            duration_sec=duration_sec,
            max_confidence=event.peak_conf,
            snapshot_count=event.snapshot_count,
            event_dir=event.event_dir,
            forced_stop=forced_stop,
            stop_reason=stop_label,
        )

        self.logger.info(
            f"[EventManager] 事件結束 {record.event_id} | {stop_label} | "
            f"持續 {duration_sec:.1f}s | 截圖標註組數={record.snapshot_count}"
        )

        if self.on_event_finished is not None:
            try:
                self.on_event_finished(record)
            except Exception as e:
                self.logger.warning(f"[EventManager] on_event_finished 回呼失敗: {e}")

        return record

    def force_close_active_event(self, reason: str = "系統暫停") -> Optional[EventRecord]:
        now = time.monotonic()
        if self._active_event is None:
            self.reset_transient_state(clear_buffer=True)
            return None
        return self._finish_event(
            now, wait_flush=True, forced_stop=True, reason=reason, clear_buf=True
        )

    def get_status(self, now_monotonic: Optional[float] = None) -> EventStatus:
        now = time.monotonic() if now_monotonic is None else now_monotonic

        with self._buffer_lock:
            buf_count = len(self._buffer)
            buf_sec = (self._buffer[-1][0] - self._buffer[0][0]) if buf_count >= 2 else 0.0

        if self.state == EventState.IDLE:
            confirm_elapsed = (
                max(0.0, now - self._confirm_since) if self._confirm_since is not None else 0.0
            )
            if confirm_elapsed > 0:
                text = f"疑似車禍確認中 ({confirm_elapsed:.1f}/{self.confirm_seconds:.1f}s)"
            else:
                text = f"監控中（前緩衝 {buf_sec:.0f}/{self.pre_event_seconds:.0f}s）"
            return EventStatus(
                state=self.state,
                event_id=None,
                confirm_elapsed=confirm_elapsed,
                retrigger_elapsed=0.0,
                cooldown_remaining=0.0,
                active_duration=0.0,
                snapshot_count=0,
                buffer_seconds=buf_sec,
                buffer_frame_count=buf_count,
                peak_conf=self._confirm_peak_conf,
                display_text=text,
            )

        event = self._active_event
        if event is None:
            return EventStatus(
                state=EventState.IDLE,
                event_id=None,
                confirm_elapsed=0.0,
                retrigger_elapsed=0.0,
                cooldown_remaining=0.0,
                active_duration=0.0,
                snapshot_count=0,
                buffer_seconds=buf_sec,
                buffer_frame_count=buf_count,
                peak_conf=0.0,
                display_text="監控中",
            )

        active_dur = max(0.0, now - event.start_monotonic)
        cap_hint = (
            f" / 上限 {self.max_event_duration_sec / 60:.0f}m"
            if self.max_event_duration_enabled
            else ""
        )

        if self.state == EventState.RECORDING:
            text = (
                f"錄影中 [{event.event_id}] | "
                f"已錄 {active_dur:.0f}s{cap_hint} | 截圖 {event.snapshot_count} 組"
            )
            return EventStatus(
                state=self.state,
                event_id=event.event_id,
                confirm_elapsed=self.confirm_seconds,
                retrigger_elapsed=0.0,
                cooldown_remaining=0.0,
                active_duration=active_dur,
                snapshot_count=event.snapshot_count,
                buffer_seconds=buf_sec,
                buffer_frame_count=buf_count,
                peak_conf=event.peak_conf,
                display_text=text,
            )

        cooldown_since = event.cooldown_since or now
        remaining = max(0.0, self.post_event_seconds - (now - cooldown_since))
        retrigger_elapsed = (
            max(0.0, now - event.retrigger_since)
            if event.retrigger_since is not None
            else 0.0
        )
        fp_hint = (
            f" | 過濾短暫誤判 {retrigger_elapsed:.1f}/{self.false_positive_buffer_sec:.1f}s"
            if retrigger_elapsed > 0
            else ""
        )
        text = (
            f"結束後緩衝 [{event.event_id}] | "
            f"剩餘 {remaining:.0f}s{cap_hint} | 截圖 {event.snapshot_count} 組{fp_hint}"
        )
        return EventStatus(
            state=self.state,
            event_id=event.event_id,
            confirm_elapsed=self.confirm_seconds,
            retrigger_elapsed=retrigger_elapsed,
            cooldown_remaining=remaining,
            active_duration=active_dur,
            snapshot_count=event.snapshot_count,
            buffer_seconds=buf_sec,
            buffer_frame_count=buf_count,
            peak_conf=event.peak_conf,
            display_text=text,
        )