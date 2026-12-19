import logging
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


class _VideoSession:
    """單一事件錄影狀態"""

    def __init__(self, event_dir: Path, fps: float):
        self.event_dir = event_dir
        self.video_path = event_dir / "video.mp4"
        self.fps = max(1.0, min(30.0, float(fps)))
        self.writer: Optional[cv2.VideoWriter] = None
        self.size: Optional[Tuple[int, int]] = None
        self.frame_count: int = 0


class EventRecorder:
    """非同步事件錄影、雙截圖與 YOLO 自動標註寫入器"""

    def __init__(
        self,
        output_dir: str = "outputs",
        default_fps: float = 10.0,
        jpeg_quality: int = 90,
        max_queue_size: int = 500,
        on_video_closed: Optional[Callable[[Path], None]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self._dir_lock = threading.Lock()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.default_fps = float(default_fps)
        self.jpeg_quality = int(max(50, min(100, jpeg_quality)))
        self.on_video_closed = on_video_closed
        self.logger = logger or logging.getLogger("CCTVMonitor")

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._sessions: Dict[str, _VideoSession] = {}
        self._worker: Optional[threading.Thread] = None
        self._running: bool = False

    def set_output_dir(self, new_output_dir: str) -> Path:
        """動態切換新事件的儲存根目錄（不影響正在錄製中的舊事件）"""
        target = Path(new_output_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        with self._dir_lock:
            self.output_dir = target
        self.logger.info(f"[Recorder] 已切換事件儲存根目錄：{target}")
        return target

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True, name="RecorderWorker")
        self._worker.start()
        self.logger.info("[Recorder] 背景存檔執行緒已啟動。")

    def shutdown(self, timeout: float = 15.0) -> None:
        if not self._running and self._worker is None:
            return
        self.logger.info("[Recorder] 正在封存所有錄影並清空存檔佇列...")
        self._running = False
        try:
            self._queue.put(("__STOP__", None), timeout=2.0)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            self._worker = None
        self.logger.info("[Recorder] 背景存檔執行緒已安全關閉。")

    def create_event_dir(self, timestamp: Optional[datetime] = None) -> Path:
        ts = timestamp or datetime.now()
        folder_name = ts.strftime("%Y-%m-%d_%H-%M-%S")
        with self._dir_lock:
            base_dir = self.output_dir
        base_dir.mkdir(parents=True, exist_ok=True)
        event_dir = base_dir / folder_name
        counter = 1
        while event_dir.exists():
            event_dir = base_dir / f"{folder_name}_{counter}"
            counter += 1
        event_dir.mkdir(parents=True, exist_ok=True)
        return event_dir

    def start_video(
        self,
        event_id: str,
        event_dir: Path,
        pre_event_frames: List[Tuple[float, bytes]],
        fps: Optional[float] = None,
    ) -> None:
        est_fps = self._estimate_fps(pre_event_frames) if fps is None else float(fps)
        self._put_control(
            (
                "start_video",
                {
                    "event_id": event_id,
                    "event_dir": Path(event_dir),
                    "pre_frames": list(pre_event_frames),
                    "fps": est_fps,
                },
            )
        )

    def write_frame(self, event_id: str, frame_bgr: np.ndarray) -> None:
        if not self._running or frame_bgr is None:
            return
        try:
            self._queue.put_nowait(
                (
                    "write_frame",
                    {
                        "event_id": event_id,
                        "frame": frame_bgr.copy(),
                    },
                )
            )
        except queue.Full:
            self.logger.warning("[Recorder] 寫檔佇列已滿，略過單一影格以避免記憶體膨脹。")

    def close_video(self, event_id: str, wait_flush: bool = False, timeout: float = 10.0) -> None:
        done_evt = threading.Event() if wait_flush else None
        self._put_control(
            (
                "close_video",
                {
                    "event_id": event_id,
                    "done_evt": done_evt,
                },
            )
        )
        if done_evt is not None:
            done_evt.wait(timeout=timeout)

    def save_snapshot_pair(
        self,
        event_dir: Path,
        elapsed_sec: int,
        raw_frame: np.ndarray,
        boxed_frame: np.ndarray,
        yolo_lines: Optional[List[str]] = None,
        auto_label: bool = True,
        label_prefix: str = "cctv_",
        label_suffix: str = "00000",
    ) -> None:
        """排入雙截圖存檔（images/ 乾淨原圖、boxed_XXs.jpg 帶框圖、labels/ YOLO .txt）"""
        if raw_frame is None or boxed_frame is None:
            return
        self._put_control(
            (
                "save_snapshots",
                {
                    "event_dir": Path(event_dir),
                    "elapsed_sec": int(max(0, elapsed_sec)),
                    "raw_frame": raw_frame.copy(),
                    "boxed_frame": boxed_frame.copy(),
                    "yolo_lines": list(yolo_lines) if yolo_lines is not None else [],
                    "auto_label": bool(auto_label),
                    "label_prefix": str(label_prefix),
                    "label_suffix": str(label_suffix),
                },
            )
        )

    def _put_control(self, item: tuple) -> None:
        try:
            self._queue.put(item, timeout=3.0)
        except queue.Full:
            self.logger.error(f"[Recorder] 寫檔佇列阻塞，控制指令寫入逾時: {item[0]}")

    def _estimate_fps(self, pre_event_frames: List[Tuple[float, bytes]]) -> float:
        if len(pre_event_frames) >= 2:
            duration = pre_event_frames[-1][0] - pre_event_frames[0][0]
            if duration > 0.5:
                est = len(pre_event_frames) / duration
                return max(1.0, min(30.0, est))
        return self.default_fps

    def _loop(self) -> None:
        while True:
            try:
                cmd, payload = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not self._running:
                    break
                continue

            if cmd == "__STOP__":
                self._close_all_sessions()
                self._queue.task_done()
                break

            try:
                if cmd == "start_video":
                    self._handle_start_video(payload)
                elif cmd == "write_frame":
                    self._handle_write_frame(payload)
                elif cmd == "close_video":
                    self._handle_close_video(payload)
                elif cmd == "save_snapshots":
                    self._handle_save_snapshots(payload)
            except Exception as e:
                self.logger.error(f"[Recorder] 執行 {cmd} 時發生錯誤: {e}")
            finally:
                self._queue.task_done()

        self._close_all_sessions()

    def _ensure_writer(self, session: _VideoSession, frame: np.ndarray) -> bool:
        if session.writer is not None:
            return True
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return False
        session.event_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(session.video_path), fourcc, session.fps, (w, h))
        if not writer.isOpened():
            self.logger.error(f"[Recorder] 無法開啟影片寫入器: {session.video_path}")
            return False
        session.writer = writer
        session.size = (w, h)
        self.logger.info(
            f"[Recorder] 開始錄製事件影片: {session.video_path} "
            f"({w}x{h} @ {session.fps:.1f} FPS)"
        )
        return True

    def _write_to_session(self, session: _VideoSession, frame: np.ndarray) -> None:
        if not self._ensure_writer(session, frame):
            return
        w, h = session.size  # type: ignore[misc]
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        session.writer.write(frame)  # type: ignore[union-attr]
        session.frame_count += 1

    def _handle_start_video(self, payload: dict) -> None:
        event_id = payload["event_id"]
        event_dir = payload["event_dir"]
        pre_frames: List[Tuple[float, bytes]] = payload["pre_frames"]
        fps = payload["fps"]

        if event_id in self._sessions:
            self._finalize_session(event_id)

        session = _VideoSession(event_dir=event_dir, fps=fps)
        self._sessions[event_id] = session

        for _, jpg_bytes in pre_frames:
            nparr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is not None:
                self._write_to_session(session, frame)

        self.logger.info(
            f"[Recorder] 事件 {event_id} 已寫入前緩衝 {session.frame_count} 幀。"
        )

    def _handle_write_frame(self, payload: dict) -> None:
        session = self._sessions.get(payload["event_id"])
        if session is None:
            return
        self._write_to_session(session, payload["frame"])

    def _handle_close_video(self, payload: dict) -> None:
        event_id = payload["event_id"]
        done_evt: Optional[threading.Event] = payload.get("done_evt")
        try:
            self._finalize_session(event_id)
        finally:
            if done_evt is not None:
                done_evt.set()

    def _finalize_session(self, event_id: str) -> None:
        session = self._sessions.pop(event_id, None)
        if session is None:
            return
        if session.writer is not None:
            session.writer.release()
            session.writer = None
            size_mb = (
                session.video_path.stat().st_size / (1024 ** 2)
                if session.video_path.exists()
                else 0.0
            )
            self.logger.info(
                f"[Recorder] 已封存事件影片: {session.video_path} "
                f"(共 {session.frame_count} 幀, {size_mb:.1f} MB)"
            )
            if self.on_video_closed is not None:
                try:
                    self.on_video_closed(session.event_dir)
                except Exception as e:
                    self.logger.warning(f"[Recorder] 執行 on_video_closed 回呼失敗: {e}")
        else:
            self.logger.warning(f"[Recorder] 事件 {event_id} 未寫入任何有效影格。")

    def _close_all_sessions(self) -> None:
        for event_id in list(self._sessions.keys()):
            self._finalize_session(event_id)

    def _write_jpeg_unicode(self, path: Path, img_bgr: np.ndarray) -> bool:
        ok, buf = cv2.imencode(
            ".jpg",
            img_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return False
        path.write_bytes(buf.tobytes())
        return True

    def _build_label_stem(self, event_name: str, elapsed_sec: int, prefix: str, suffix: str) -> str:
        stem = f"{event_name}_{elapsed_sec:02d}s"
        p = prefix.strip()
        s = suffix.strip()
        if p and not stem.startswith(p):
            stem = f"{p}{stem}"
        if s and not stem.endswith(s):
            stem = f"{stem}{s}"
        return stem

    def _handle_save_snapshots(self, payload: dict) -> None:
        event_dir: Path = payload["event_dir"]
        elapsed_sec: int = payload["elapsed_sec"]
        raw_frame: np.ndarray = payload["raw_frame"]
        boxed_frame: np.ndarray = payload["boxed_frame"]
        yolo_lines: List[str] = payload["yolo_lines"]
        auto_label: bool = payload["auto_label"]
        label_prefix: str = payload["label_prefix"]
        label_suffix: str = payload["label_suffix"]

        event_dir.mkdir(parents=True, exist_ok=True)
        images_dir = event_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        stem = self._build_label_stem(event_dir.name, elapsed_sec, label_prefix, label_suffix)
        raw_path = images_dir / f"{stem}.jpg"
        boxed_path = event_dir / f"boxed_{elapsed_sec:02d}s.jpg"

        ok_raw = self._write_jpeg_unicode(raw_path, raw_frame)
        ok_boxed = self._write_jpeg_unicode(boxed_path, boxed_frame)

        label_info = ""
        if auto_label:
            labels_dir = event_dir / "labels"
            labels_dir.mkdir(parents=True, exist_ok=True)
            txt_path = labels_dir / f"{stem}.txt"
            content = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
            txt_path.write_text(content, encoding="utf-8")
            label_info = f" & labels/{txt_path.name} ({len(yolo_lines)} 框)"

        if ok_raw and ok_boxed:
            self.logger.info(
                f"[Recorder] 已儲存截圖: {event_dir.name}/images/{raw_path.name}, "
                f"{boxed_path.name}{label_info}"
            )
        else:
            self.logger.error(f"[Recorder] 儲存雙截圖失敗: {event_dir}")