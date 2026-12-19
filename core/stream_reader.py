import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

NTPC_API_TEMPLATE = "https://apiatis.ntpc.gov.tw/atis-api/device/queryCCTVURL/{device_id}"
NTPC_REFERER = "https://atis.ntpc.gov.tw/"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)


def resolve_stream_url(source: str, timeout_sec: float = 10.0) -> Tuple[str, Optional[str]]:
    """
    將來源網址解析為實際可給 OpenCV/FFmpeg 讀取的串流網址。
    支援：
    1. 新北市 ATIS 網頁網址（.../ShowFrame4CCTV/C000596）
    2. 新北市 queryCCTVURL API 網址
    3. 直接的 .flv / .m3u8 / rtsp:// / 本機影片路徑
    回傳：(實際串流網址, 攝影機代號或 None)
    """
    src = source.strip()
    if not src:
        raise ValueError("串流網址為空")

    # 1. 新北市 ATIS 網頁網址 -> 轉呼叫 queryCCTVURL API
    m_page = re.search(r"/ShowFrame4CCTV/([A-Za-z0-9_-]+)", src, re.IGNORECASE)
    if m_page:
        device_id = m_page.group(1)
        api_url = NTPC_API_TEMPLATE.format(device_id=device_id)
        return _fetch_ntpc_flv_url(api_url, device_id, timeout_sec)

    # 2. 若使用者直接填入 queryCCTVURL API 網址
    m_api = re.search(r"/queryCCTVURL/([A-Za-z0-9_-]+)", src, re.IGNORECASE)
    if m_api:
        device_id = m_api.group(1)
        return _fetch_ntpc_flv_url(src, device_id, timeout_sec)

    # 3. 其他直連串流或本機測試檔
    return src, None


def _fetch_ntpc_flv_url(api_url: str, device_id: str, timeout_sec: float) -> Tuple[str, str]:
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Referer": NTPC_REFERER,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_text = resp.read().decode("utf-8")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        raise RuntimeError(f"呼叫 NTPC API 失敗 ({api_url}): {e}") from e

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"NTPC API 回傳非 JSON 格式: {e}") from e

    data = payload.get("data")
    stream_url = data.get("url") if isinstance(data, dict) else None
    if payload.get("status") != 200 or not stream_url:
        raise RuntimeError(f"NTPC API 回傳異常: {payload}")

    return str(stream_url).strip(), device_id


class StreamReader:
    """背景直拉 HTTP-FLV / RTSP / HLS / 影片串流讀取器（取代 QWebEngineView）"""

    def __init__(
        self,
        on_status: Optional[Callable[[str, bool, str], None]] = None,
        logger: Optional[logging.Logger] = None,
        reconnect_delay_sec: float = 3.0,
        io_timeout_sec: float = 10.0,
    ):
        self.on_status = on_status
        self.logger = logger or logging.getLogger("CCTVMonitor")
        self.reconnect_delay_sec = max(1.0, float(reconnect_delay_sec))
        self.io_timeout_sec = max(3.0, float(io_timeout_sec))

        self._lock = threading.Lock()
        self._source_url: str = ""
        self._resolved_url: str = ""
        self._latest_frame: Optional[np.ndarray] = None
        self._last_frame_monotonic: float = 0.0
        self._is_connected: bool = False
        self._frame_count: int = 0

        self._stop_evt = threading.Event()
        self._reconnect_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._is_connected

    @property
    def resolved_url(self) -> str:
        with self._lock:
            return self._resolved_url

    @property
    def last_frame_monotonic(self) -> float:
        with self._lock:
            return self._last_frame_monotonic

    def start(self, source_url: str) -> None:
        """啟動背景拉流執行緒"""
        url = source_url.strip()
        if not url:
            return

        if self.is_running:
            self.reconnect(url)
            return

        with self._lock:
            self._source_url = url
            self._resolved_url = ""
            self._latest_frame = None
            self._last_frame_monotonic = 0.0
            self._is_connected = False
            self._frame_count = 0

        self._stop_evt.clear()
        self._reconnect_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="StreamReader"
        )
        self._thread.start()
        self.logger.info(f"[StreamReader] 啟動串流讀取：{url}")

    def stop(self, timeout: float = 4.0) -> None:
        """安全停止背景拉流執行緒（由該執行緒自行釋放 VideoCapture）"""
        self._stop_evt.set()
        self._reconnect_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._thread = None

        with self._lock:
            self._latest_frame = None
            self._last_frame_monotonic = 0.0
            self._is_connected = False
            self._resolved_url = ""

        self._emit_status("已停止", False, "")

    def reconnect(self, new_source_url: Optional[str] = None) -> None:
        """要求背景執行緒立即斷開並重新解析 API / 重連串流（非阻塞）"""
        with self._lock:
            if new_source_url is not None and new_source_url.strip():
                self._source_url = new_source_url.strip()
            self._latest_frame = None
            self._last_frame_monotonic = 0.0
            self._is_connected = False

        if not self.is_running:
            with self._lock:
                src = self._source_url
            if src:
                self.start(src)
            return

        self.logger.info("[StreamReader] 收到重連指令，準備重抓串流網址並重新連線...")
        self._emit_status("正在重新連線...", False, self.resolved_url)
        self._reconnect_evt.set()

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """取得最新一張 BGR 影格的副本；若尚未連線或重連中則回傳 None"""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _emit_status(self, text: str, connected: bool, resolved_url: str) -> None:
        if self.on_status is None:
            return
        try:
            self.on_status(text, connected, resolved_url)
        except Exception:
            pass

    def _interruptible_wait(self, seconds: float) -> None:
        """可被 stop 或 reconnect 事件提前喚醒的等待"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._stop_evt.is_set() or self._reconnect_evt.is_set():
                return
            time.sleep(0.1)

    def _open_capture(self, stream_url: str) -> cv2.VideoCapture:
        lower = stream_url.lower()
        if lower.startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;10000000"
        elif lower.startswith(("http://", "https://")):
            timeout_us = int(self.io_timeout_sec * 1_000_000)
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rw_timeout;{timeout_us}|user_agent;Mozilla/5.0|referer;{NTPC_REFERER}"
            )
        else:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)

        timeout_ms = int(self.io_timeout_sec * 1000)
        params = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])

        if lower.isdigit():
            return cv2.VideoCapture(int(lower))

        if params and lower.startswith(("http://", "https://", "rtsp://")):
            try:
                return cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG, params)
            except TypeError:
                return cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)

        if lower.startswith(("http://", "https://", "rtsp://")):
            return cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)

        return cv2.VideoCapture(stream_url)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            self._reconnect_evt.clear()
            with self._lock:
                source_url = self._source_url

            self._emit_status("解析串流網址中...", False, "")
            try:
                stream_url, device_id = resolve_stream_url(
                    source_url, timeout_sec=self.io_timeout_sec
                )
            except Exception as e:
                self.logger.warning(f"[StreamReader] 無法解析串流網址: {e}")
                self._emit_status("解析網址失敗，重試中...", False, "")
                self._interruptible_wait(self.reconnect_delay_sec)
                continue

            if self._stop_evt.is_set() or self._reconnect_evt.is_set():
                continue

            with self._lock:
                self._resolved_url = stream_url

            tag = f"{device_id} -> " if device_id else ""
            self.logger.info(f"[StreamReader] 嘗試開啟串流: {tag}{stream_url}")
            self._emit_status("連線中...", False, stream_url)

            cap = None
            try:
                cap = self._open_capture(stream_url)
                if not cap.isOpened():
                    self.logger.warning(f"[StreamReader] 無法開啟串流: {stream_url}")
                    self._emit_status("連線失敗，準備重試...", False, stream_url)
                    self._interruptible_wait(self.reconnect_delay_sec)
                    continue

                with self._lock:
                    self._is_connected = True
                self._emit_status("已連線（即時接收中）", True, stream_url)
                self.logger.info(f"[StreamReader] 串流連線成功: {stream_url}")

                consecutive_read_fail = 0
                while not self._stop_evt.is_set() and not self._reconnect_evt.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        consecutive_read_fail += 1
                        if consecutive_read_fail >= 5:
                            self.logger.warning(
                                "[StreamReader] 連續讀取畫面失敗，準備重新連線..."
                            )
                            break
                        time.sleep(0.05)
                        continue

                    consecutive_read_fail = 0
                    now = time.monotonic()
                    with self._lock:
                        self._latest_frame = frame
                        self._last_frame_monotonic = now
                        self._frame_count += 1

            except Exception as e:
                self.logger.error(f"[StreamReader] 串流讀取例外: {e}")
            finally:
                with self._lock:
                    self._is_connected = False
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

            if not self._stop_evt.is_set() and not self._reconnect_evt.is_set():
                self._emit_status("串流中斷，自動重連中...", False, stream_url)
                self._interruptible_wait(self.reconnect_delay_sec)

        self.logger.info("[StreamReader] 背景拉流執行緒已結束。")