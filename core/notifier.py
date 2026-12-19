import logging
import threading
from pathlib import Path
from typing import Optional

try:
    from winotify import Notification, audio
    HAS_WINOTIFY = True
except ImportError:
    HAS_WINOTIFY = False


class WindowsNotifier:
    """Windows 桌面通知工具（非同步發送，避免阻塞推論與 UI 執行緒）"""

    def __init__(
        self,
        app_id: str = "路口車禍即時偵測系統",
        logger: Optional[logging.Logger] = None,
    ):
        self.app_id = app_id
        self.logger = logger or logging.getLogger("CCTVMonitor")

        if not HAS_WINOTIFY:
            self.logger.warning(
                "[Notifier] 尚未安裝 winotify，桌面通知將改為僅寫入日誌（請執行 pip install winotify）。"
            )

    def _send_async(
        self,
        title: str,
        message: str,
        duration: str = "short",
        launch_path: Optional[str] = None,
        play_sound: bool = True,
    ) -> None:
        """在背景執行緒發送 Windows Toast 通知"""

        def _worker():
            if not HAS_WINOTIFY:
                self.logger.info(f"[Notifier-LogOnly] {title} | {message}")
                return

            try:
                toast = Notification(
                    app_id=self.app_id,
                    title=title,
                    msg=message,
                    duration=duration,  # "short" 或 "long"
                )
                if play_sound:
                    toast.set_audio(audio.Default, loop=False)

                # 點擊通知可直接打開對應的事件資料夾
                if launch_path:
                    p = Path(launch_path).resolve()
                    if p.exists():
                        toast.add_actions(label="開啟事件資料夾", launch=str(p))

                toast.show()
                self.logger.info(f"[Notifier] 已發送通知: {title} - {message}")
            except Exception as e:
                self.logger.error(f"[Notifier] 發送桌面通知失敗: {e}")

        threading.Thread(target=_worker, daemon=True).start()

    def send_accident_alert(
        self,
        event_time_str: str,
        confidence: float,
        event_dir: str,
        pre_event_seconds: float = 30.0,
        post_event_seconds: float = 30.0,
        snapshot_interval_sec: int = 5,
        auto_label_enabled: bool = False,
        max_event_duration_min: Optional[float] = None,
    ) -> None:
        """發送疑似車禍偵測警報通知（動態帶入目前錄影與標註設定）"""
        label_text = "（含 YOLO 自動標註）" if auto_label_enabled else ""
        cap_text = (
            f"\n單一事件上限：{max_event_duration_min:.0f} 分鐘"
            if max_event_duration_min is not None
            else ""
        )
        msg = (
            f"時間：{event_time_str}\n"
            f"信心度：{confidence * 100:.1f}%\n"
            f"已啟動錄影（前{pre_event_seconds:.0f}s～結束後{post_event_seconds:.0f}s）"
            f"與每{int(snapshot_interval_sec)}s截圖{label_text}。{cap_text}"
        )
        self._send_async(
            title="⚠️ 偵測到疑似車禍事件",
            message=msg,
            duration="long",
            launch_path=event_dir,
            play_sound=True,
        )

    def send_stream_warning(self, reload_count: int, reason: str) -> None:
        """發送 CCTV 連續異常／斷流警報通知"""
        title = "🚨 CCTV 串流連續異常"
        message = (
            f"原因：{reason}\n"
            f"已自動重整 {reload_count} 次仍未恢復，請檢查網路或交通局網站狀態。"
        )
        self._send_async(
            title=title,
            message=message,
            duration="long",
            play_sound=False,
        )

    def send_info(self, title: str, message: str) -> None:
        """發送一般系統狀態通知（例如資源保護暫停／恢復）"""
        self._send_async(
            title=title,
            message=message,
            duration="short",
            play_sound=False,
        )