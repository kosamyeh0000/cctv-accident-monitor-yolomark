import logging
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class StreamStatus:
    """串流健康狀態回傳結果"""
    healthy: bool
    need_reload: bool
    need_alert: bool
    reason: str
    brightness: float
    diff_score: float
    consecutive_reloads: int


class StreamGuard:
    """異常畫面與斷流偵測（Stale Frame & Black Screen Guard）"""

    def __init__(
        self,
        stale_seconds: float = 25.0,
        black_brightness_threshold: float = 12.0,
        diff_threshold: float = 0.8,
        max_consecutive_reloads: int = 3,
        logger: Optional[logging.Logger] = None,
    ):
        self.stale_seconds = float(stale_seconds)
        self.black_brightness_threshold = float(black_brightness_threshold)
        self.diff_threshold = float(diff_threshold)
        self.max_consecutive_reloads = int(max_consecutive_reloads)
        self.logger = logger or logging.getLogger("CCTVMonitor")

        self._prev_gray_small: Optional[np.ndarray] = None
        self._abnormal_since: Optional[float] = None
        self._last_reason: str = "正常"
        self.consecutive_reloads: int = 0
        self._alert_sent_for_streak: bool = False

    def reset_timers(self, reset_reload_count: bool = False) -> None:
        """重整/重連完成或從暫停恢復時呼叫，清空舊計時器"""
        self._prev_gray_small = None
        self._abnormal_since = None
        self._last_reason = "正常"
        if reset_reload_count:
            self.consecutive_reloads = 0
            self._alert_sent_for_streak = False

    def mark_reload_triggered(self) -> None:
        """當主視窗執行一次異常自動重連時呼叫"""
        self.consecutive_reloads += 1
        self._prev_gray_small = None
        self._abnormal_since = None
        self.logger.warning(
            f"[StreamGuard] 觸發自動重連 (連續第 {self.consecutive_reloads} 次)"
        )

    def check_frame(self, frame_bgr: np.ndarray) -> StreamStatus:
        """檢查單一影格是否全黑、單色或長時間凍結"""
        now = time.time()

        if frame_bgr is None or frame_bgr.size == 0:
            return self._handle_abnormal(now, "無法取得有效畫面", 0.0, 0.0)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)

        brightness = float(np.mean(small))
        if self._prev_gray_small is None:
            self._prev_gray_small = small
            return StreamStatus(
                healthy=True,
                need_reload=False,
                need_alert=False,
                reason="初始化中",
                brightness=brightness,
                diff_score=0.0,
                consecutive_reloads=self.consecutive_reloads,
            )

        diff_score = float(np.mean(cv2.absdiff(small, self._prev_gray_small)))
        self._prev_gray_small = small

        is_black = brightness < self.black_brightness_threshold
        is_frozen = diff_score < self.diff_threshold

        if is_black:
            return self._handle_abnormal(now, "畫面全黑或過暗", brightness, diff_score)
        if is_frozen:
            return self._handle_abnormal(now, "畫面凍結／靜止不變", brightness, diff_score)

        if self._abnormal_since is not None or self.consecutive_reloads > 0:
            self.logger.info("[StreamGuard] CCTV 畫面已恢復正常更新。")
        self._abnormal_since = None
        self._last_reason = "正常"
        self.consecutive_reloads = 0
        self._alert_sent_for_streak = False

        return StreamStatus(
            healthy=True,
            need_reload=False,
            need_alert=False,
            reason="正常",
            brightness=brightness,
            diff_score=diff_score,
            consecutive_reloads=0,
        )

    def _handle_abnormal(
        self,
        now: float,
        reason: str,
        brightness: float,
        diff_score: float,
    ) -> StreamStatus:
        if self._abnormal_since is None:
            self._abnormal_since = now
            self._last_reason = reason

        elapsed = now - self._abnormal_since
        need_reload = elapsed >= self.stale_seconds
        need_alert = False

        if need_reload and self.consecutive_reloads >= self.max_consecutive_reloads:
            if not self._alert_sent_for_streak:
                need_alert = True
                self._alert_sent_for_streak = True

        return StreamStatus(
            healthy=False,
            need_reload=need_reload,
            need_alert=need_alert,
            reason=f"{reason} ({elapsed:.0f}/{self.stale_seconds:.0f}s)",
            brightness=brightness,
            diff_score=diff_score,
            consecutive_reloads=self.consecutive_reloads,
        )