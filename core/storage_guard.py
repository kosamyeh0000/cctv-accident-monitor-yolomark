import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Tuple


def setup_logger(log_dir: str = "logs", log_file: str = "app.log") -> logging.Logger:
    """初始化全域日誌系統（同時輸出至終端機與 logs/app.log）"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    full_log_path = log_path / log_file

    logger = logging.getLogger("CCTVMonitor")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(full_log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


class StorageGuard:
    """硬碟容量守護者：超過上限時自動刪除最舊的事件資料夾"""

    def __init__(
        self,
        output_dir: str = "outputs",
        max_gb: float = 30.0,
        target_ratio: float = 0.92,
        logger: logging.Logger | None = None,
    ):
        self._lock = threading.RLock()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_ratio = float(target_ratio)
        self.max_gb = max(0.5, float(max_gb))
        self.max_bytes = int(self.max_gb * (1024 ** 3))
        self.target_bytes = int(self.max_bytes * self.target_ratio)
        self.logger = logger or setup_logger()
        self._last_check_time = 0.0

    def set_output_dir(self, new_output_dir: str) -> Path:
        """動態切換監控的事件儲存資料夾"""
        target = Path(new_output_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.output_dir = target
            self._last_check_time = 0.0
        self.logger.info(f"[StorageGuard] 已切換事件儲存路徑監控：{target}")
        return target

    def set_max_gb(self, max_gb: float) -> float:
        """動態調整資料夾容量上限 (GB)"""
        val = max(0.5, float(max_gb))
        with self._lock:
            self.max_gb = val
            self.max_bytes = int(val * (1024 ** 3))
            self.target_bytes = int(self.max_bytes * self.target_ratio)
            self._last_check_time = 0.0
            target_gb = self.target_bytes / (1024 ** 3)
        self.logger.info(
            f"[StorageGuard] 已更新資料夾容量上限：{val:.1f} GB "
            f"(清理安全水位：{target_gb:.1f} GB)"
        )
        return val

    def _get_dir_size(self, path: Path) -> int:
        total = 0
        try:
            for item in path.rglob("*"):
                if item.is_file():
                    total += item.stat().st_size
        except Exception as e:
            self.logger.warning(f"計算資料夾大小時發生錯誤 ({path}): {e}")
        return total

    def get_usage_gb(self) -> float:
        with self._lock:
            target = self.output_dir
        return self._get_dir_size(target) / (1024 ** 3)

    def check_and_cleanup(self, force: bool = False, interval_sec: int = 60) -> Tuple[int, float]:
        """檢查容量並在超過上限時刪除最舊的事件資料夾"""
        with self._lock:
            now = time.time()
            target_dir = self.output_dir
            if not force and (now - self._last_check_time) < interval_sec:
                return 0, self._get_dir_size(target_dir) / (1024 ** 3)

            self._last_check_time = now
            current_bytes = self._get_dir_size(target_dir)

            if current_bytes <= self.max_bytes:
                return 0, current_bytes / (1024 ** 3)

            self.logger.info(
                f"[StorageGuard] 容量超過上限 "
                f"({current_bytes / (1024 ** 3):.2f} GB > {self.max_bytes / (1024 ** 3):.2f} GB)，"
                f"開始清理最舊事件 ({target_dir})..."
            )

            event_dirs = [d for d in target_dir.iterdir() if d.is_dir()]
            event_dirs.sort(key=lambda d: d.stat().st_mtime)

            deleted_count = 0
            for folder in event_dirs:
                if current_bytes <= self.target_bytes:
                    break

                folder_size = self._get_dir_size(folder)
                try:
                    shutil.rmtree(folder)
                    current_bytes = max(0, current_bytes - folder_size)
                    deleted_count += 1
                    self.logger.info(
                        f"[StorageGuard] 已刪除最舊事件資料夾: {folder.name} "
                        f"(釋放 {folder_size / (1024 ** 2):.1f} MB)"
                    )
                except Exception as e:
                    self.logger.error(f"[StorageGuard] 刪除資料夾失敗 ({folder}): {e}")

            final_gb = current_bytes / (1024 ** 3)
            self.logger.info(
                f"[StorageGuard] 清理完成，共刪除 {deleted_count} 個事件資料夾，目前容量: {final_gb:.2f} GB"
            )
            return deleted_count, final_gb