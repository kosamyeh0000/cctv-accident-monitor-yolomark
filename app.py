import ctypes
import os
import signal
import sys
import traceback
from pathlib import Path

# 鎖定工作目錄為 app.py 所在資料夾，避免從捷徑或排程器啟動時找不到相對路徑
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

# 必須在建立 QApplication / 載入 WebEngine 前設定 Chromium 參數
# 防止視窗被其他遊戲或視窗遮擋時，Chromium 自動節流或停止更新影像
os.environ.setdefault(
    "QTWEBENGINE_CHROMIUM_FLAGS",
    " ".join(
        [
            "--autoplay-policy=no-user-gesture-required",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
        ]
    ),
)

# 若 GTX 1650 與遊戲同時運行時出現內嵌網頁黑屏或顯存吃緊，可取消下方註解改用軟體渲染
# os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] += " --disable-gpu"

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from core.storage_guard import setup_logger
from ui.main_window import MainWindow


def set_windows_app_id(app_id: str = "AccidentMonitor.CCTV.24hr") -> None:
    """設定 Windows 應用程式識別碼，讓工作列圖示與通知歸類一致"""
    if sys.platform.startswith("win"):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception:
            pass


def install_exception_hook(logger) -> None:
    """攔截未處理例外並寫入 logs/app.log，方便 24hr 掛機排查問題"""

    def _excepthook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical(f"[Crash] 偵測到未處理例外：\n{tb_text}")
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook


def main() -> int:
    logger = setup_logger("logs", "app.log")
    install_exception_hook(logger)
    set_windows_app_id()

    # 使用 QtWebEngine 前先啟用 OpenGL Context 共享
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)

    # 讓 Windows 螢幕縮放（125%/150%）比例更穩定
    if hasattr(Qt.HighDpiScaleFactorRoundingPolicy, "PassThrough"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication(sys.argv)
    app.setApplicationName("路口車禍即時偵測系統")

    window_ref: list[MainWindow] = []

    # 讓終端機 Ctrl+C 走 MainWindow.closeEvent()，確保錄影安全封存
    def _handle_sigint(_sig, _frame):
        logger.info("[App] 收到 Ctrl+C 中斷訊號，正在安全關閉並封存錄影...")
        if window_ref:
            window_ref[0].close()
        else:
            app.quit()

    signal.signal(signal.SIGINT, _handle_sigint)
    # 定期喚醒 Python 事件迴圈，使 Windows 終端機下的 SIGINT 能即時被接收
    sig_timer = QTimer()
    sig_timer.start(500)
    sig_timer.timeout.connect(lambda: None)

    config_path = BASE_DIR / "config.json"
    if not config_path.exists():
        logger.warning(f"[App] 找不到 {config_path}，將使用預設設定啟動。")

    try:
        import torch

        cuda_info = (
            f"CUDA 可用 ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "CUDA 不可用（將改用 CPU 推論）"
        )
    except Exception as e:
        cuda_info = f"無法確認 PyTorch 狀態 ({e})"

    logger.info("=" * 50)
    logger.info(f"[App] 啟動路口車禍即時偵測系統 | 目錄: {BASE_DIR}")
    logger.info(f"[App] 運算裝置: {cuda_info}")
    logger.info("=" * 50)

    try:
        window = MainWindow(config_path=str(config_path))
        window_ref.append(window)
        window.show()
    except Exception as e:
        tb_text = traceback.format_exc()
        logger.critical(f"[App] 主視窗初始化失敗：\n{tb_text}")
        QMessageBox.critical(
            None,
            "啟動失敗",
            f"程式啟動時發生錯誤，詳細紀錄已寫入 logs/app.log：\n\n{e}",
        )
        return 1

    exit_code = app.exec()
    logger.info(f"[App] 程式已正常結束（exit_code={exit_code}）。")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())