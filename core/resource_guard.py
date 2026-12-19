import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Set

import psutil

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


@dataclass
class ResourceSnapshot:
    """當下系統資源快照與保護狀態"""
    cpu_pct: float
    ram_pct: float
    gpu_pct: Optional[float]
    vram_free_mb: Optional[float]
    matched_processes: List[str]
    should_pause: bool
    reason: str


class ResourceGuard:
    """系統資源與遊戲腳本守護者（雙軌偵測 + 防抖動 + 遲滯恢復）"""

    def __init__(
        self,
        enabled: bool = True,
        pause_debounce_sec: float = 5.0,
        resume_stable_sec: float = 20.0,
        cpu_pause_pct: float = 80.0,
        cpu_resume_pct: float = 50.0,
        ram_pause_pct: float = 85.0,
        ram_resume_pct: float = 65.0,
        gpu_pause_pct: float = 85.0,
        gpu_resume_pct: float = 40.0,
        vram_free_pause_mb: float = 800.0,
        vram_free_resume_mb: float = 1800.0,
        blacklist_processes: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.enabled = enabled
        self.pause_debounce_sec = float(pause_debounce_sec)
        self.resume_stable_sec = float(resume_stable_sec)

        self.cpu_pause_pct = float(cpu_pause_pct)
        self.cpu_resume_pct = float(cpu_resume_pct)
        self.ram_pause_pct = float(ram_pause_pct)
        self.ram_resume_pct = float(ram_resume_pct)
        self.gpu_pause_pct = float(gpu_pause_pct)
        self.gpu_resume_pct = float(gpu_resume_pct)
        self.vram_free_pause_mb = float(vram_free_pause_mb)
        self.vram_free_resume_mb = float(vram_free_resume_mb)

        self.blacklist: Set[str] = {
            p.strip().lower() for p in (blacklist_processes or []) if p.strip()
        }
        self.logger = logger or logging.getLogger("CCTVMonitor")

        # 狀態追蹤
        self._is_paused: bool = False
        self._overload_since: Optional[float] = None
        self._stable_since: Optional[float] = None
        self._current_reason: str = "正常"

        # 初始化 NVIDIA NVML
        self._nvml_handle = None
        if HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as e:
                self.logger.warning(f"[ResourceGuard] NVML 初始化失敗，將僅監控 CPU/RAM: {e}")
                self._nvml_handle = None
        else:
            self.logger.warning(
                "[ResourceGuard] 尚未安裝 nvidia-ml-py，將僅監控 CPU/RAM 與行程黑名單。"
            )

        # 預熱 psutil cpu_percent（第一次呼叫通常回傳 0）
        psutil.cpu_percent(interval=None)

    def update_blacklist(self, processes: List[str]) -> None:
        """從 UI 動態更新遊戲行程黑名單"""
        self.blacklist = {p.strip().lower() for p in processes if p.strip()}
        self.logger.info(f"[ResourceGuard] 已更新黑名單行程: {sorted(self.blacklist)}")

    def _read_gpu_stats(self) -> tuple[Optional[float], Optional[float]]:
        """讀取 GPU 核心使用率 (%) 與剩餘顯存 (MB)"""
        if self._nvml_handle is None:
            return None, None
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            gpu_pct = float(util.gpu)
            vram_free_mb = float(mem.free) / (1024 ** 2)
            return gpu_pct, vram_free_mb
        except Exception:
            return None, None

    def _find_blacklisted_processes(self) -> List[str]:
        """掃描目前執行中的黑名單程式"""
        if not self.blacklist:
            return []
        found = set()
        for proc in psutil.process_iter(attrs=["name"]):
            try:
                name = (proc.info.get("name") or "").strip().lower()
                if name in self.blacklist:
                    found.add(proc.info.get("name") or name)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return sorted(found)

    def check(self) -> ResourceSnapshot:
        """檢查一次系統狀態，回傳是否應該暫停推論"""
        cpu_pct = float(psutil.cpu_percent(interval=None))
        ram_pct = float(psutil.virtual_memory().percent)
        gpu_pct, vram_free_mb = self._read_gpu_stats()
        matched_procs = self._find_blacklisted_processes()

        if not self.enabled:
            self._is_paused = False
            self._overload_since = None
            self._stable_since = None
            self._current_reason = "效能保護已停用"
            return ResourceSnapshot(
                cpu_pct, ram_pct, gpu_pct, vram_free_mb, matched_procs, False, self._current_reason
            )

        now = time.time()

        # 1. 檢查黑名單行程（命中立即暫停，不等防抖）
        if matched_procs:
            self._overload_since = now
            self._stable_since = None
            reason = f"偵測到腳本行程: {', '.join(matched_procs)}"
            if not self._is_paused:
                self._is_paused = True
                self.logger.warning(f"[ResourceGuard] 立即暫停分析 - {reason}")
            self._current_reason = reason
            return ResourceSnapshot(
                cpu_pct, ram_pct, gpu_pct, vram_free_mb, matched_procs, True, reason
            )

        # 2. 檢查是否超過暫停門檻
        overload_reasons = []
        if cpu_pct >= self.cpu_pause_pct:
            overload_reasons.append(f"CPU {cpu_pct:.0f}% >= {self.cpu_pause_pct:.0f}%")
        if ram_pct >= self.ram_pause_pct:
            overload_reasons.append(f"RAM {ram_pct:.0f}% >= {self.ram_pause_pct:.0f}%")
        if gpu_pct is not None and gpu_pct >= self.gpu_pause_pct:
            overload_reasons.append(f"GPU {gpu_pct:.0f}% >= {self.gpu_pause_pct:.0f}%")
        if vram_free_mb is not None and vram_free_mb <= self.vram_free_pause_mb:
            overload_reasons.append(
                f"剩餘 VRAM {vram_free_mb:.0f}MB <= {self.vram_free_pause_mb:.0f}MB"
            )

        if not self._is_paused:
            if overload_reasons:
                if self._overload_since is None:
                    self._overload_since = now
                elapsed = now - self._overload_since
                if elapsed >= self.pause_debounce_sec:
                    self._is_paused = True
                    self._stable_since = None
                    self._current_reason = "資源不足: " + ", ".join(overload_reasons)
                    self.logger.warning(f"[ResourceGuard] 暫停分析 - {self._current_reason}")
                else:
                    self._current_reason = f"負載偏高 ({elapsed:.0f}/{self.pause_debounce_sec:.0f}s)"
            else:
                self._overload_since = None
                self._current_reason = "正常"
        else:
            # 目前處於暫停狀態：必須低於較寬鬆的「恢復門檻」並持續一段時間
            is_recovered = (
                cpu_pct <= self.cpu_resume_pct
                and ram_pct <= self.ram_resume_pct
                and (gpu_pct is None or gpu_pct <= self.gpu_resume_pct)
                and (vram_free_mb is None or vram_free_mb >= self.vram_free_resume_mb)
            )
            if is_recovered:
                if self._stable_since is None:
                    self._stable_since = now
                elapsed = now - self._stable_since
                if elapsed >= self.resume_stable_sec:
                    self._is_paused = False
                    self._overload_since = None
                    self._stable_since = None
                    self._current_reason = "正常"
                    self.logger.info("[ResourceGuard] 系統資源已穩定恢復，重新啟動偵測。")
                else:
                    self._current_reason = f"等待資源穩定恢復 ({elapsed:.0f}/{self.resume_stable_sec:.0f}s)"
            else:
                self._stable_since = None
                if overload_reasons:
                    self._current_reason = "等待資源釋放: " + ", ".join(overload_reasons)
                else:
                    self._current_reason = "等待資源降至恢復門檻以下..."

        return ResourceSnapshot(
            cpu_pct=cpu_pct,
            ram_pct=ram_pct,
            gpu_pct=gpu_pct,
            vram_free_mb=vram_free_mb,
            matched_processes=matched_procs,
            should_pause=self._is_paused,
            reason=self._current_reason,
        )

    def shutdown(self) -> None:
        """程式結束時釋放 NVML 資源"""
        if HAS_PYNVML and self._nvml_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_handle = None