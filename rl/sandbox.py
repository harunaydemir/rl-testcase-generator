"""`worker.py` alt sürecini yöneten istemci (zaman aşımında süreç yenilenir)."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

_WORKER = Path(__file__).with_name("worker.py")
_DISCARD: Dict[str, Any] = {"status": "discard", "lines": [], "result": None, "error": "Timeout"}


class Sandbox:
    """Bir kaynak kodu ayrı süreçte yüklü tutar ve çağrıları orada çalıştırır."""

    def __init__(self, source: str, timeout_s: float = 3.0, load_timeout_s: float = 60.0) -> None:
        self.source = source
        self.timeout_s = timeout_s
        self.load_timeout_s = load_timeout_s
        self._dir = tempfile.TemporaryDirectory(prefix="rl_", ignore_cleanup_errors=True)
        self._proc: Optional[subprocess.Popen] = None
        self._replies: "queue.Queue[str]" = queue.Queue()
        self.loaded = self._start()

    def _start(self) -> Dict[str, Any]:
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        self._replies = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, "-P", str(_WORKER)] if sys.version_info >= (3, 11)
            else [sys.executable, str(_WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", cwd=self._dir.name, env=env)
        threading.Thread(target=self._read, args=(self._proc, self._replies), daemon=True).start()
        return self._ask({"source": self.source}, self.load_timeout_s) or dict(_DISCARD)

    @staticmethod
    def _read(proc: subprocess.Popen, replies: "queue.Queue[str]") -> None:
        with proc.stdout as stream:
            for line in stream:
                replies.put(line)
        replies.put("")

    def _ask(self, message: Dict[str, str], timeout_s: float) -> Optional[Dict[str, Any]]:
        try:
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()
            return json.loads(self._replies.get(timeout=timeout_s))
        except (OSError, ValueError, queue.Empty):
            self._stop()
            return None

    def call(self, text: str) -> Dict[str, Any]:
        """Çağrıyı çalıştırır; takılırsa süreci yenileyip 'discard' döndürür."""
        if self._proc is None:
            self._start()
        if self._proc is None:
            return dict(_DISCARD)
        return self._ask({"call": text}, self.timeout_s) or dict(_DISCARD)

    def _stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc = None

    def close(self) -> None:
        """Alt süreci ve geçici klasörü kapatır."""
        self._stop()
        self._dir.cleanup()
