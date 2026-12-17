"""Keep the process's own stdout/stderr in memory so the viewer can show it in its Logs tab."""

from __future__ import annotations

import collections
import sys
import threading
import time


class _Tee:
    def __init__(self, stream, buf: "LogBuffer", tag: str):
        self._stream, self._buf, self._tag = stream, buf, tag

    def write(self, s: str) -> int:
        self._buf.add(s, self._tag)
        return self._stream.write(s)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class LogBuffer:
    def __init__(self, maxlen: int = 2000):
        self.lines: collections.deque[str] = collections.deque(maxlen=maxlen)
        self._partial = ""
        self._lock = threading.Lock()

    def add(self, s: str, tag: str = "") -> None:
        with self._lock:
            s = self._partial + s
            *full, self._partial = s.split("\n")
            stamp = time.strftime("%H:%M:%S")
            for line in full:
                if line.strip():
                    self.lines.append(f"{stamp} {tag}{line}")

    def text(self, last: int = 300) -> str:
        with self._lock:
            return "\n".join(list(self.lines)[-last:])

    def install(self) -> "LogBuffer":
        sys.stdout = _Tee(sys.stdout, self, "")
        sys.stderr = _Tee(sys.stderr, self, "[err] ")
        return self
