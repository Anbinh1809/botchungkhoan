"""Small cross-platform process lock and heartbeat helpers."""

import json
import os
import tempfile
import time


class ProcessInstanceLock:
    """Keep one long-running bot instance per lock path."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.handle = None
        self.acquired = False

    def acquire(self):
        if self.acquired:
            return True
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        try:
            self.handle = open(self.path, "a+b")
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b"\0")
                self.handle.flush()
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.acquired = True
            return True
        except (OSError, ImportError):
            self.close()
            return False

    def close(self):
        if not self.handle:
            return
        try:
            self.handle.seek(0)
            if self.acquired:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        except (OSError, ImportError):
            pass
        finally:
            self.acquired = False
            self.handle.close()
            self.handle = None

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError(f"Another process already owns {self.path}")
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.close()


def write_heartbeat(path, payload):
    """Atomically publish a small health snapshot for the dashboard."""
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        os.makedirs(directory, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            dir=directory, prefix=".heartbeat-", suffix=".json.tmp"
        )
        safe_payload = dict(payload) if isinstance(payload, dict) else {}
        safe_payload["updated_at"] = time.time()
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(safe_payload, handle, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def remove_heartbeat(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
