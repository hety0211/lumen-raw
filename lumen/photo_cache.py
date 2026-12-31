"""Bounded read-through caches for immutable camera data, shared across workers."""
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
import threading


class SharedReads:
    """One owner per key. Failures and zero-cost results are never cached."""
    def __init__(self, limit=0):
        self.limit = limit
        self.lock = threading.Lock()
        self.entries = OrderedDict()
        self.pending = {}
        self.used = 0

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.pending.clear()
            self.used = 0

    def file(self, path, read, cost):
        try:
            path = Path(path).resolve()
            stat = path.stat()
        except OSError:
            return read()
        return self.get((path, stat.st_ino, stat.st_size, stat.st_mtime_ns), read, cost)

    def get(self, key, read, cost=None):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][0]
            future = self.pending.get(key)
            owner = future is None
            if owner:
                future = self.pending[key] = Future()
        if not owner:
            return future.result()
        try:
            result = read()
            size = cost(result) if cost else 0
            if 0 < size <= self.limit:
                with self.lock:
                    # A clear() during the read must not repopulate the cache.
                    if self.pending.get(key) is future:
                        self.entries[key] = result, size
                        self.used += size
                        while self.used > self.limit:
                            self.used -= self.entries.popitem(last=False)[1][1]
            future.set_result(result)
            return result
        except BaseException as error:
            future.set_exception(error)
            raise
        finally:
            with self.lock:
                if self.pending.get(key) is future:
                    del self.pending[key]
