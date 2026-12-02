"""Small thread-safe TTL cache (database-free)."""
import threading
import time


class TTLCache:
    def __init__(self, ttl: float, clock=time.monotonic):
        self.ttl, self._clock, self._data, self._lock = ttl, clock, {}, threading.Lock()

    def get_or_set(self, key, fn):
        now = self._clock()
        with self._lock:
            hit = self._data.get(key)
            if hit and now - hit[0] < self.ttl:
                return hit[1]
        value = fn()                                         # computed outside the lock
        with self._lock:
            self._data[key] = (self._clock(), value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
