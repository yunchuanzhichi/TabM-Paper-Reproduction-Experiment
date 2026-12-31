"""Wall-clock prediction timing and sampled process RSS."""

from statistics import median
from threading import Event, Thread
from time import perf_counter

import psutil


class PeakRSS:
    """Sample process RSS while a run is active, including resident data."""

    def __init__(self, interval=0.02):
        self._process = psutil.Process()
        self._interval = interval
        self._stop = Event()
        self._thread = Thread(target=self._poll, daemon=True)
        self.peak_bytes = self._process.memory_info().rss

    def _sample(self):
        self.peak_bytes = max(self.peak_bytes, self._process.memory_info().rss)

    def _poll(self):
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def peak_mb(self):
        return self.peak_bytes / 2 ** 20


def measure_inference(predict, repeats):
    """Warm up, then time repeated predictions on the same full test set."""
    predict()
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        result = predict()
        durations.append(perf_counter() - start)
    return result, median(durations)
