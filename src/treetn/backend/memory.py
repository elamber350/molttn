"""GPU memory of CuPy's default memory pool, in GiB."""

from contextlib import contextmanager

from .selection import _import_cupy

_GIB = 2**30


class _GPUMemoryRecorder:
    """Live and reserved bytes of CuPy's default pool, and the peak live bytes within a 'track_peak()' block.

    CuPy keeps freed blocks for reuse, so reserved (pool) >= the highest live peak so far; the gap is reuse slack.
    The peak comes from a memory hook called on every pool malloc/free in the current thread while tracking.
    """

    def __init__(self) -> None:
        cp = _import_cupy()
        recorder = self

        class _PeakHook(cp.cuda.MemoryHook):
            name = "treetn_peak"

            def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
                recorder._live += mem_size
                recorder._peak = max(recorder._peak, recorder._live)

            def free_postprocess(self, device_id, mem_size, mem_ptr, pmem_id):
                recorder._live -= mem_size

        self._pool = cp.get_default_memory_pool()
        self._hook = _PeakHook()
        self._live = self._peak = 0

    def used_gib(self) -> float:
        return self._pool.used_bytes() / _GIB

    def pool_gib(self) -> float:
        return self._pool.total_bytes() / _GIB

    def peak_gib(self) -> float:
        """Peak live GiB within the latest 'track_peak()' block."""
        return self._peak / _GIB

    @contextmanager
    def track_peak(self):
        self._live = self._peak = self._pool.used_bytes()
        with self._hook:
            yield
