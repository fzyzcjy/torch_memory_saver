"""MUSA MemPool wrapper for torch_musa < 2.9.1.

torch_musa 2.9.1+ releases MemPool in ~MemPool and allows empty_cache() while
a pool is active, so it uses torch.musa.MemPool directly.
"""

import re
from contextlib import contextmanager

import torch


_MUSA_MEMPOOL_FIXED = (2, 9, 1)


def _musa_version_key(version: str):
    """Return (major, minor, patch) for a torch_musa version string."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def musa_requires_mempool_workaround() -> bool:
    """True on torch_musa < 2.9.1 (or unparseable versions)."""
    musa = getattr(torch, "musa", None)
    version = getattr(musa, "__version__", None) if musa is not None else None
    key = _musa_version_key(version) if isinstance(version, str) else None
    if key is None:
        return True
    return key < _MUSA_MEMPOOL_FIXED


class MusaMemPool:
    """Thin wrapper around ``torch.musa.MemPool`` with an explicit release."""

    def __init__(self, allocator=None):
        self._pool = (
            torch.musa.MemPool()
            if allocator is None
            else torch.musa.MemPool(allocator)
        )
        self._devices = set()
        self._released = False

    @property
    def id(self):
        return self._pool.id

    @property
    def allocator(self):
        return self._pool.allocator

    @contextmanager
    def use(self):
        assert self._pool is not None, "MusaMemPool already released"
        self._devices.add(torch.musa.current_device())
        # Older torch_musa aborts in empty_cache() while a MemPool is active.
        # Save originals first: torchada syncs writes between torch.musa and
        # torch.cuda, and binds torch.accelerator.empty_cache directly.
        saved = []
        for module_name in ("musa", "cuda", "accelerator"):
            module = getattr(torch, module_name, None)
            if module is not None and hasattr(module, "empty_cache"):
                saved.append((module, module.empty_cache))

        def _noop_empty_cache(*args, **kwargs):
            return None

        for module, _ in saved:
            if module.empty_cache is not _noop_empty_cache:
                module.empty_cache = _noop_empty_cache
        try:
            with torch.musa.use_mem_pool(self._pool):
                yield
        finally:
            for module, fn in saved:
                if module.empty_cache is not fn:
                    module.empty_cache = fn

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        release_pool = getattr(
            getattr(torch.musa, "_MUSAC", None), "_musa_releasePool", None
        )
        if release_pool is not None:
            for device in self._devices:
                release_pool(device, self.id)
        self._pool = None
        try:
            torch.musa.empty_cache()
        except RuntimeError as error:
            # Another mempool capture may still be active; the released pool is
            # already freeable, so a later empty_cache() will reclaim it.
            if "captures_underway.empty()" not in str(error):
                raise
