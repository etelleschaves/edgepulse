"""Thread-safe fixed-capacity ring buffer and CRC32-framed binary Write-Ahead Log."""

from __future__ import annotations

import os
import struct
import threading
import zlib
from pathlib import Path
from types import TracebackType
from typing import Any, Generic, TypeVar

T = TypeVar("T")

WAL_MAGIC = b"EPWL"
HEADER_STRUCT = struct.Struct(">4sI")
CRC_STRUCT = struct.Struct(">I")
HEADER_SIZE = HEADER_STRUCT.size  # 8 bytes: 4B magic + 4B uint32 payload_len
CRC_SIZE = CRC_STRUCT.size  # 4 bytes: uint32 CRC32
MAX_PAYLOAD_LEN = 0xFFFFFFFF


class RingBuffer(Generic[T]):
    """Thread-safe fixed-capacity circular buffer that overwrites oldest items when full."""

    __slots__ = ("_buf", "_capacity", "_head", "_size", "_dropped", "_lock")

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._buf: list[Any] = [None] * capacity
        self._capacity = capacity
        self._head = 0
        self._size = 0
        self._dropped = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    def __len__(self) -> int:
        with self._lock:
            return self._size

    def push(self, item: T) -> bool:
        """Push an item into the buffer.

        Returns True if pushed without eviction, or False if the buffer was full
        and the oldest item was overwritten (incrementing ``dropped_count``).
        """
        with self._lock:
            if self._size == self._capacity:
                self._buf[self._head] = item
                self._head = (self._head + 1) % self._capacity
                self._dropped += 1
                return False

            write_idx = (self._head + self._size) % self._capacity
            self._buf[write_idx] = item
            self._size += 1
            return True

    def pop(self) -> T | None:
        """Remove and return the oldest item, or None if the buffer is empty."""
        with self._lock:
            if self._size == 0:
                return None
            item: T = self._buf[self._head]
            self._buf[self._head] = None
            self._head = (self._head + 1) % self._capacity
            self._size -= 1
            return item

    def drain(self, max_items: int | None = None) -> list[T]:
        """Remove and return up to ``max_items`` oldest items in FIFO order.

        If ``max_items`` is None, drains all items currently in the buffer.
        """
        if max_items is not None and max_items < 0:
            raise ValueError(f"max_items must be >= 0, got {max_items}")

        with self._lock:
            count = self._size if max_items is None else min(self._size, max_items)
            if count == 0:
                return []

            items: list[T] = []
            for _ in range(count):
                items.append(self._buf[self._head])
                self._buf[self._head] = None
                self._head = (self._head + 1) % self._capacity
            self._size -= count
            return items

    def snapshot(self) -> list[T]:
        """Return a non-destructive copy of all buffered items in FIFO order."""
        with self._lock:
            return [
                self._buf[(self._head + offset) % self._capacity] for offset in range(self._size)
            ]


def _compute_record_crc(header: bytes, payload: bytes) -> int:
    """Compute unsigned 32-bit CRC over record header and payload."""
    return zlib.crc32(payload, zlib.crc32(header)) & 0xFFFFFFFF


def _scan_wal(path: Path) -> tuple[list[bytes], int, int]:
    """Scan a WAL file sequentially and return (valid_records, valid_offset, corrupted_tail_bytes)."""
    if not path.exists():
        return [], 0, 0

    file_size = path.stat().st_size
    if file_size == 0:
        return [], 0, 0

    records: list[bytes] = []
    valid_offset = 0

    with path.open("rb") as fp:
        while valid_offset < file_size:
            header = fp.read(HEADER_SIZE)
            if len(header) < HEADER_SIZE:
                break

            magic, payload_len = HEADER_STRUCT.unpack(header)
            if magic != WAL_MAGIC:
                break

            record_size = HEADER_SIZE + payload_len + CRC_SIZE
            if valid_offset + record_size > file_size:
                break

            payload = fp.read(payload_len)
            if len(payload) < payload_len:
                break

            crc_bytes = fp.read(CRC_SIZE)
            if len(crc_bytes) < CRC_SIZE:
                break

            (stored_crc,) = CRC_STRUCT.unpack(crc_bytes)
            if stored_crc != _compute_record_crc(header, payload):
                break

            records.append(payload)
            valid_offset += record_size

    corrupted_tail_bytes = file_size - valid_offset
    return records, valid_offset, corrupted_tail_bytes


class BinaryWAL:
    """Append-only binary Write-Ahead Log with magic framing and CRC32 verification.

    Wire record layout:
        [4B magic b'EPWL'][4B payload_len uint32 BE][payload bytes][4B zlib.crc32 uint32 BE]
    """

    def __init__(self, path: str | Path, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._default_fsync = fsync
        self._lock = threading.Lock()
        self._fp = self.path.open("ab")
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def append(self, payload: bytes, fsync: bool | None = None) -> int:
        """Append a single framed record to the WAL and return total bytes written."""
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
        raw_payload = bytes(payload)
        payload_len = len(raw_payload)
        if payload_len > MAX_PAYLOAD_LEN:
            raise ValueError(f"payload length {payload_len} exceeds uint32 maximum")

        header = HEADER_STRUCT.pack(WAL_MAGIC, payload_len)
        crc = _compute_record_crc(header, raw_payload)
        frame = header + raw_payload + CRC_STRUCT.pack(crc)
        do_fsync = self._default_fsync if fsync is None else fsync

        with self._lock:
            if self._closed:
                raise ValueError("Cannot append to a closed BinaryWAL")
            self._fp.write(frame)
            self._fp.flush()
            if do_fsync:
                os.fsync(self._fp.fileno())
        return len(frame)

    def flush(self, *, fsync: bool = False) -> None:
        """Flush buffered writes to the OS (and optionally fsync to disk)."""
        with self._lock:
            if self._closed:
                raise ValueError("Cannot flush a closed BinaryWAL")
            self._fp.flush()
            if fsync:
                os.fsync(self._fp.fileno())

    def close(self) -> None:
        """Flush and close the underlying WAL file handle."""
        with self._lock:
            if not self._closed:
                self._fp.flush()
                self._fp.close()
                self._closed = True

    def __enter__(self) -> BinaryWAL:
        with self._lock:
            if self._closed:
                raise ValueError("Cannot enter context on a closed BinaryWAL")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @staticmethod
    def replay(path: str | Path) -> tuple[list[bytes], int]:
        """Sequentially replay all valid CRC-verified records from ``path``.

        Stops gracefully at the first truncated or CRC-corrupted record without raising
        and returns ``(valid_records, corrupted_tail_bytes)``.
        """
        records, _, corrupted_tail_bytes = _scan_wal(Path(path))
        return records, corrupted_tail_bytes

    @staticmethod
    def truncate_corrupt_tail(path: str | Path) -> int:
        """Truncate any corrupt or partially written tail bytes from ``path``.

        Returns the number of trailing bytes removed so subsequent appends resume cleanly.
        """
        wal_path = Path(path)
        _, valid_offset, corrupted_tail_bytes = _scan_wal(wal_path)
        if corrupted_tail_bytes > 0:
            with wal_path.open("r+b") as fp:
                fp.truncate(valid_offset)
                fp.flush()
                os.fsync(fp.fileno())
        return corrupted_tail_bytes
