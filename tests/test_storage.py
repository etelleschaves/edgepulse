"""Unit and concurrency tests for edgepulse.storage (RingBuffer and BinaryWAL)."""

from __future__ import annotations

import struct
import threading
import time
from pathlib import Path

import pytest

from edgepulse.storage import (
    CRC_SIZE,
    HEADER_SIZE,
    HEADER_STRUCT,
    WAL_MAGIC,
    BinaryWAL,
    RingBuffer,
)


class TestRingBuffer:
    def test_invalid_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            RingBuffer(0)
        with pytest.raises(ValueError):
            RingBuffer(-5)

    def test_fifo_push_pop_snapshot_and_drain(self) -> None:
        buf: RingBuffer[int] = RingBuffer(capacity=4)
        assert buf.capacity == 4
        assert len(buf) == 0
        assert buf.dropped_count == 0
        assert buf.pop() is None
        assert buf.snapshot() == []
        assert buf.drain() == []

        for i in range(4):
            assert buf.push(i) is True

        assert len(buf) == 4
        assert buf.dropped_count == 0
        assert buf.snapshot() == [0, 1, 2, 3]
        assert len(buf) == 4  # snapshot is non-destructive

        assert buf.pop() == 0
        assert buf.drain(max_items=2) == [1, 2]
        assert buf.drain(max_items=0) == []
        assert len(buf) == 1
        assert buf.drain() == [3]
        assert len(buf) == 0

        with pytest.raises(ValueError):
            buf.drain(max_items=-1)

    def test_overwrite_and_drop_counting(self) -> None:
        buf: RingBuffer[str] = RingBuffer(capacity=3)
        assert buf.push("a") is True
        assert buf.push("b") is True
        assert buf.push("c") is True
        assert buf.dropped_count == 0

        # Buffer full: oldest entries overwritten and counted.
        assert buf.push("d") is False
        assert buf.push("e") is False
        assert len(buf) == 3
        assert buf.dropped_count == 2
        assert buf.snapshot() == ["c", "d", "e"]

        # Popping frees space so subsequent push does not drop.
        assert buf.pop() == "c"
        assert buf.push("f") is True
        assert buf.dropped_count == 2
        assert buf.drain() == ["d", "e", "f"]
        assert len(buf) == 0
        assert buf.dropped_count == 2

    def test_concurrent_producers_and_consumers_conservation(self) -> None:
        capacity = 16
        num_producers = 4
        items_per_producer = 500
        total_produced = num_producers * items_per_producer

        buf: RingBuffer[tuple[int, int]] = RingBuffer(capacity=capacity)
        consumed: list[tuple[int, int]] = []
        consumed_lock = threading.Lock()
        producers_done = threading.Event()
        errors: list[BaseException] = []

        def producer(pid: int) -> None:
            try:
                for seq in range(items_per_producer):
                    buf.push((pid, seq))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def consumer(use_drain: bool) -> None:
            try:
                while not producers_done.is_set() or len(buf) > 0:
                    if use_drain:
                        batch = buf.drain(max_items=4)
                        if batch:
                            with consumed_lock:
                                consumed.extend(batch)
                        else:
                            time.sleep(0.0005)
                    else:
                        item = buf.pop()
                        if item is not None:
                            with consumed_lock:
                                consumed.append(item)
                        else:
                            time.sleep(0.0005)
                    # Interleave snapshot reads under contention.
                    snap = buf.snapshot()
                    assert len(snap) <= capacity
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        prod_threads = [
            threading.Thread(target=producer, args=(pid,)) for pid in range(num_producers)
        ]
        cons_threads = [
            threading.Thread(target=consumer, args=(False,)),
            threading.Thread(target=consumer, args=(True,)),
        ]

        for t in cons_threads + prod_threads:
            t.start()
        for t in prod_threads:
            t.join()
        producers_done.set()
        for t in cons_threads:
            t.join()

        assert errors == []
        remaining = buf.drain()
        all_received = consumed + remaining

        # No item can be delivered twice, and exact conservation must hold.
        assert len(all_received) == len(set(all_received))
        assert len(all_received) + buf.dropped_count == total_produced

    def test_concurrent_producers_force_overwrites(self) -> None:
        """Fast multi-threaded producers without consumer must accurately count all drops."""
        capacity = 8
        num_producers = 4
        items_per_producer = 300
        total_produced = num_producers * items_per_producer

        buf: RingBuffer[int] = RingBuffer(capacity=capacity)
        overwrites = 0
        overwrites_lock = threading.Lock()

        def producer(offset: int) -> None:
            nonlocal overwrites
            local_overwrites = 0
            for i in range(items_per_producer):
                if not buf.push(offset + i):
                    local_overwrites += 1
            with overwrites_lock:
                overwrites += local_overwrites

        threads = [
            threading.Thread(target=producer, args=(p * items_per_producer,))
            for p in range(num_producers)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(buf) == capacity
        assert buf.dropped_count == total_produced - capacity
        assert overwrites == buf.dropped_count
        assert len(set(buf.snapshot())) == capacity


class TestBinaryWAL:
    def test_wire_format_and_round_trip_replay(self, tmp_path: Path) -> None:
        wal_path = tmp_path / "telemetry.wal"
        payloads = [
            b"",
            b"hello-edgepulse",
            bytes(range(256)),
            b"\x00\xff" * 2048,
        ]

        with BinaryWAL(wal_path) as wal:
            assert wal.closed is False
            for idx, payload in enumerate(payloads):
                written = wal.append(payload, fsync=(idx == len(payloads) - 1))
                assert written == HEADER_SIZE + len(payload) + CRC_SIZE

            # Replay while WAL is still open works because append flushes.
            live_records, live_corrupt = BinaryWAL.replay(wal_path)
            assert live_records == payloads
            assert live_corrupt == 0

        assert wal.closed is True
        with pytest.raises(ValueError):
            wal.append(b"after-close")

        # Verify exact wire framing of first two records on disk.
        raw = wal_path.read_bytes()
        magic0, len0 = HEADER_STRUCT.unpack_from(raw, 0)
        assert magic0 == WAL_MAGIC == b"EPWL"
        assert len0 == 0
        offset1 = HEADER_SIZE + len0 + CRC_SIZE
        magic1, len1 = HEADER_STRUCT.unpack_from(raw, offset1)
        assert magic1 == b"EPWL"
        assert len1 == len(payloads[1])
        assert raw[offset1 + HEADER_SIZE : offset1 + HEADER_SIZE + len1] == payloads[1]

        records, corrupt_bytes = BinaryWAL.replay(wal_path)
        assert records == payloads
        assert corrupt_bytes == 0

    def test_replay_and_truncate_missing_or_empty_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.wal"
        assert BinaryWAL.replay(missing) == ([], 0)
        assert BinaryWAL.truncate_corrupt_tail(missing) == 0

        empty = tmp_path / "empty.wal"
        empty.write_bytes(b"")
        assert BinaryWAL.replay(empty) == ([], 0)
        assert BinaryWAL.truncate_corrupt_tail(empty) == 0

    @pytest.mark.parametrize(
        "corrupt_target",
        ["payload", "crc", "magic", "huge_length"],
    )
    def test_bit_flip_crc_and_header_rejection(self, tmp_path: Path, corrupt_target: str) -> None:
        wal_path = tmp_path / f"corrupt_{corrupt_target}.wal"
        p0, p1, p2 = b"record-0", b"record-1-payload", b"record-2"

        with BinaryWAL(wal_path) as wal:
            size0 = wal.append(p0)
            size1 = wal.append(p1)
            size2 = wal.append(p2)

        data = bytearray(wal_path.read_bytes())
        assert len(data) == size0 + size1 + size2

        # Corrupt record 1 (middle record); record 0 must still be replayed cleanly.
        if corrupt_target == "payload":
            data[size0 + HEADER_SIZE + 3] ^= 0x01
        elif corrupt_target == "crc":
            data[size0 + HEADER_SIZE + len(p1) + 2] ^= 0x80
        elif corrupt_target == "magic":
            data[size0 + 1] ^= 0x04
        elif corrupt_target == "huge_length":
            struct.pack_into(">I", data, size0 + 4, 0xFFFFFFFF)

        wal_path.write_bytes(bytes(data))

        records, corrupted_tail_bytes = BinaryWAL.replay(wal_path)
        assert records == [p0]
        assert corrupted_tail_bytes == size1 + size2

    @pytest.mark.parametrize(
        "cut_bytes_from_end",
        [
            1,  # truncated inside CRC trailer
            CRC_SIZE,  # CRC completely missing
            CRC_SIZE + 5,  # truncated inside payload
            CRC_SIZE + 12 + 3,  # truncated inside 8-byte header
        ],
    )
    def test_truncated_partial_write_crash_recovery(
        self, tmp_path: Path, cut_bytes_from_end: int
    ) -> None:
        wal_path = tmp_path / f"partial_{cut_bytes_from_end}.wal"
        p0 = b"valid-record-0"
        p1 = b"valid-record-1"
        p2 = b"123456789012"  # 12 bytes

        with BinaryWAL(wal_path) as wal:
            wal.append(p0)
            wal.append(p1)
            size2 = wal.append(p2)

        raw = wal_path.read_bytes()
        truncated = raw[:-cut_bytes_from_end]
        wal_path.write_bytes(truncated)

        expected_corrupt_tail = size2 - cut_bytes_from_end
        records, corrupted_tail_bytes = BinaryWAL.replay(wal_path)
        assert records == [p0, p1]
        assert corrupted_tail_bytes == expected_corrupt_tail

    def test_truncate_corrupt_tail_and_resume_appends(self, tmp_path: Path) -> None:
        wal_path = tmp_path / "recover.wal"
        p0, p1, p2 = b"alpha", b"beta", b"gamma-partial"

        with BinaryWAL(wal_path) as wal:
            size0 = wal.append(p0)
            size1 = wal.append(p1)
            wal.append(p2)

        # Clean file reports 0 truncated bytes.
        assert BinaryWAL.truncate_corrupt_tail(wal_path) == 0

        # Simulate crash leaving partial tail bytes from p2 + garbage.
        raw = wal_path.read_bytes()
        partial = raw[: size0 + size1 + HEADER_SIZE + 3]
        wal_path.write_bytes(partial)

        records_before, corrupt_before = BinaryWAL.replay(wal_path)
        assert records_before == [p0, p1]
        assert corrupt_before == HEADER_SIZE + 3

        removed = BinaryWAL.truncate_corrupt_tail(wal_path)
        assert removed == HEADER_SIZE + 3
        assert wal_path.stat().st_size == size0 + size1
        assert BinaryWAL.truncate_corrupt_tail(wal_path) == 0

        # Resume appending after recovery.
        p3, p4 = b"delta-resumed", b"epsilon-resumed"
        with BinaryWAL(wal_path, fsync=True) as wal:
            wal.append(p3)
            wal.append(p4)

        records_after, corrupt_after = BinaryWAL.replay(wal_path)
        assert records_after == [p0, p1, p3, p4]
        assert corrupt_after == 0

    def test_truncate_corrupt_tail_on_crc_bit_flip_and_resume(self, tmp_path: Path) -> None:
        wal_path = tmp_path / "recover_crc.wal"
        with BinaryWAL(wal_path) as wal:
            size0 = wal.append(b"good-0")
            size1 = wal.append(b"corrupt-1")

        data = bytearray(wal_path.read_bytes())
        data[size0 + HEADER_SIZE] ^= 0xFF
        wal_path.write_bytes(bytes(data))

        removed = BinaryWAL.truncate_corrupt_tail(wal_path)
        assert removed == size1

        with BinaryWAL(wal_path) as wal:
            wal.append(b"good-2")

        records, corrupt = BinaryWAL.replay(wal_path)
        assert records == [b"good-0", b"good-2"]
        assert corrupt == 0

    def test_concurrent_wal_appends(self, tmp_path: Path) -> None:
        wal_path = tmp_path / "concurrent.wal"
        num_threads = 4
        records_per_thread = 50

        with BinaryWAL(wal_path) as wal:

            def writer(tid: int) -> None:
                for i in range(records_per_thread):
                    wal.append(f"t{tid}-r{i}".encode())

            threads = [threading.Thread(target=writer, args=(tid,)) for tid in range(num_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        records, corrupt = BinaryWAL.replay(wal_path)
        assert corrupt == 0
        expected = {
            f"t{tid}-r{i}".encode() for tid in range(num_threads) for i in range(records_per_thread)
        }
        assert len(records) == len(expected)
        assert set(records) == expected
