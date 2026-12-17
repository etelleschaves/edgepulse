"""Zero-dependency HTTP & Server-Sent Events (SSE) telemetry API for edgepulse."""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from edgepulse.models import (
    DriftDecision,
    PipelineStats,
    SpectralFeatures,
    TelemetryFrame,
)

logger = logging.getLogger(__name__)

_MAX_INGEST_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap
_REQUIRED_INGEST_FIELDS = (
    "sensor_id",
    "seq_no",
    "timestamp_ns",
    "sample_rate_hz",
    "values",
)


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted list."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return round(sorted_values[0], 4)
    rank = (n - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_values[lo], 4)
    frac = rank - lo
    return round(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]), 4)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class TelemetryState:
    """Thread-safe in-memory telemetry store and SSE event broker."""

    def __init__(
        self,
        *,
        max_alerts: int = 200,
        max_latencies: int = 10_000,
        max_subscriber_queue: int = 256,
    ) -> None:
        if max_alerts <= 0:
            raise ValueError("max_alerts must be positive")
        if max_latencies <= 0:
            raise ValueError("max_latencies must be positive")
        if max_subscriber_queue <= 0:
            raise ValueError("max_subscriber_queue must be positive")

        self._lock = threading.RLock()
        self._stats = PipelineStats()
        self._sensors: dict[str, tuple[SpectralFeatures, DriftDecision]] = {}
        self._alerts: deque[dict[str, Any]] = deque(maxlen=max_alerts)
        self._max_latencies = max_latencies
        self._max_subscriber_queue = max_subscriber_queue
        self._subscribers: set[queue.Queue[dict[str, Any] | None]] = set()

    @property
    def stats(self) -> PipelineStats:
        """Return a thread-safe snapshot copy of current PipelineStats."""
        with self._lock:
            s = self._stats
            return PipelineStats(
                frames_ingested=s.frames_ingested,
                frames_dropped_chaos=s.frames_dropped_chaos,
                windows_processed=s.windows_processed,
                alerts_emitted=s.alerts_emitted,
                drifts_detected=s.drifts_detected,
                bytes_raw_total=s.bytes_raw_total,
                bytes_transmitted=s.bytes_transmitted,
                wal_records_written=s.wal_records_written,
                parquet_rows_flushed=s.parquet_rows_flushed,
                latencies_ms=list(s.latencies_ms),
            )

    def record_frame(self, count: int = 1) -> None:
        """Increment ingested frame counter."""
        if count <= 0:
            return
        with self._lock:
            self._stats.frames_ingested += count

    def record_dropped(self, count: int = 1) -> None:
        """Increment chaos-dropped frame counter."""
        if count <= 0:
            return
        with self._lock:
            self._stats.frames_dropped_chaos += count

    def record_wal(self, count: int = 1) -> None:
        """Increment WAL records written counter."""
        if count <= 0:
            return
        with self._lock:
            self._stats.wal_records_written += count

    def record_parquet(self, rows: int = 1) -> None:
        """Increment Parquet rows flushed counter."""
        if rows <= 0:
            return
        with self._lock:
            self._stats.parquet_rows_flushed += rows

    def record(
        self,
        feat: SpectralFeatures,
        decision: DriftDecision,
        *,
        raw_bytes: int = 0,
        tx_bytes: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        """Record a processed window's features and drift decision, and fan out to SSE subscribers."""
        is_alert = decision.severity != "normal" or decision.drift_detected
        event: dict[str, Any] = {
            "event_type": "alert" if is_alert else "decision",
            "sensor_id": decision.sensor_id,
            "window_idx": decision.window_idx,
            "timestamp_ns": decision.timestamp_ns,
            "anomaly_score": decision.anomaly_score,
            "threshold": decision.threshold,
            "p_value": decision.p_value,
            "effective_alpha": decision.effective_alpha,
            "severity": decision.severity,
            "drift_detected": decision.drift_detected,
            "transmission": decision.transmission,
            "reason": decision.reason,
            "rms": feat.rms,
            "dominant_freq_hz": feat.dominant_freq_hz,
            "stuck_signal": feat.stuck_signal,
        }

        with self._lock:
            self._stats.windows_processed += 1
            self._stats.bytes_raw_total += max(0, int(raw_bytes))
            self._stats.bytes_transmitted += max(0, int(tx_bytes))
            if latency_ms > 0.0 and math.isfinite(latency_ms):
                self._stats.latencies_ms.append(float(latency_ms))
                overflow = len(self._stats.latencies_ms) - self._max_latencies
                if overflow > 0:
                    del self._stats.latencies_ms[:overflow]

            if decision.drift_detected:
                self._stats.drifts_detected += 1
            if is_alert:
                self._stats.alerts_emitted += 1
                self._alerts.append(event)

            self._sensors[feat.sensor_id] = (feat, decision)
            subscribers = tuple(self._subscribers)

        for sub_q in subscribers:
            payload = dict(event)
            try:
                sub_q.put_nowait(payload)
            except queue.Full:
                try:
                    sub_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    sub_q.put_nowait(payload)
                except queue.Full:
                    pass

    def subscribe(self) -> queue.Queue[dict[str, Any] | None]:
        """Register and return a bounded queue for live SSE event delivery."""
        sub_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self._max_subscriber_queue)
        with self._lock:
            self._subscribers.add(sub_q)
        return sub_q

    def unsubscribe(self, sub_q: queue.Queue[dict[str, Any] | None]) -> None:
        """Unregister a previously subscribed SSE queue."""
        with self._lock:
            self._subscribers.discard(sub_q)

    def close_subscribers(self) -> None:
        """Signal all active SSE subscribers to terminate cleanly."""
        with self._lock:
            subscribers = tuple(self._subscribers)
        for sub_q in subscribers:
            try:
                sub_q.put_nowait(None)
            except queue.Full:
                try:
                    sub_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    sub_q.put_nowait(None)
                except queue.Full:
                    pass

    def metrics_dict(self) -> dict[str, Any]:
        """Return JSON-serializable runtime metrics including latency percentiles."""
        with self._lock:
            s = self._stats
            sorted_lat = sorted(s.latencies_ms)
            return {
                "p50_latency_ms": _percentile(sorted_lat, 50.0),
                "p95_latency_ms": _percentile(sorted_lat, 95.0),
                "p99_latency_ms": _percentile(sorted_lat, 99.0),
                "bandwidth_saved_pct": s.bandwidth_saved_pct,
                "frames_ingested": s.frames_ingested,
                "frames_dropped_chaos": s.frames_dropped_chaos,
                "windows_processed": s.windows_processed,
                "alerts_emitted": s.alerts_emitted,
                "drifts_detected": s.drifts_detected,
                "bytes_raw_total": s.bytes_raw_total,
                "bytes_transmitted": s.bytes_transmitted,
                "wal_records_written": s.wal_records_written,
                "parquet_rows_flushed": s.parquet_rows_flushed,
                "sensors_active": len(self._sensors),
                "subscribers_active": len(self._subscribers),
            }

    def sensors_dict(self) -> dict[str, Any]:
        """Return JSON-serializable per-sensor latest spectral features and drift decision."""
        with self._lock:
            return {
                sensor_id: {
                    "sensor_id": sensor_id,
                    "features": asdict(feat),
                    "decision": asdict(decision),
                }
                for sensor_id, (feat, decision) in self._sensors.items()
            }

    def alerts_list(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent alerts (chronological order)."""
        if limit <= 0:
            return []
        with self._lock:
            alerts = list(self._alerts)
        return [dict(item) for item in alerts[-limit:]]


class _EdgePulseHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: TelemetryState,
        on_ingest: Callable[[TelemetryFrame], Any] | None,
        stop_event: threading.Event,
    ) -> None:
        self.state = state
        self.on_ingest = on_ingest
        self.stop_event = stop_event
        super().__init__(server_address, _EdgePulseRequestHandler)


class _EdgePulseRequestHandler(BaseHTTPRequestHandler):
    server: _EdgePulseHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("edgepulse-api: " + format, *args)

    def _send_json(self, status: HTTPStatus | int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/metrics":
            self._send_json(HTTPStatus.OK, self.server.state.metrics_dict())
            return

        if path == "/sensors":
            self._send_json(HTTPStatus.OK, self.server.state.sensors_dict())
            return

        if path == "/alerts":
            limit = 50
            if "limit" in params and params["limit"]:
                try:
                    limit = int(params["limit"][0])
                    if limit < 0:
                        raise ValueError("limit must be non-negative")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid limit parameter"})
                    return
            self._send_json(HTTPStatus.OK, {"alerts": self.server.state.alerts_list(limit=limit)})
            return

        if path == "/stream":
            self._handle_stream(params)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        if parsed.path != "/ingest":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing Content-Length header"})
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length header"})
            return
        if content_length <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
            return
        if content_length > _MAX_INGEST_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "request body exceeds maximum size"},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON payload"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object"})
            return

        missing = [field for field in _REQUIRED_INGEST_FIELDS if field not in payload]
        if missing:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"missing required fields: {', '.join(missing)}"},
            )
            return

        sensor_id = payload["sensor_id"]
        seq_no = payload["seq_no"]
        timestamp_ns = payload["timestamp_ns"]
        sample_rate_hz = payload["sample_rate_hz"]
        raw_values = payload["values"]

        if not isinstance(sensor_id, str) or not sensor_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "sensor_id must be a non-empty string"}
            )
            return
        if not _is_strict_int(seq_no):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "seq_no must be an integer"})
            return
        if not _is_strict_int(timestamp_ns):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "timestamp_ns must be an integer"})
            return
        if not _is_real_number(sample_rate_hz) or float(sample_rate_hz) <= 0.0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "sample_rate_hz must be a positive finite number"},
            )
            return
        if not isinstance(raw_values, list) or not all(_is_real_number(v) for v in raw_values):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "values must be a list of finite numbers"},
            )
            return

        protocol = payload.get("protocol", "edgepulse")
        if not isinstance(protocol, str) or not protocol.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "protocol must be a non-empty string"}
            )
            return
        corrupted = payload.get("corrupted", False)
        if not isinstance(corrupted, bool):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "corrupted must be a boolean"})
            return

        frame = TelemetryFrame(
            sensor_id=sensor_id,
            seq_no=seq_no,
            timestamp_ns=timestamp_ns,
            sample_rate_hz=float(sample_rate_hz),
            values=tuple(float(v) for v in raw_values),
            protocol=protocol,
            corrupted=corrupted,
        )

        self.server.state.record_frame()
        if self.server.on_ingest is not None:
            try:
                self.server.on_ingest(frame)
            except Exception as exc:
                logger.exception("on_ingest callback failed")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"ingest handler error: {exc}"},
                )
                return

        self._send_json(
            HTTPStatus.ACCEPTED,
            {
                "status": "accepted",
                "sensor_id": frame.sensor_id,
                "seq_no": frame.seq_no,
                "samples": len(frame.values),
            },
        )

    def _handle_stream(self, params: dict[str, list[str]]) -> None:
        max_events: int | None = None
        if "max_events" in params and params["max_events"]:
            try:
                max_events = int(params["max_events"][0])
                if max_events < 0:
                    raise ValueError("max_events must be non-negative")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid max_events parameter"})
                return

        sensor_filter: str | None = None
        if "sensor_id" in params and params["sensor_id"]:
            sensor_filter = params["sensor_id"][0]

        sub_q = self.server.state.subscribe()
        try:
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()

            if max_events == 0:
                return

            sent = 0
            last_activity = time.monotonic()
            keepalive_interval_s = 15.0

            while not self.server.stop_event.is_set():
                try:
                    event = sub_q.get(timeout=0.1)
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_activity >= keepalive_interval_s:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_activity = now
                    continue

                if event is None:
                    break

                if sensor_filter is not None and event.get("sensor_id") != sensor_filter:
                    continue

                chunk = f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()
                self.wfile.write(chunk)
                self.wfile.flush()
                last_activity = time.monotonic()
                sent += 1

                if max_events is not None and sent >= max_events:
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.state.unsubscribe(sub_q)


class EdgePulseServer:
    """Lightweight stdlib HTTP + SSE telemetry server."""

    def __init__(
        self,
        state: TelemetryState | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        on_ingest: Callable[[TelemetryFrame], Any] | None = None,
    ) -> None:
        self._state = state if state is not None else TelemetryState()
        self._host = host
        self._requested_port = port
        self._on_ingest = on_ingest
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._httpd: _EdgePulseHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def state(self) -> TelemetryState:
        return self._state

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        with self._lock:
            if self._httpd is not None:
                return int(self._httpd.server_address[1])
            return self._requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start_background(self) -> EdgePulseServer:
        """Bind socket and start serving requests in a daemon background thread."""
        with self._lock:
            if self._httpd is not None:
                return self
            self._stop_event.clear()
            httpd = _EdgePulseHTTPServer(
                (self._host, self._requested_port),
                state=self._state,
                on_ingest=self._on_ingest,
                stop_event=self._stop_event,
            )
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name=f"edgepulse-api-{httpd.server_address[1]}",
                daemon=True,
            )
            self._httpd = httpd
            self._thread = thread
            thread.start()
        return self

    def stop(self) -> None:
        """Stop the HTTP server, close SSE streams, and wait for clean shutdown."""
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
            self._stop_event.set()

        self._state.close_subscribers()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> EdgePulseServer:
        return self.start_background()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
