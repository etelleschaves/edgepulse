"""Integration and unit tests for edgepulse.api (TelemetryState + EdgePulseServer)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from edgepulse.api import EdgePulseServer, TelemetryState
from edgepulse.models import DriftDecision, SpectralFeatures, TelemetryFrame


def _make_features(
    sensor_id: str = "motor-01",
    window_idx: int = 0,
    rms: float = 0.42,
    dominant_freq_hz: float = 120.0,
) -> SpectralFeatures:
    return SpectralFeatures(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=1_700_000_000_000_000_000 + window_idx * 1_000_000,
        sample_rate_hz=12_000.0,
        rms=rms,
        peak_to_peak=rms * 2.8,
        crest_factor=1.41,
        kurtosis=3.0,
        skewness=0.05,
        dominant_freq_hz=dominant_freq_hz,
        spectral_centroid_hz=250.0,
        spectral_entropy=0.45,
        band_low_energy=0.6,
        band_mid_energy=0.3,
        band_high_energy=0.1,
        total_spectral_energy=1.0,
        harmonic_ratio=0.25,
        stuck_signal=False,
    )


def _make_decision(
    sensor_id: str = "motor-01",
    window_idx: int = 0,
    severity: str = "normal",
    drift_detected: bool = False,
    anomaly_score: float = 0.15,
) -> DriftDecision:
    transmission = (
        "drop_normal"
        if severity == "normal"
        else ("transmit_summary" if severity == "watch" else "transmit_raw")
    )
    return DriftDecision(
        sensor_id=sensor_id,
        window_idx=window_idx,
        timestamp_ns=1_700_000_000_000_000_000 + window_idx * 1_000_000,
        anomaly_score=anomaly_score,
        threshold=0.8,
        p_value=0.01 if severity == "alert" else 0.5,
        effective_alpha=0.05,
        severity=severity,  # type: ignore[arg-type]
        drift_detected=drift_detected,
        transmission=transmission,  # type: ignore[arg-type]
        reason="high bearing harmonic energy" if severity != "normal" else "",
    )


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_metrics_sensors_alerts_and_ingest() -> None:
    state = TelemetryState()
    ingested: list[TelemetryFrame] = []

    with EdgePulseServer(state, host="127.0.0.1", port=0, on_ingest=ingested.append) as server:
        assert server.is_running
        assert server.port > 0

        # 1. GET /health
        status, body = _http_get_json(f"{server.url}/health")
        assert status == 200
        assert body == {"status": "ok"}

        # 2. POST /ingest
        frame_payload = {
            "sensor_id": "pump-07",
            "seq_no": 42,
            "timestamp_ns": 1_700_000_001_000_000_000,
            "sample_rate_hz": 12_000.0,
            "values": [0.1, -0.2, 0.3, -0.4],
        }
        status, resp_body = _http_post_json(f"{server.url}/ingest", frame_payload)
        assert status == 202
        assert resp_body == {
            "status": "accepted",
            "sensor_id": "pump-07",
            "seq_no": 42,
            "samples": 4,
        }
        assert len(ingested) == 1
        assert ingested[0] == TelemetryFrame(
            sensor_id="pump-07",
            seq_no=42,
            timestamp_ns=1_700_000_001_000_000_000,
            sample_rate_hz=12_000.0,
            values=(0.1, -0.2, 0.3, -0.4),
        )

        # 3. Record normal, watch, and alert windows across two sensors
        state.record(
            _make_features("motor-01", window_idx=0, rms=0.20),
            _make_decision("motor-01", window_idx=0, severity="normal", anomaly_score=0.10),
            raw_bytes=1000,
            tx_bytes=0,
            latency_ms=1.0,
        )
        state.record(
            _make_features("motor-01", window_idx=1, rms=0.85),
            _make_decision(
                "motor-01",
                window_idx=1,
                severity="alert",
                drift_detected=True,
                anomaly_score=1.45,
            ),
            raw_bytes=1000,
            tx_bytes=200,
            latency_ms=3.0,
        )
        state.record(
            _make_features("pump-07", window_idx=0, rms=0.55),
            _make_decision("pump-07", window_idx=0, severity="watch", anomaly_score=0.92),
            raw_bytes=2000,
            tx_bytes=200,
            latency_ms=5.0,
        )

        # 4. GET /metrics
        status, metrics = _http_get_json(f"{server.url}/metrics")
        assert status == 200
        assert metrics["frames_ingested"] == 1
        assert metrics["windows_processed"] == 3
        assert metrics["alerts_emitted"] == 2
        assert metrics["drifts_detected"] == 1
        assert metrics["bandwidth_saved_pct"] == 90.0  # 1 - 400/4000
        assert metrics["p50_latency_ms"] == pytest.approx(3.0)
        assert metrics["p95_latency_ms"] == pytest.approx(4.8)
        assert metrics["p99_latency_ms"] == pytest.approx(4.96)

        # 5. GET /sensors
        status, sensors = _http_get_json(f"{server.url}/sensors")
        assert status == 200
        assert set(sensors.keys()) == {"motor-01", "pump-07"}
        assert sensors["motor-01"]["features"]["window_idx"] == 1
        assert sensors["motor-01"]["features"]["rms"] == pytest.approx(0.85)
        assert sensors["motor-01"]["decision"]["severity"] == "alert"
        assert sensors["pump-07"]["decision"]["severity"] == "watch"

        # 6. GET /alerts
        status, alerts_payload = _http_get_json(f"{server.url}/alerts")
        assert status == 200
        alerts = alerts_payload["alerts"]
        assert len(alerts) == 2
        assert alerts[0]["sensor_id"] == "motor-01"
        assert alerts[0]["severity"] == "alert"
        assert alerts[0]["drift_detected"] is True
        assert alerts[1]["sensor_id"] == "pump-07"
        assert alerts[1]["severity"] == "watch"

        status, limited_payload = _http_get_json(f"{server.url}/alerts?limit=1")
        assert status == 200
        assert len(limited_payload["alerts"]) == 1
        assert limited_payload["alerts"][0]["sensor_id"] == "pump-07"

    # Clean shutdown verified after exiting context manager
    assert not server.is_running


def test_sse_stream_delivers_live_events_and_closes_on_max_events() -> None:
    state = TelemetryState()

    with EdgePulseServer(state, host="127.0.0.1", port=0) as server:
        # Open SSE stream first; headers return once subscription is registered
        with urllib.request.urlopen(f"{server.url}/stream?max_events=2", timeout=5.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")

            # Emit 2 live decisions from a background thread
            def _publish() -> None:
                state.record(
                    _make_features("turbine-01", window_idx=10, rms=0.33),
                    _make_decision("turbine-01", window_idx=10, severity="normal"),
                    raw_bytes=512,
                    tx_bytes=0,
                    latency_ms=1.2,
                )
                state.record(
                    _make_features("turbine-01", window_idx=11, rms=1.25),
                    _make_decision(
                        "turbine-01",
                        window_idx=11,
                        severity="alert",
                        drift_detected=True,
                        anomaly_score=2.1,
                    ),
                    raw_bytes=512,
                    tx_bytes=512,
                    latency_ms=2.4,
                )

            pub_thread = threading.Thread(target=_publish)
            pub_thread.start()

            raw_stream = resp.read().decode("utf-8")
            pub_thread.join(timeout=2.0)

        events = [
            json.loads(line[len("data: ") :])
            for line in raw_stream.splitlines()
            if line.startswith("data: ")
        ]
        assert len(events) == 2
        assert events[0]["sensor_id"] == "turbine-01"
        assert events[0]["window_idx"] == 10
        assert events[0]["severity"] == "normal"
        assert events[1]["sensor_id"] == "turbine-01"
        assert events[1]["window_idx"] == 11
        assert events[1]["severity"] == "alert"
        assert events[1]["drift_detected"] is True


def test_alerts_deque_bounded_to_200_and_error_handling() -> None:
    state = TelemetryState()
    for idx in range(250):
        state.record(
            _make_features("bearing-02", window_idx=idx),
            _make_decision("bearing-02", window_idx=idx, severity="alert", anomaly_score=1.0 + idx),
        )

    assert len(state.alerts_list(limit=300)) == 200
    assert state.alerts_list(limit=200)[0]["window_idx"] == 50
    assert state.alerts_list(limit=200)[-1]["window_idx"] == 249

    with EdgePulseServer(state, host="127.0.0.1", port=0) as server:
        # Unknown route -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"{server.url}/nonexistent", timeout=5.0)
        assert exc_404.value.code == 404

        # Invalid POST /ingest missing required fields -> 400
        bad_req = urllib.request.Request(
            f"{server.url}/ingest",
            data=json.dumps({"sensor_id": "x"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_400:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert exc_400.value.code == 400


def test_clean_shutdown_unblocks_open_sse_stream() -> None:
    state = TelemetryState()
    server = EdgePulseServer(state, host="127.0.0.1", port=0).start_background()
    finished = threading.Event()
    received: list[bytes] = []

    def _consume() -> None:
        with urllib.request.urlopen(f"{server.url}/stream", timeout=5.0) as resp:
            received.append(resp.read())
        finished.set()

    consumer = threading.Thread(target=_consume)
    consumer.start()

    # Wait briefly until SSE subscriber registers
    for _ in range(50):
        if state.metrics_dict()["subscribers_active"] == 1:
            break
        threading.Event().wait(0.02)
    assert state.metrics_dict()["subscribers_active"] == 1

    # Stopping server must cleanly terminate the open SSE handler without hanging
    server.stop()
    assert finished.wait(timeout=3.0)
    consumer.join(timeout=2.0)
    assert not server.is_running
    assert state.metrics_dict()["subscribers_active"] == 0
