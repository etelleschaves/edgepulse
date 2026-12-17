# edgepulse

[![CI](https://github.com/etelleschaves/edgepulse/actions/workflows/ci.yml/badge.svg)](https://github.com/etelleschaves/edgepulse/actions/workflows/ci.yml)

Edge to cloud streaming of time-domain and frequency-domain features, with binary encoding, CRC32 checksumming, WAL, FFT over a sliding window, and alerts based on delayed true labels.

There are a number of requirements to be met when streaming data from an edge device: framing, local storage robust to crashes, efficient computation of frequency-domain features, coping with lost or missing data, and avoiding excessive use of bandwidth to send normal data. All these functions can be performed in Python using various libraries (`numpy`, `scipy`, `pyarrow`, `duckdb`, [`stopcast`](https://github.com/etelleschaves/stopcast)) and protocols (Modbus, MQTT, binary frames). In particular: reading data from sources via Modbus and MQTT; encoding to binary formats with CRC32; storing to a circular buffer and WAL (recovering from a corrupt tail); computing a range of rFFT-based features, verifying against Parseval's theorem; detecting change points and computing conformal thresholds given delayed labels; deciding whether and when to transmit data; storing received data to Hive-style directories of Zstd-compressed Parquet files, and querying; injecting a range of faults; and serving results via HTTP and SSE.

---

## Real CWRU Accelerometer Benchmark (Cross-Load Shift & Delayed-Label ACI)

8 accelerometer recordings, sampled at `12kHz`, were used from the CWRU Bearing Data Center. Only data corresponding to no load (`0HP`) and minimum load (`1HP`) on undamaged bearings (files `97.mat`, `98.mat`) was used to set thresholds, giving `1,419` rFFT windows. Test data consisted of `1,200` windows for `2HP` and `3HP` loads on undamaged bearings (files `99.mat`, `100.mat`), and `400` windows across `4` types of damaged bearing (files `105.mat`, `118.mat`, `130.mat`, `209.mat`).

![Delayed-Label ACI False-Alarm Rate and Edge Bandwidth Saved](artifacts/delayed_aci_cwru.svg)

| Policy (`target α = 0.05`, calibrated on `0–1 HP`) | Overall FAR | Late-Window FAR | Fault Recall | Bandwidth Saved | Final Effective $\alpha_t$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Static Conformal (no adaptation)** | **4.25%** | **4.25%** | **100.0%** | **69.5%** | 0.0500 |
| Delayed-Label Online ACI (`delay = 0`) | 5.08% | 5.12% | 100.0% | 68.9% | 0.0325 |
| Delayed-Label Online ACI (`delay = 10`) | 5.17% | 5.25% | 100.0% | 68.8% | 0.0325 |
| Delayed-Label Online ACI (`delay = 50`) | 5.75% | 5.75% | 100.0% | 68.4% | 0.0550 |
| Delayed-Label Online ACI (`delay = 150`) | 7.67% | 9.62% | 88.5% | 69.8% | 0.0938 |
| Delayed-Label Online ACI (`delay = 300`) | 7.42% | 9.12% | 100.0% | 67.2% | 0.3850 |

If labels are received with sufficient delay, simple application of Adaptive Conformal Inference will result in excessively high false alarm rates. With zero or `10` window delay, FARs were `5.08%` and `5.17%` respectively (for a nominal `5%` FAR), with `100%` recall of all faults. With delays of `150` to `300` windows (`gamma=0.025`), late-window FARs increased to between `9.12%` and `9.62%`, with a minimum recall of `88.5%` at `150` window delay. As expected, applying standard Conformal Inference gave better results (FAR `4.25%`) on this essentially stationary data set. So it would be desirable to reduce `gamma` with increasing delay, or stop updating the threshold if labels were unavailable for long periods.

### Dataset Caveats, Chaos Injection & End-to-End Performance

As noted above, these data sets are very clean, with constant load, and absence of VFD-induced frequencies and other transients. So it is not surprising that `100%` recall was achieved on all faults. Various sources of noise can therefore be injected into incoming data streams, including dropped packets, periods of no data, time-base errors, out-of-order data, constant value periods and additional frequencies. With such noise injected into file `99.mat`, an overall rate of `2,990.2` windows per second was achieved, with median and 99th percentile times to process each window of `0.289ms` and `0.532ms` respectively. Bandwidth was reduced by `80.82%`, and all `362` correct entries were recovered from the WAL following corruption of the last `20` bytes.

### Built by a 10-Agent Swarm Monitored by `stopcast`

The code was developed by 10 parallel agents monitored by `stopcast` operating on 10 worktrees. A total of `169` steps were completed, with an estimated `243,300` tokens, no incorrect aborts or clashes between worktrees (since the `-uall` option was implemented), and `1` readiness trigger right before completion.

---

## Quickstart & CLI

Requires Python `3.11+` and `uv` (or `pip`).

```bash
git clone https://github.com/etelleschaves/edgepulse.git
cd edgepulse
uv sync --extra dev
```

### Reproduce the CWRU Benchmark & Live Replay

```bash
mkdir -p data/cwru
for id in 97 98 99 100 105 118 130 209; do
  curl -fSL "https://engineering.case.edu/sites/default/files/${id}.mat" -o "data/cwru/${id}.mat"
done

# Run cross-load shift, delayed-label ACI sweep, chaos & WAL crash benchmark
uv run edgepulse benchmark --cwru-dir data/cwru

# Replay a real fault waveform through the pipeline with live TUI + chaos + WAL + Parquet
uv run edgepulse replay data/cwru/97.mat data/cwru/105.mat --packet-drop 0.05 --wal edge.wal --parquet ./pq_out

# Inspect CRC32 WAL integrity and recover corrupt tail bytes
uv run edgepulse inspect-wal edge.wal --truncate

# Start lightweight HTTP + SSE API (/health, /metrics, /sensors, /alerts, /ingest, /stream)
uv run edgepulse serve --port 8088
```

---

## Architecture

```text
src/edgepulse/
├── models.py          # Shared TelemetryFrame, SpectralFeatures, DriftDecision, ChaosConfig
├── storage.py         # Thread-safe RingBuffer & CRC32 BinaryWAL with corrupt-tail recovery
├── protocols.py       # EdgePulse binary, Modbus TCP (MBAP + 0x03/0x04), MQTT v3.1.1 PUBLISH
├── dsp.py             # Parseval-consistent Hann rFFT spectral features & SlidingWindowProcessor
├── drift.py           # RobustSpectralScorer, Page-Hinkley, delayed-label ACI, edge TX gate
├── sink.py            # Hive-partitioned Zstd Parquet sink & DuckDB SQL query layer
├── chaos.py           # Deterministic packet drop, blackout, skew, reorder, stuck, harmonic injector
├── api.py             # Stdlib ThreadingHTTPServer + Server-Sent Events (/stream)
├── invariants.py      # Parseval, CRC32, MQTT varint, and conformal monotonicity checks
├── cwru.py            # CWRU .mat loader, frame slicer, zero-dependency SVG chart renderer
├── tui.py             # Rich live-ops dashboard
├── pipeline.py        # End-to-end streaming edge-to-cloud orchestrator
├── benchmark.py       # Cross-load shift, delayed-label ACI, & chaos benchmark harness
└── cli.py             # Typer CLI entrypoints
```

Run unit tests, Hypothesis property-based fuzzing, and linter:

```bash
uv run pytest
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
