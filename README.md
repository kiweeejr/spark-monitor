# Spark Monitor

A single-file dashboard for the NVIDIA DGX Spark (GB10). It charts GPU utilization, GPU and system temperatures, GPU power, SM clock, CPU usage (overall and per core) and unified memory. It also detects which models are being served and shades every chart with the model that was busy at that moment.

- Needs only Python 3, which DGX OS already has. There is nothing to pip install.
- Reads the GPU through NVML, which is cheaper than running `nvidia-smi` every second. If NVML isn't available, it falls back to `nvidia-smi`. A button on the page shows the full `nvidia-smi` output.
- Finds servers automatically: **vLLM, SGLang, llama.cpp, Ollama, TensorRT-LLM, LMDeploy, TGI, Hibana, Infernix, NInfer**, or any OpenAI-compatible server. It recognizes their processes and probes local ports.
- Keeps 7 days of history in SQLite (`~/.local/share/spark-monitor/metrics.db`). History survives restarts.
- Includes a **model comparison** table: busy time, average GPU load, average and peak temperature, average and peak power, energy (Wh), tokens, tok/s, tokens per Wh, and peak memory for each model.

## Run it

```bash
python3 spark_monitor.py --port 9000
# open http://<spark-ip>:9000
```

## Install as a service (starts on boot)

```bash
chmod +x install.sh
./install.sh 9000            # pick any free port
journalctl -u spark-monitor -f
```

## How "which model is busy" is decided

1. **Request metrics (exact).** vLLM always exposes `/metrics`. For SGLang, start the server with `--enable-metrics`. For llama.cpp, use `--metrics`. A model counts as busy while it has running requests or its token counters are going up. You also get gen/prompt tok/s and KV-cache usage for it.
2. **GPU load (estimate).** If a server has no metrics (Ollama, or llama.cpp without `--metrics`), it counts as busy when GPU utilization is above 15%. This only works when it is the only loaded model without metrics. Otherwise the page shows a notice that the load can't be attributed.

## Useful options

| Flag | Default | Purpose |
|---|---|---|
| `--port` | 9000 | Dashboard port |
| `--host` | 0.0.0.0 | Use `127.0.0.1` to allow local or SSH-tunnel access only |
| `--endpoint NAME=URL` | – | Add a server that isn't found automatically, e.g. a Docker container mapped to another port: `--endpoint qwen=http://127.0.0.1:9001`. Repeatable. |
| `--scan-ports` | `8000-8010,8080-8082,8888,11434,30000,23333` | Local ports to probe |
| `--interval` | 1 | Seconds between samples |
| `--busy-threshold` | 15 | GPU % for the GPU-load estimate |
| `--retention-days` | 7 | How much history to keep |
| `--demo` | – | Synthetic GPU data, for trying the page on a machine without a GPU |

## API

`/api/live`, `/api/history?window=15m|1h|6h|24h|7d`, `/api/summary?window=…`, `/api/stats` (today / 7 days / all time), `/api/engines`, `/api/logs?key=…`, `/api/cores?window=…` and `/api/nvidia-smi` return JSON or text. You can use them to feed other tools.

Note: the dashboard has no login. On an untrusted network, use `--host 127.0.0.1` and reach it through an SSH tunnel (`ssh -L 9000:localhost:9000 spark`).

## Start and stop the dashboard on its own

```bash
cd /home/ker/Documents/spark-monitor
./start.sh     # starts it on port 9000 (or shows it's already running)
./stop.sh      # stops it; your models keep running
```

## Model scripts

Model start/stop scripts use `monitor.sh`:

```bash
source /home/ker/Documents/spark-monitor/monitor.sh
monitor_start          # start the dashboard if it isn't running
monitor_stop 8888      # after stopping the model on port 8888
```

`monitor_stop` stops the dashboard only if a model script started it **and** no other model is still being served. If you started it with `./start.sh`, model scripts always leave it running. Override with `KEEP_MONITOR=1` or `STOP_MONITOR=1`.

Compose-based models (such as Qwen3.8-Flash-Next) keep their own `compose-up.sh` / `compose-down.sh` in their repo folder; those scripts use these same helpers.

## What's charted

GPU utilization, CPU utilization, temperatures, GPU power, unified memory, SM clock, and per model: generation throughput (with average while busy), time to first token, and KV cache usage (% and tokens). TTFT and KV cache need request metrics: vLLM has them by default, SGLang with `--enable-metrics`, llama.cpp with `--metrics` (KV only). Hibana and Ollama don't report them.

## Prefill and speculative decoding

The Models tab shows, where the engine reports it:

- **Prompt Processing / Prefill Throughput**: measured per request as tokens prefilled ÷ time spent prefilling
  (vLLM's prefill timer or llama.cpp's prompt seconds; otherwise time to first token, which includes queue wait).
  Hibana reports no prefill timing, so it keeps the older input-rate figure.
- **Prefill Amount**: input tokens actually computed (cache hits excluded), last request and window total.
- **Speculative Decoding**: acceptance rate and tokens per step (vLLM `spec_decode_*`, SGLang `spec_accept_length`,
  and any metric named with spec/mtp/draft/eagle).
- **Requests**: batch size against the max slots from `--max-num-seqs`, `--max-running-requests`, `-np` or llama.cpp's `/props`.
- **Engines** panel: version, endpoint, container, launch command and the settings that matter.

## Logs tab

Shows the tail of each model server's output: `docker logs` for containers, the file its output is redirected
to for processes (e.g. `> server.log 2>&1` in a start script), otherwise the systemd journal. Filter, errors and
warnings only, follow. The dashboard has no login, so anyone who can reach port 9000 can read these logs: use
`--no-logs` to turn the tab off, or `--host 127.0.0.1` with an SSH tunnel.

## Statistics page

Pick Today, Last 7 days, This month or All time. Circular meters show busy share, average GPU utilization, average
decode speed, prefix hit and peak temperatures; tiles show tokens used, prefill computed vs served from cache,
requests, TTFT, GPU energy (with generated tokens per Wh) and preemptions. Below: hourly bars for the last 24 hours
(tokens generated, GPU energy), per-day bars (tokens per model, energy and busy hours; hover a bar for the day's
numbers) and the per-model table. Days run midnight to midnight in the Spark's local time.

Each finished day is saved permanently in the `daily_models` and `daily_system` tables of the same database, so
all-time figures stay after `--retention-days` trims the detailed history. "Prefill (computed)" is only recorded
from this version on.

## Overview

A health banner ("All systems normal", or what's wrong) with decode, GPU temperature, hottest CPU sensor, GPU power and
peak decode; circular gauges for GPU, temperatures, power, memory, decode throughput and CPU; an Inference row for all
models together (prefill speed and throughput, TTFT p50/p95, requests vs slots and finished per minute, KV cache /
prefix hit / draft acceptance); today's GPU energy and LLM tokens with hourly bars and month totals; recent activity;
the loaded models; and history charts. The status pill in the header reads NORMAL, WARNING or CRITICAL with the key
numbers. Warnings: throttling, GPU ≥ 85 °C, CPU ≥ 90 °C, memory ≥ 90 %, swapping, KV cache ≥ 95 % active, all slots
busy with a queue.

The Models tab has the GPU and system history charts (utilization, temperature, power, unified memory, CPU) next
to the per-model charts. The System tab holds the remaining hardware detail: clocks, disk and network, the per-core
heatmap, temperature sensors, GPU processes, GPU details and raw `nvidia-smi` output.

## Models tab extras

Decode per request (1 ÷ time per output token, engines with an ITL histogram), request size (average prompt and
output), time per request (queue / prefill / decode), finished requests per minute with stop / max-tokens / abort
counts (vLLM), draft acceptance by position (vLLM), and efficiency in generated tokens per joule of GPU energy.

## How each engine's KV figure is shown

- **vLLM, SGLang**: their figure only counts memory held by requests (reusable prefix cache counts as free), so it is shown as *active* directly.
- **Infernix, llama.cpp**: their figure includes reusable cache. With no requests running the dashboard shows 0% active and the rest as cache; while requests run, Infernix gets an exact split from its request log (below), llama.cpp shows the combined figure.
- **Hibana**: reports no KV figure, so no KV tile is shown.

## Infernix: active vs cached KV

Infernix's `/metrics` counts reusable prompt cache as "used" KV pages, so usage stays high when idle.
The dashboard splits it into **active** (held by requests) and **cache** (reusable, freed when needed):

- with no requests running, active is 0% and everything used is cache (always available);
- while requests run, the exact split comes from Infernix's request log. Start Infernix with
  `--request-log-jsonl /path/requests.jsonl`. The dashboard finds the path on Infernix's command line;
  if Infernix runs in Docker, mount that folder to the host and pass
  `MONITOR_ARGS="--infernix-log /host/path/requests.jsonl" ./start.sh`.

## Unrecognised engines

Any other process holding more than 1 GB of GPU memory is listed on the Models tab as a
"GPU process", with its memory and busy time estimated from GPU load, so a loaded model never goes
missing just because its engine is new. Send its `/metrics` output to add full support.
