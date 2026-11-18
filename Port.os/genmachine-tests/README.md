# GenMachine Ren 13-i4 · AI test framework

8,000 deterministic tests across five realms, scoped to the apps on the GenMachine launcher.
Built for the confirmed hardware: Intel Core i3-4020Y (2C/4T, no GPU or NPU), 8 GB RAM.

| Realm | Apps | Tests | What is tested |
|---|---|---:|---|
| 1 · Voice & Audio | Voice Assistant | 500 | wake word (180 + 60 near misses), command WER in 3 noise profiles, intent routing, TTS, command latency |
| 2 · Vision & Perception | OCR Scanner, Object Detection, Security Monitor | 1,200 | OCR CER by lighting and skew, meter digits, detection IoU by class, scene, light and distance, 4 barcode types, zone intrusion and loitering |
| 3 · Data & Sensors | IoT Monitor, Anomaly Detect, Machine Diagnostics | 2,000 | reading validation, spike, drift, stuck and burst detection with lag limits, zero false alarms on healthy streams, fault diagnosis, alert hysteresis |
| 4 · Language & Logic | Local AI Chat, Edge AI Analytics, Data Dashboard | 3,500 | grounded QA, log summaries, alert triage, request to JSON query, instruction following, safety refusals vs. over-refusal, typos and 4 languages, context overflow, latency |
| 5 · Control & Integration | Remote Mgmt, Process Control, App Store | 800 | API contract, token auth and scopes, process state machine with e-stop and guard door, network failover, install, update and rollback, config schema, command injection filter |

## Quick start

```bash
pip install -r requirements.txt
python runner.py                 # all realms, mock backend, about 30 s
python runner.py --collect       # case counts per realm and kind
python runner.py --realm 3       # one realm
```

Plain pytest works too: `pytest realms/realm4_language -q`.

## Backends

**mock** (default) runs anywhere, in process. It proves different things per realm:

- **Realms 3 and 5, plus zone security and intent routing**: the reference logic in
  `genmachine/reference/` runs for real against independently constructed cases.
  These results are meaningful without the device.
- **Voice, vision and LLM tests**: the mock returns each case's ground truth, with small
  deterministic errors for WER and CER. This checks the harness and graders only. It says
  nothing about model quality.
- **Timing tests** (220) are skipped. Their budgets only mean something on the device.

**device** runs on the GenMachine:

```bash
python runner.py --backend device --sample-pct 10    # deterministic 10% subset first
```

| Needs | Default | Override |
|---|---|---|
| Ollama + model | `http://127.0.0.1:11434`, `qwen2.5:1.5b` | `--ollama-url`, `--llm-model` |
| Device agent (logic + management API) | `http://127.0.0.1:8700` | `--device-url` |
| Speech-to-text | `whisper-cli -m models/ggml-base.en.bin -nt -np -f {wav}` | `GENM_STT_CMD` |
| Text-to-speech | `piper --model models/{voice}.onnx --output_file {out}` | `GENM_TTS_CMD` |
| Wake word | none: prints `{"detected", "score"}` | `GENM_WAKE_CMD` |
| OCR / meters | `tesseract` | `GENM_OCR_CMD`, `GENM_METER_CMD` |
| Barcodes | `zbarimg -q {img}` (no Data Matrix support) | `GENM_BARCODE_CMD` |
| Object detection | none: prints `[{class, confidence, bbox}]` | `GENM_DETECT_CMD` |
| Recorded audio and photos | `data/` | `--corpus` |
| Token signing secret | `genmachine-test-secret` | `GENM_TOKEN_SECRET` |

Anything missing makes its tests **skip with a reason** instead of failing.
`python runner.py --manifest` writes `data/manifest.csv`, which lists every WAV and PNG to capture
and the conditions for each (speaker, distance, SNR, lighting, skew).

`python capture.py suite` walks that list one item at a time and puts each file where the suite looks for
it. It checks the format (16 kHz 16-bit mono WAV, PNG), asks for the box around each detection target,
and picks up where it stopped. `--record` captures with `arecord` and `ffmpeg` on the device,
`--import-dir` takes files recorded elsewhere by name, and `--list` shows progress. The same tool covers
the detector photos (`capture.py detector`) and the wake-word noise (`capture.py noise`) for
[../training](../training/README.md). Its tests: `python -m pytest -q tools_tests`.

Budget for a full device run: realm 4 alone is 3,500 local LLM calls. At a few tokens per second
on this CPU that is many hours, so start with `--sample-pct`.

### Device agent contract

The agent lives in [../agent](../agent/README.md). It exposes the reference functions as
`POST /v1/logic/<name>` (viewer token). The JSON body holds the keyword arguments, and the agent
returns the same JSON as `genmachine/reference`. The functions are `route_intent`, `evaluate_zone`,
`validate_reading`, `detect_anomalies`, `diagnose`, `alert_state`, `process_command`, `select_link`,
`appstore_op`, `validate_config` and `sanitize_command`. The management routes in
`genmachine/spec.py::API_ROUTES` are called directly, with the request bodies in `API_EXAMPLES`.

Every request carries `X-GenMachine-Dry-Run: 1`. The agent must evaluate and answer without
actuating anything. That covers reboots, OTA, process commands and app installs. The contract
tests call `POST /v1/system/reboot`.

## Layout

```
genmachine/
  budgets.py      every threshold the suite asserts. Tune here.
  spec.py         sensor ranges, API routes, state machine, config schema. The contract.
  cases/          deterministic generators, one module per realm
  reference/      reference implementation of the decision logic
  adapters.py     mock and device backends
  graders.py      WER, CER, IoU, JSON extraction, refusal detection
realms/           the five test modules
runner.py         scorecard, reports/summary.json, reports/summary.html
```

Every case id is stable (for example `r3-anom-pressure-drift-low-3`) and seeded from its own id,
so a failure reproduces exactly: `pytest -k r3-anom-pressure-drift-low-3`.
