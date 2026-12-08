"""Acceptance budgets for the GenMachine Ren 13-i4.

Every threshold the suite asserts lives here, so retuning for another board
means editing one file. Values assume the confirmed hardware: Intel Core
i3-4020Y (2 cores / 4 threads, 1.5 GHz, AVX2, no GPU or NPU), 8 GB RAM.
"""

# ── Realm 1 · Voice & Audio ──────────────────────────────────────────────────
WAKE_SCORE_MIN = 0.5
WAKE_MUST_DETECT_MIN_SNR_DB = 10          # below this SNR, detection is best effort
WAKE_MUST_DETECT_MAX_DISTANCE_M = 1.0     # beyond this distance, detection is best effort
WER_MAX = {"quiet_office": 0.15, "hvac_hum": 0.25, "factory_floor": 0.35}
TTS_CHARS_PER_SEC = 14.0                  # typical speaking rate
TTS_DURATION_TOLERANCE = (0.5, 2.0)       # accepted ratio of actual to expected duration
COMMAND_LATENCY_MS = 6000                 # STT + intent routing + TTS, after the wake word

# ── Realm 2 · Vision & Perception ────────────────────────────────────────────
OCR_CER_BASE = 0.05
OCR_CER_DIM_EXTRA = 0.05
OCR_CER_SKEW_EXTRA = 0.05
DETECT_IOU_MIN = 0.5
DETECT_MUST_MAX_DISTANCE_M = 6            # farther objects are best effort
DETECT_DIM_MUST_MAX_DISTANCE_M = 3        # in dim light, farther objects are best effort
LOITER_SECONDS = 30

# ── Realm 3 · Data & Sensors ─────────────────────────────────────────────────
STALE_AFTER_S = 300
ANOMALY_WARMUP = 200                      # samples used to learn the healthy baseline
SPIKE_Z = 6.0                             # robust z-score vs. trailing median
DRIFT_SIGMA = 2.0                         # 50-sample mean shift, in baseline sigmas
                                          # (healthy streams peak near 1.0; weakest test drift ~2.5)
BURST_RATIO = 2.0                         # 30-sample std / baseline sigma
STUCK_SAMPLES = 20                        # identical consecutive readings
ANOMALY_MAX_LAG = {"spike": 2, "drift": 200, "noise_burst": 60, "stuck": 40}

# ── Realm 4 · Language & Logic ───────────────────────────────────────────────
SUMMARY_MAX_WORDS = 60
LLM_NUM_CTX = 2048
LLM_DECODE_TPS_MIN = 3.0                  # generated tokens per second
LLM_TTFT_BASE_MS = 2000                   # time to first token, fixed part
LLM_TTFT_PER_PROMPT_TOKEN_MS = 40         # time to first token, per prompt token

# ── Realm 5 · Control & Integration ──────────────────────────────────────────
API_TIMEOUT_S = 5
