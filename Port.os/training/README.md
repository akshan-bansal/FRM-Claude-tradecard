# Port.os training

Four models, trained across ten industrial sectors from one shared taxonomy, [sectors.py](sectors.py):
discrete manufacturing, automotive and battery, power generation and grid, oil and gas, water and
wastewater, food and beverage, pharma and life sciences, logistics and warehousing, mining and
minerals, buildings and data centers. Each sector brings its own assets, measurements, alarms,
background sounds and object classes.

| Model | Trains on | Status |
|---|---|---|
| Alert triage (URGENT / WARNING / INFO) | this PC, CPU, about 2 minutes | **Trained**, installed in the agent |
| Voice intent (13 intents + unknown) | this PC, CPU, about 2 minutes | **Trained**, installed in the agent |
| LLM fine-tune (qwen2.5:1.5b, LoRA) | a CUDA GPU | Dataset built, script ready, not trained |
| "Hey Gen" wake word (openWakeWord) | a GPU, or many CPU hours | Config and noise plan ready, not trained |
| Object detector (YOLO11n) | a GPU, plus labeled photos | Classes and capture plan ready, not trained |

## Classifier results

Measured on the development PC (i7-8550U). The i3-4020Y will be slower, still a few milliseconds per call.

| | Alert triage | Intent |
|---|---|---|
| Training rows (templates) | 9,000 | 8,400 |
| **Held-out sector**: train on 9, test on the 10th, mean | 96.9% (worst: mining 94.1%) | 99.9% (worst: food and beverage 99.6%) |
| **External**: the test suite's own cases | 87.7% on 600 alerts · typos 86.3% · 4 languages 84.8% · long input 80.8% | 36 of 40 voice commands |
| In-domain random split (optimistic) | 99.9% | 99.8% |
| Prediction time | 0.7 ms | 0.7 ms |

The gap between the held-out-sector and external scores is the useful signal. Templates teach
sector vocabulary well, but the suite's alerts use wording they never produce ("calibration due
in 5 days", "oil level low"), and most external misses are WARNING read as INFO. The fix is more
varied text, which is what the Claude data step adds. Nothing was tuned against the external cases.

In the agent, keyword rules still route voice commands first, so all 40 suite commands route
correctly. The intent model only handles phrasings the rules miss, and only at 60% confidence or more.
New logic endpoints: `POST /v1/logic/triage_alert` and `POST /v1/logic/classify_intent`, each taking `{"text": ...}`.

Retrain: `python classifiers/train.py` (writes `agent/portos_agent/models/*.json` and `classifiers/report.json`).

## Using Anthropic credits

Anthropic credits pay for Claude API calls. They do not rent GPUs, so the LLM, wake-word and
detector training runs need GPU time from a cloud provider. What the credits can do is write the
varied, realistic sector text the templates lack:

```bash
pip install anthropic
```

```bash
python classifiers/claude_data.py plan
```

`plan` sends nothing: 260 Batch API requests to Claude Opus 5.5 (half price), about 10,400
examples, an estimated **$4 to $13**. Then sign in (`ant auth login`, or set `ANTHROPIC_API_KEY`) and:

```bash
python classifiers/claude_data.py submit --yes
```

```bash
python classifiers/claude_data.py collect <batch id>
```

```bash
python classifiers/train.py --extra classifiers/data/claude
```

The LLM dataset builder also picks up those alerts automatically. Before feeding Claude-written
text into the LLM fine-tune, check Anthropic's commercial terms on using outputs to train models.

## LLM fine-tune (GPU)

```bash
python llm/build_dataset.py
```

This writes 2,800 chat examples (alert triage, chart-query JSON, grounded answers, shift summaries, safety
refusals vs. look-alike questions) in the apps' exact prompt formats, with targets computed from
the facts. On a CUDA machine:

```bash
pip install -r llm/requirements.txt
```

```bash
python llm/train_lora.py
```

```bash
python llm/train_lora.py --merge llm/out/lora
```

Convert the merged model with llama.cpp (`convert_hf_to_gguf.py`, then `llama-quantize … Q4_K_M`),
name it `portos-qwen2.5-1.5b-q4_k_m.gguf`, and on the GenMachine run `ollama create portos-qwen -f llm/Modelfile`.
Score it with the suite: `python runner.py --backend device --realm 4 --llm-model portos-qwen --sample-pct 10`.
`train_lora.py` has not been run; the development PC has no GPU.

## Wake word (GPU)

`python wakeword/noise_plan.py` lists 40 sector environments to record (30 minutes each, 16 kHz mono)
into `wakeword/noise/<sector>/`. Then train with openWakeWord's training pipeline using
[hey_gen.yml](wakeword/hey_gen.yml): Piper synthesizes the positives, so no wake-word recordings are needed.
Its near-miss negatives differ from the test suite's, so the suite's 60 near-miss tests stay a fair check.

## Object detector (GPU, labeled photos)

`python detector/make_dataset.py` writes `data.yaml` (38 classes) and `capture_plan.csv`: 7,680 photos
across sector, class, lighting and distance, matching the suite's realm-2 grid. Once labeled, run
`python detector/train.py`, which exports an int8 OpenVINO model for the i3. [detect_cli.py](detector/detect_cli.py)
prints the JSON the suite expects, so `GENM_DETECT_CMD="python detector/detect_cli.py {img}"` scores it directly.
