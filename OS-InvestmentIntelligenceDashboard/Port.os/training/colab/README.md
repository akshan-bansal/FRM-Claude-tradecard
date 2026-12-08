# GPU runbooks (free tiers)

Three notebooks for the models that need a GPU. They run on Google Colab's free tier (pick *Runtime >
Change runtime type > T4 GPU*) or on Kaggle notebooks with a GPU enabled. No paid service is needed.
Free tiers can disconnect and do not guarantee a GPU, so each notebook saves its result at the end.

| Notebook | Upload | Ready to run? | You get back |
|---|---|---|---|
| [portos_llm_lora.ipynb](portos_llm_lora.ipynb) | `portos-llm.zip` (about 40 KB) | **Yes** | `portos-qwen2.5-1.5b-q4_k_m.gguf` for Ollama |
| [portos_wakeword.ipynb](portos_wakeword.ipynb) | `portos-wakeword.zip` | **Yes**, on generic noise only | `hey_gen.onnx` |
| [portos_detector.ipynb](portos_detector.ipynb) | `portos-detector.zip --with-dataset` | **Smoke run only**: no labeled photos yet | `best.pt` and an int8 OpenVINO model |

Make the zips on the PC:

```bash
python training/colab/pack.py llm
```

```bash
python training/colab/pack.py wakeword
```

```bash
python training/colab/pack.py detector --with-dataset
```

They land in `training/colab/out/` (ignored by git). Each zip holds only that kit's code and data, with the
same paths as the repository, so the notebook commands match the README commands.

## What each notebook downloads

These come from public sources inside the notebook, on the cloud machine, not on the PC:

- **LLM:** Qwen2.5-1.5B-Instruct (and 0.5B for the smoke run) from Hugging Face, about 3 GB; llama.cpp from GitHub.
- **Wake word:** openWakeWord and piper-sample-generator from GitHub, a Piper generator model, MIT room impulse
  responses, one AudioSet shard (about 1 GB), and openWakeWord's precomputed negative features from Hugging
  Face (several GB: check the sizes on the dataset pages first).
- **Detector:** Ultralytics and OpenVINO from PyPI, YOLO11n weights (about 5 MB), and the 8-image coco8 sample.

## What was checked, and what was not

Checked on the development PC's CPU (`python -m pytest -q tests/` in `training/`, 18 tests):

- the LLM dataset builds from the zip alone, every conversation keeps a trainable reply, and the
  assistant-only masking and padding are right (a stand-in tokenizer; real Qwen tokenizer not downloaded)
- `prepare_config.py` keeps only noise folders that hold recordings and makes every path absolute
- `check_dataset.py` accepts good YOLO labels, reports bad ones, and counts capture-plan coverage
- `detector/train.py` really trains (Ultralytics 8.4, CPU, synthetic two-class images), and
  `detect_cli.py` prints the JSON the test suite reads
- each notebook is valid, its Python cells parse, and every script it calls ships in its zip

Not checked, because it needs a GPU or packages and downloads the PC does not have: the LoRA training and
merge (transformers and peft are not installed), the GGUF conversion, openWakeWord clip generation and
training, the OpenVINO export, and every download URL in the notebooks. Treat the first run of each as the test.

## After training

Each notebook ends with the commands to install its result on the GenMachine and score it with the test
suite in device mode. The suite's own cases were never used for training, so those scores are the honest ones.
