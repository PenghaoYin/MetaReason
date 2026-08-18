# MetaReason

Official implementation of **MetaReason: Precise Interleaved Multimodal
Reasoning via Editing Meta Information for Solving Geometry Problems**.

<div align="center">

<p>
  <a href="https://arxiv.org/pdf/2608.15006" target="_blank"><img src="https://img.shields.io/badge/arXiv-2608.15006-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/pH202411/MetaConverter-Qwen3VL-8B-Instruct" target="_blank"><img src="https://img.shields.io/badge/🤗-MetaConverter-yellow" alt="MetaConverter Model"></a>
  <a href="https://huggingface.co/pH202411/MetaReason-RL" target="_blank"><img src="https://img.shields.io/badge/🤗-MetaReason--RL-yellow" alt="MetaReason-RL Model"></a>
  <a href="https://huggingface.co/datasets/pH202411/ExamGeo" target="_blank"><img src="https://img.shields.io/badge/🤗-ExamGeo-yellow" alt="ExamGeo Dataset"></a>
  <a href="https://huggingface.co/datasets/pH202411/TutorGeo" target="_blank"><img src="https://img.shields.io/badge/🤗-TutorGeo-yellow" alt="TutorGeo Dataset"></a>
</p>

</div>

MetaReason converts a geometry diagram into structured meta-information,
edits it with deterministic tools, renders the updated diagram, and continues
reasoning with the new visual state.

![MetaReason pipeline](assets/pipeline.png)

## Structure

```text
prompt/                     Prompts
utils/                      Geometry and multimodal utilities
eval/inference/             Inference pipeline
train/scripts/              SFT and RL launchers
train/sft/LLaMA-Factory/    SFT framework and configurations
train/rl/verl-tool/         RL framework, tools, and reward manager
eval/evaluation/            Answer evaluation
```

## Installation

Python 3.10 or newer is required for the repository-level code.

```bash
pip install -r requirements.txt
```

SFT and RL also require the dependencies documented by the vendored
LLaMA-Factory and verl/verl-tool frameworks.

## Inference

Deploy the MetaReasoner, reconstruction judge, and MetaConverter as
OpenAI-compatible services.

For single-sample inference, set `image_path` and `question` at the bottom of
`eval/inference/models/metareason.py`, then run:

```bash
python -m eval.inference.models.metareason
```

## Training

### Data preparation

Training data and model checkpoints are not included.

- Put SFT data under `train/sft/LLaMA-Factory/custom_data/data_sft/` and
  register it in `train/sft/LLaMA-Factory/custom_data/dataset_info.json`.
- Put RL data under `train/rl/verl-tool/data/data_rl/multimodal/`, or set
  `RL_TRAIN_DATA` and `RL_VAL_DATA` when launching training.

### Supervised fine-tuning

```bash
bash train/scripts/sft_img2meta.sh
bash train/scripts/sft_reasoning.sh
```

Set `BASE_MODEL_PATH` to override the default
`Qwen/Qwen3-VL-8B-Instruct`, and set `OUTPUT_ROOT` to change the checkpoint
directory.

### Reinforcement learning

Start an OpenAI-compatible reward-model service, then run:

```bash
SFT_MODEL_PATH=/path/to/sft-reasoner \
REWARD_MODEL_BASE_URL=http://127.0.0.1:23334/v1 \
RL_TRAIN_DATA=/path/to/TutorGeo_interleaved_6k_train.parquet \
RL_VAL_DATA=/path/to/TutorGeo_interleaved_val.parquet \
bash train/scripts/rl_reasoning.sh
```

## Evaluation

### Benchmark preparation

Download ExamGeo from Hugging Face:

```bash
pip install --upgrade huggingface_hub
hf download pH202411/ExamGeo \
  --repo-type dataset \
  --include "data.jsonl" \
  --include "images/**" \
  --local-dir eval/inference/benchmarks/ExamGeo
```

Run the command from the repository root. It creates
`eval/inference/benchmarks/ExamGeo/` with `data.jsonl` and `images/`.

### Benchmark inference

```bash
METAREASON_REASONING_BASE_URL=http://127.0.0.1:23350/v1 \
METAREASON_JUDGE_BASE_URL=http://127.0.0.1:23335/v1 \
METAREASON_CONVERTER_BASE_URL=http://127.0.0.1:23334/v1 \
MODEL_NAME=MetaReason-RL \
BENCHMARK_NAME=ExamGeo \
bash eval/inference/inference.sh
```

Supported benchmarks are `ExamGeo`, `GeoLaux_mini_en`, and `GeoQA_en`.
Existing results are skipped automatically.

### Answer evaluation

Evaluate ExamGeo answers with an OpenAI-compatible judge:

```bash
OPENAI_API_KEY=... \
bash eval/evaluation/eval_answer_api/evaluate_5.2.sh \
  eval/inference/outputs/ExamGeo/MetaReason-RL
```

Rule-based evaluators for GeoQA and GeoLaux are available under
`eval/evaluation/eval_answer_rule/`.

## License

MetaReason is released under the [MIT License](LICENSE). Vendored third-party
components retain their original licenses.
