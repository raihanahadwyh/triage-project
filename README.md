# Llama-3.1-8B-triage-RaiYin: Customer-Message Triage

A fine-tuned Llama 3.1 8B Instruct that reads a customer message and returns a structured triage record.
Fine-tuned using QLoRA with Unsloth Studio. See [why we chose it](#method-and-justification).

**Built with Llama.**

**Model:** [rai-adwyh209/Llama-3.1-8B-triage-RaiYin on Hugging Face](https://huggingface.co/rai-adwyh209/Llama-3.1-8B-triage-RaiYin) · **Leaderboard model number:** 4 · **Code:** [raihanahadwyh/triage-project](https://github.com/raihanahadwyh/triage-project)

## Contents
- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license)

## Overview
An online shop in Malaysia receives customer messages in English, Malay and a mix of both. Someone has to decide what each message is about, how soon a person should look at it, and whether a person must answer or the bot is enough. This model makes that decision as a JSON record. Compared with the untuned base model, the fine-tune raises the overall score from 46% to 78% and `needs_human` recall from 36% to 84%, because it learned the labelling rules in [`data/LABELING_GUIDE.md`](data/LABELING_GUIDE.md).

**Input**
```
My parcel never arrived and I was charged twice.
```

**Output**
```json
{"category": "delivery", "urgency": "medium", "needs_human": false}
```

| Field | Values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

## Results
Measured on 180 held-out examples (`data/eval_v1.jsonl`) that were not used in training, with `scripts/auto_eval.py` and the same system prompt for both models.

| Model | Overall | Category | Urgency | Recall | JSON only | Hard cases |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (untuned) | 46% | 83% | 77% | 36% | 99% | 55% |
| **Llama-3.1-8B-triage-RaiYin** | **78%** | **97%** | **91%** | **84%** | **100%** | **76%** |

![Base model against fine-tuned model](assets/comparison.png)

## Quick start
Use the system prompt in [`data/system_prompt.txt`](data/system_prompt.txt) and temperature 0. The repository holds a LoRA adapter, so the base model `unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit` is downloaded with it.

### Download
```bash
pip install -U huggingface_hub
hf download rai-adwyh209/Llama-3.1-8B-triage-RaiYin --local-dir model
```

### Option 1: Python with Unsloth
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained("model", max_seq_length=2048, load_in_4bit=True)
FastLanguageModel.for_inference(model)

messages = [
    {"role": "system", "content": open("data/system_prompt.txt", encoding="utf-8").read()},
    {"role": "user", "content": "My parcel never arrived and I was charged twice."},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(input_ids=inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
```

### Option 2: Python with Transformers and PEFT
```python
import json
import torch
from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM

repo = "rai-adwyh209/Llama-3.1-8B-triage-RaiYin"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoPeftModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": open("data/system_prompt.txt", encoding="utf-8").read()},
    {"role": "user", "content": "Parcel saya dah 3 hari tak bergerak kat hub. Boleh tolong check?"},
]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)
output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
reply = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(json.loads(reply))
```

**Recommended check after the model replies:** if `urgency` is `high`, set `needs_human` to `true`, and if `urgency` is `low`, set it to `false`.

### Requirements
| Option | Hardware | Packages |
|---|---|---|
| Unsloth | NVIDIA GPU, 16 GiB VRAM (tested on an RTX 5080) | `unsloth` |
| Transformers and PEFT | NVIDIA GPU (the base model is 4-bit) | `transformers`, `peft`, `bitsandbytes`, `torch` |

## Dataset

| Split | File | Examples | Source | Languages |
|---|---|---|---|---|
| Train | `data/train_chat_highest_v5_clean.jsonl` | 490 | Class dataset plus rows written for this project, some with an AI assistant | English, Malay, mixed |
| Evaluation | `data/eval_v1.jsonl` | 180 | Kept separate from the training file | English, Malay, mixed |

The original class dataset is `data/train_raw.jsonl` (157 rows).

**Format** (one JSON object per line, in chat format):
```json
{"messages": [
  {"role": "system", "content": "<system prompt>"},
  {"role": "user", "content": "My parcel never arrived and I was charged twice."},
  {"role": "assistant", "content": "{\"category\": \"delivery\", \"urgency\": \"medium\", \"needs_human\": false}"}
]}
```

- **Collection and labelling:** the class dataset (`train_raw.jsonl`) was provided by the course. Further rows were written to fit the labelling guide, in batches of 50, with an AI assistant (Claude). They target category boundaries, urgency triggers, repeated contact, overdue refunds, two-issue messages, sarcasm, messages that give orders, and Malay. The messages are not real customer messages; names, addresses and order numbers are made up.
- **Cleaning:** `scripts/clean_dataset.py` and `scripts/clean_train_raw.py` normalise whitespace, label spelling and Boolean values, then check for invalid labels, duplicate ids and duplicate messages, and for the hard rule that `high` urgency requires `needs_human=true` and `low` requires `false`. Every change is logged.
- **Labelling rules:** [`data/LABELING_GUIDE.md`](data/LABELING_GUIDE.md)
- **Data licence:** `train_raw.jsonl` is class data from this course.

## Training

### Method and justification
**Chosen method:** QLoRA (a 4-bit quantised base model with a LoRA adapter), supervised fine-tuning.

| Option considered | For | Against | Chosen? |
|---|---|---|---|
| Full fine-tuning | Updates every weight | Needs far more GPU memory than 16 GiB for an 8B model, and a high risk of overfitting on about 500 rows | No |
| LoRA on a 16-bit base | Small adapter | The 16-bit base model alone is about 16 GB, too large for a 16 GiB card once training memory is added | No |
| **QLoRA (4-bit base + LoRA)** | The 4-bit base fits in 16 GiB, and the small adapter lowers the risk of overfitting | A small loss of precision from quantisation | **Yes** |

**Why this method:** the task is a fixed output format (a JSON record with three labels), the data is a few hundred labelled rows, the hardware is a single 16 GiB GPU, and training time was limited. QLoRA fits all four.

**Base model and why:** Llama 3.1 8B Instruct already follows chat instructions and can answer in a requested format, so training only has to teach it the labelling rules. It is small enough to train in 4-bit on one consumer GPU.

**Evidence:** the fine-tuned model improves on the untuned base model on every score (see [Results](#results)), most clearly on recall (36% to 84%) and overall (46% to 78%). With more GPU memory or much more data, a 16-bit LoRA or a larger base model would be worth testing.

### Settings

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit` |
| Method | QLoRA |
| Quantisation during training | 4-bit |
| Tool | Unsloth Studio |
| Epochs | 3 |
| Learning rate | 2e-4 |
| Batch size | 2 per device × 4 gradient accumulation steps = 8 |
| Adapter settings | LoRA rank 16, alpha 16 |
| Max sequence length | 2,048 tokens |
| Hardware | NVIDIA GeForce RTX 5080, 16 GiB VRAM |

### Training curves
| Training loss | Evaluation loss |
|---|---|
| ![Training loss](assets/train_loss.png) | ![Evaluation loss](assets/eval_loss.png) |

### Reproduce
```bash
git clone https://github.com/raihanahadwyh/triage-project.git
cd triage-project
pip install -r requirements.txt
python scripts/clean_train_raw.py --input data/train_raw.jsonl
```
Then train in Unsloth Studio with `data/train_chat_highest_v5_clean.jsonl` as the training file, `data/eval_v1.jsonl` as the evaluation file, the system prompt in `data/system_prompt.txt` and the settings in the table above.

## Evaluation
Run `scripts/auto_eval.py` on `data/eval_v1.jsonl` for the base model and for the fine-tuned model, with the same system prompt. The reports and predictions are in [`results/`](results/).

## Repository structure
```
.
├── README.md
├── LICENSE
├── requirements.txt
├── assets/       graphs and images
├── config/       training settings
├── data/         datasets, system prompt and labelling guide
├── scripts/      data cleaning, training, evaluation
└── results/      predictions and reports
```

## Limitations
- **Small data.** It was trained on a few hundred rows, so it can be wrong on wording it has not seen. Scores on a small test set can change by several points between runs.
- **Hard cases are weaker** (76%, the lowest score): two issues in one message, sarcasm, messages that give orders, and mixed Malay and English. The model can still be fooled by a message that tells it how to label itself.
- **Urgency is the riskiest label.** If the model rates a safety hazard, fraud or a legal threat as `medium`, a person may see it late.
- Many training rows were written with an AI assistant, so they are cleaner and more regular than real customer messages.
- The labels follow one labelling guide for a Malaysian online shop. They may not fit other shops, countries or languages.
- Not for decisions without human review. It is built for triage, not for deciding refunds or accusing a customer of fraud.

## License
- Code: MIT, see [`LICENSE`](LICENSE).
- Model: built on Llama 3.1 8B Instruct and subject to its licence. **Built with Llama**, under the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE), including its rules on naming shared models. The licence and notice files are in the Hugging Face repository. Use must follow the [Acceptable Use Policy](https://llama.meta.com/llama3_1/use-policy).
- Data: `train_raw.jsonl` is class data from this course.

## Citation
```bibtex
@misc{llama31_8b_triage_raiyin,
  author = {Raihanah Adawiyah and Nurin Qistina},
  title  = {Llama-3.1-8B-triage-RaiYin: Customer-Message Triage},
  year   = {2026},
  url    = {https://github.com/raihanahadwyh/triage-project}
}
```

## Acknowledgements
Unsloth · Meta (Llama 3.1) · Claude (Anthropic), used to help write part of the training data and documentation

## Authors
Raihanah Adawiyah ([@raihanahadwyh](https://github.com/raihanahadwyh)) and Nurin Qistina
