## Overview

NLP2API is a seq2seq NLP pipeline that teaches a language model to convert natural language scheduling commands into executable JSON payloads for a Calendar API.

```
"Schedule a meeting with Alice tomorrow at 3pm"
                        ↓
{
  "action": "insert",
  "title": "Meeting",
  "attendees": ["Alice"],
  "start_time": "15:00",
  "duration_minutes": 60,
  "day": "tomorrow"
}
```

---

## Pipeline

```
Dataset Generation → Tokenization → T5 Fine-tuning (LoRA) → Inference → Mock API Execution
```

---

## Features

- **Synthetic Dataset Generator** — generates 600 (NL command, JSON API call) pairs across 6 action types with randomized templates
- **T5-Small + LoRA Fine-tuning** — parameter-efficient fine-tuning using PEFT, targeting `q` and `v` attention modules
- **6 Supported API Actions** — `insert`, `delete`, `update`, `reminder`, `query`, `add_attendee`
- **Beam Search Inference** — 4-beam decoding with JSON salvage logic for partial outputs
- **Mock Calendar API Executor** — pretty-prints the executed API action from model output
- **Kaggle-native** — paths and environment configured for Kaggle GPU notebooks

---

## Supported Commands

| Action | Example Command |
|--------|----------------|
| `insert` | *"Schedule a standup with Alice and Bob tomorrow at 10am"* |
| `delete` | *"Cancel my review tomorrow at 9am"* |
| `update` | *"Move my sync from 2pm to 4pm on next Friday"* |
| `reminder` | *"Remind me to email Bob at 6pm today"* |
| `query` | *"What meetings do I have tomorrow?"* |
| `add_attendee` | *"Add Karen to my kickoff next Monday at 10am"* |

---

## Project Structure

```
nlp2api-calls.ipynb
│
├── generate_dataset.py     # Synthetic dataset generator (600 JSONL examples)
├── train.py                # T5-small + LoRA fine-tuning pipeline
└── inference.py            # Model loading, inference, and mock API execution
```

---

## Model & Training Config

| Parameter | Value |
|-----------|-------|
| Base Model | `t5-small` |
| Fine-tuning Method | LoRA (PEFT) |
| LoRA Rank (`r`) | 16 |
| LoRA Alpha | 32 |
| LoRA Target Modules | `q`, `v` |
| LoRA Dropout | 0.05 |
| Max Input Length | 256 tokens |
| Max Target Length | 256 tokens |
| Batch Size | 8 |
| Gradient Accumulation | 4 steps |
| Epochs | 50 |
| Learning Rate | 3e-4 |
| Warmup Ratio | 0.1 |
| Early Stopping Patience | 10 epochs |
| Precision | fp16 (if GPU available) |

---

## Dataset

The dataset is synthetically generated using randomized templates across 6 action categories with the following distribution:

| Action | Weight |
|--------|--------|
| `insert` (schedule meeting) | 35% |
| `set_reminder` | 20% |
| `delete` | 15% |
| `update` | 15% |
| `query` | 10% |
| `add_attendee` | 5% |

Each example is stored as a JSONL line:
```json
{
  "input_text": "translate English to Calendar API: Schedule a sync with Bob tomorrow at 2pm",
  "target_text": "{\"action\":\"insert\",\"title\":\"Sync\",\"attendees\":[\"Bob\"],\"start_time\":\"14:00\",\"duration_minutes\":60,\"day\":\"tomorrow\"}"
}
```

---

## Setup & Usage (Kaggle)

### 1. Install Dependencies

```bash
pip install -q \
    "torch>=2.0.0" \
    "transformers>=4.40.0" \
    "peft>=0.10.0" \
    "datasets>=2.18.0" \
    "accelerate>=0.28.0" \
    "sentencepiece>=0.2.0" \
    "protobuf>=3.20.0" \
    "scipy>=1.11.0" \
    "scikit-learn>=1.3.0" \
    "tqdm>=4.66.0"
```

### 2. Generate Dataset

```python
# Generates 600 examples → /kaggle/working/dataset.jsonl
main()
```

### 3. Train the Model

```python
# Fine-tunes T5-small with LoRA → saves adapter to /kaggle/working/lora-adapter
main()
```

### 4. Run Inference

```python
run_inference("Schedule a sync with Alice, Bob, and Carol tomorrow at 10am")
```

**Output:**
```
============================================================
  📅  CALENDAR API CALL EXECUTED
============================================================
  ✅  ACTION   : Create Event
  📌  Title    : Sync
  📅  Day      : tomorrow
  ⏰  Time     : 10:00
  ⏱  Duration : 60 min
  👥  Attendees: Alice, Bob, Carol
============================================================
```

---

## Inference Examples

```python
run_inference("Schedule a meeting with Alice next Wednesday at 3pm")
run_inference("Cancel my standup tomorrow at 9am")
run_inference("Remind me to email Bob at 6pm today")
run_inference("Move my review from 2pm to 4pm on next Friday")
run_inference("Add Karen to my kickoff next Monday at 10am")
run_inference("What meetings do I have tomorrow?")
```

---

## Key Implementation Details

- **T5 Prefix** — all inputs are prefixed with `"translate English to Calendar API: "` to align with T5's seq2seq task framing
- **Label Masking** — padding tokens are replaced with `-100` so they are ignored during loss computation
- **JSON Salvage Logic** — inference includes fallback parsing to recover partial or malformed JSON outputs from the model
- **LoRA Adapter Only** — only the LoRA adapter weights are saved, keeping the checkpoint lightweight

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Model | T5-small (Google) |
| Fine-tuning | PEFT / LoRA |
| Training Framework | HuggingFace Transformers, Seq2SeqTrainer |
| Dataset | HuggingFace Datasets |
| Decoding | Beam Search (4 beams) |
| Platform | Kaggle (GPU) |
| Language | Python 3 |

---

## Limitations

- Integer-mapped times only (no timezone support)
- Trained on synthetic data — real-world commands may have varied phrasing
- T5-small is compact; larger variants (`t5-base`, `t5-large`) would improve accuracy on complex multi-attendee inputs
- No conflict detection in the mock API

---

## Planned Improvements

- Evaluate with exact-match and BLEU metrics
- Add support for recurring events
- Expand to Google Calendar / Outlook API integration
- Explore larger T5 variants or Flan-T5
- Add real-world command dataset for fine-tuning

---

## Author

**Siddharth Morwal**
[GitHub](https://github.com/Siddharth-Morwal)

---

## License

This project is open source and available under the [MIT License](LICENSE).
