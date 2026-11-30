# Fine-Tuning Gemma 3 1B for Legal Reasoning

This project explores parameter-efficient fine-tuning of **Gemma 3 1B Instruct** on the **CASEHOLD** legal reasoning benchmark from the LexGLUE suite. The objective was to adapt a compact language model to perform multiple-choice legal reasoning by selecting the correct legal holding from five candidate options.

Using **QLoRA-based 4-bit quantization**, the model was fine-tuned on the full **45,000-example** CaseHOLD training set (5,625 optimizer steps × effective batch 8) while maintaining a low memory footprint suitable for consumer-grade GPUs and Google Colab environments.

## Results

Full CaseHOLD test split (3,600 examples), 5-way multiple choice (chance = 20%):

| Model                                      | Accuracy | 95% CI        |
| ------------------------------------------ | -------- | ------------- |
| Base Gemma 3 1B Instruct (training prompt) | 35.7%    | 34.1 – 37.3%  |
| Base Gemma 3 1B Instruct (chat template)   | 36.8%    | 35.3 – 38.4%  |
| **Fine-Tuned (QLoRA, checkpoint-5625)**    | **77.6%**| 76.2 – 78.9%  |

**Improvement over the strongest base-model setting (chat template):**

* **2.1× accuracy** (+111% relative; 2.2× vs. the base model on the same training prompt)
* +40.8 percentage points absolute
* 64.5% of the base model's errors eliminated
* McNemar p < 1e-300

> **Correction:** an earlier version of this README reported 18.0% → 27.0%. Those numbers came from a
> buggy evaluation that read the logits one position too late and scored the wrong answer tokens
> (`"A"` instead of the trained `" A"`), so both figures were essentially chance-level noise.
> See [Evaluation](#evaluation) for the corrected methodology. Reproduce with `python evaluate.py`;
> raw per-example scores are in `results/`.

---

## Dataset

**CASEHOLD** is a legal reasoning benchmark from the LexGLUE benchmark suite.

Each example contains:

* A legal case context
* Five candidate holdings
* One correct answer

The task is framed as a multiple-choice classification problem.

Dataset:

```python
load_dataset("lex_glue", "case_hold")
```

Split sizes: 45,000 train / 3,900 validation / 3,600 test.

---

## Approach

### Prompt Engineering

Each example was transformed into an instruction-following format compatible with Gemma 3 Instruct:

```text
Answer the legal reasoning question given below with correct option.

A: ...
B: ...
C: ...
D: ...
E: ...

Answer:
```

The target output consisted of a single letter:

```text
A
B
C
D
E
```

Only the answer token contributed to the training loss, while the prompt portion was masked using label values of `-100`.

---

### Quantization

To enable efficient training, the base model was loaded using **4-bit NF4 quantization** through BitsAndBytes.

Configuration:

* 4-bit quantization
* NF4 quantization scheme
* Double quantization enabled
* bfloat16 compute dtype

This reduced model memory requirements by approximately **75% compared to FP16 weights**, allowing fine-tuning on limited GPU resources.

---

### Parameter-Efficient Fine-Tuning (QLoRA)

The project used LoRA adapters applied to attention projection layers:

```text
q_proj
k_proj
v_proj
o_proj
```

Configuration:

| Parameter | Value |
| --------- | ----- |
| Rank (r)  | 16    |
| Alpha     | 8     |
| Dropout   | 0.05  |
| Bias      | None  |

Only adapter parameters were updated during training while the quantized base model remained frozen.

---

## Training Configuration

| Parameter             | Value               |
| --------------------- | ------------------- |
| Base Model            | Gemma 3 1B Instruct |
| Epochs                | 1                   |
| Learning Rate         | 2e-4                |
| Batch Size            | 1                   |
| Gradient Accumulation | 8                   |
| Optimizer             | Paged AdamW 8-bit   |
| Scheduler             | Cosine              |
| Precision             | FP16                |
| Quantization          | 4-bit NF4           |
| Training Examples     | 45,000 (5,625 steps)|

Additional optimizations:

* Gradient checkpointing
* QLoRA
* 8-bit optimizer states
* Mixed precision training

---

## Evaluation

`evaluate.py` scores each test question by comparing the model's next-token logits for the five
answer letters and taking the highest. Key details:

1. **Correct position:** logits at position *t* predict token *t+1*, so the letter is scored from the
   logits at the **last prompt token** (`Answer:`). The original notebook used the answer token's own
   position, i.e. the prediction for the token *after* the answer.
2. **Correct candidate tokens:** with the training prompt, the supervised target is `" A"`…`" E"`
   (with a leading space, Gemma token ids 562, 603, …), not `"A"`…`"E"`. In chat format, the first
   token of the model turn is the bare letter.
3. **Fair baseline:** the instruct base model is evaluated both on the raw training prompt and in its
   native chat template; the better of the two is used for comparison.
4. **Full test set with uncertainty:** all 3,600 test examples, Wilson 95% intervals, and an exact
   paired McNemar test between base and fine-tuned.

The reported run used bf16 on a single A10G (Hugging Face Jobs, ~6 min). The adapter is applied to
the unquantized base model at eval time (training used a 4-bit base). `unsloth/gemma-3-1b-it`, an
ungated mirror of the same weights, was used as the base; pass `--base google/gemma-3-1b-it` if your
account has accepted the Gemma license.

```bash
python evaluate.py                 # full test split -> results/summary.json
python evaluate.py --limit 200     # quick check
```

---

## Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* PEFT
* BitsAndBytes
* QLoRA
* Google Colab

---

## Key Takeaways

* Demonstrated successful domain adaptation of a compact language model for legal reasoning tasks.
* Raised CaseHOLD test accuracy from 36.8% to 77.6% using parameter-efficient fine-tuning.
* Showed that QLoRA enables practical experimentation with billion-parameter models on limited hardware.
* Built a complete training and evaluation pipeline using the Hugging Face ecosystem.

---

## Future Work

* Hyperparameter optimization
* Multi-epoch training
* Instruction-tuning variations
* Evaluation on additional legal reasoning benchmarks
* Comparison against larger Gemma variants and other open-weight models
* Experimentation with retrieval-augmented legal reasoning pipelines
