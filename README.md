# Fine-Tuning Gemma 3 1B for Legal Reasoning

This project explores parameter-efficient fine-tuning of **Gemma 3 1B Instruct** on the **CASEHOLD** legal reasoning benchmark from the LexGLUE suite. The objective was to adapt a compact language model to perform multiple-choice legal reasoning by selecting the correct legal holding from five candidate options.

Using **QLoRA-based 4-bit quantization**, the model was fine-tuned on **5,625 training examples** while maintaining a low memory footprint suitable for consumer-grade GPUs and Google Colab environments.

## Results

| Model                    | Accuracy |
| ------------------------ | -------- |
| Base Gemma 3 1B Instruct | 18.0%    |
| Fine-Tuned Model         | 27.0%    |

**Relative Improvement:** +50%

The fine-tuned model demonstrated a substantial improvement in legal reasoning performance while requiring only a small number of trainable parameters through LoRA adapters.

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

Training set size:

```text
5,625 examples
```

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
| Training Examples     | 5,625               |

Additional optimizations:

* Gradient checkpointing
* QLoRA
* 8-bit optimizer states
* Mixed precision training

---

## Evaluation

Evaluation was performed by examining the logits corresponding to the candidate answer tokens:

```text
A
B
C
D
E
```

For each example:

1. The model generated logits at the answer position.
2. Logits corresponding to the five answer tokens were extracted.
3. The highest-scoring option was selected.
4. Accuracy was computed against ground-truth labels.

This evaluation procedure directly measures multiple-choice reasoning performance.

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
* Achieved a 50% relative accuracy improvement using parameter-efficient fine-tuning.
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
