# PEFT for BERT - A Comparative Study of Sequential Adapter (2019), LoRA (2021), and Hadamard Adapter (2023) on NLP task

### A Parameter-Efficient Fine-Tuning Benchmark using BERT on GLUE SST-2
*This project is an implementation of the [Parameter-Efficient Fine-Tuning in Large Models: A Survey of Methodologies](https://arxiv.org/abs/2410.19878) paper for research and educational purposes. Thanks yall*

---

## 1. Introduction

Large Language Models (LLMs) such as BERT, GPT, and LLaMA achieve outstanding performance but are extremely expensive to fine-tune. Updating all 110M parameters of BERT-base is inefficient and unrealistic for small hardware.

**Parameter-Efficient Fine-Tuning (PEFT)** solves this by training only 0.1%–5% of the parameters while freezing the backbone.  
This repository benchmarks **three PEFT techniques**:

- **Sequential Adapter (Houlsby / Pfeiffer)** – additive bottleneck modules  
- **LoRA (Low-Rank Adaptation)** – low-rank decomposition of weight updates  
- **Hadamard Adapter** – extremely lightweight element-wise scaling module  

All experiments are conducted on **SST-2 sentiment classification** (GLUE benchmark).

This project serves as a research-oriented, reproducible, and educational codebase for understanding PEFT.

---

## 2. Motivation

Full fine-tuning has major drawbacks:

- Requires updating 110M parameters  
- High GPU memory usage  
- Slow and expensive  
- Hard to deploy many task-specific models  

PEFT resolves these issues:

- Freeze pretrained weights  
- Inject lightweight trainable modules  
- Reduce trainable params by 95–99%  
- Maintain competitive accuracy  

This project evaluates PEFT methods fairly under a shared experimental setting.

---

## 3. PEFT Methods

### 3.1. Adapter Tuning (Houlsby / Pfeiffer)

Adapters insert a bottleneck module between Transformer layers:
Down-Projection → Non-Linearity → Up-Projection
- Trainable params: ~3–5%  
- Pros: stable, modular  
- Cons: slight inference overhead

### 3.2. LoRA (Low-Rank Adaptation)

LoRA decomposes weight updates:
ΔW = A × B where rank r ≪ hidden size
Applied typically to `query` and `value` projections.

- Trainable params: ~1%  
- Pros: very efficient, widely adopted  
- Cons: sensitive to rank selection

---

### 3.3. Hadamard Adapter

A lightweight PEFT module:
x' = x ⊙ w + b
Where ⊙ is element-wise multiplication.

- Trainable params: ~0.1%  
- Extremely small overhead  
- Fastest among all PEFT methods

---

## 4. Experimental Setup

### Base Model
**bert-base-uncased (110M parameters)**, **bert-large-uncased (340M parameters)**

### Dataset
**SST-2 (GLUE benchmark)**  
- Binary sentiment classification  
- 67k training samples  

### Tokenization
- max_length = 128  
- truncation = True  
- padding = max_length  

### Hardware
- GPU

---

## 5. Project Structure

├── app/

│ └── app.py

│

├── notebooks/

│ ├── 1_BERT+SequentialAdapter.ipynb

│ ├── 2_BERT+LoRA.ipynb

│ ├── 3_BERT+HadamardAdapter.ipynb

│ └── 4_evaluate_and_plot.ipynb

│

├── src/

│ ├── dataset.py

│ ├── trainer.py

│ ├── evaluator.py

│ ├── utils.py

│ └── peft_modules/

│     ├── hadamard_adapter.py

│     └── init.py

│

├── results/

│     ├── adapter/

│     ├── lora/

│     ├── hadamard/

│     └── comparisons/

│

├── requirements.txt

├── LICENSE

└── README.md

---

## 6. Training

Each PEFT method uses a separate notebook:

| Notebook | Method | Output |
|----------|---------|--------|
| `1_train_adapter.ipynb` | Adapter Tuning | `results/adapter/` |
| `2_train_lora.ipynb` | LoRA | `results/lora/` |
| `3_train_hadamard.ipynb` | Hadamard Adapter | `results/hadamard/` |

Utilities & PEFT modules are stored in `src/`.

---

## 7.Results 

### 7.1. Trainable Parameters

| Method | Trainable Params | Percent |
|--------|------------------|---------|
| Adapter | ~3.5M | ~3.2% |
| LoRA | ~1.2M | ~1.1% |
| Hadamard | ~120k | ~0.1% |

---

### 7.2. Validation Accuracy

| Method | Accuracy |
|--------|----------|
| Adapter | 0.9404 |
| LoRA | 0.917 |
| Hadamard | 0.7993 |

---

### 7.3. Interpretation

- Adapter tuning tends to perform best but has highest parameter count.  
- LoRA finds an efficient balance with very strong accuracy.  
- Hadamard Adapter is extremely parameter-efficient with minimal footprint.  
- PEFT methods enable fine-tuning with <5% of trainable parameters.

---

## 🧑‍💻 Author
Nguyễn Nhất Huy

AI Researcher & Engineer

📧 Email: huynhatnguyen1110@gmail.com

