# SeqNABP-MS

**Multiscale Sequence Modeling and Confidence-Aware Classification of Nucleic Acid-Binding Proteins**

SeqNABP-MS is a sequence-based deep learning framework for identifying nucleic acid-binding proteins (NABPs) and resolving their binding specificities across four functional classes:
* **non-NABP**: Non-nucleic acid-binding proteins
* **RBP**: RNA-binding proteins
* **DSB**: Double-stranded DNA-binding proteins
* **SSB**: Single-stranded DNA-binding proteins

---

## Model Overview

<p align="center">
  <img src="SeqNABP-MS.png">
</p>

* **PLM Residue Representations**: Extracts per-residue embeddings from ESM-2 (`esm2_t36_3B_UR50D`, Layer 36).
* **Hybrid Sequence Encoder**: Combines multiscale residual dilated convolutions, selective state-space modeling (Mamba), and multi-head self-attention via adaptive gated fusion.
* **Attentive Statistical Pooling**: Aggregates residue features using attention-weighted mean, standard deviation, global mean, and global max.
* **Unified Multi-Task & Pathway Fusion**: Jointly optimizes direct four-class logits and hierarchical conditional pathways (`NABP -> DBP/RBP -> SSB/DSB`), followed by validation-fitted post-hoc temperature scaling for calibrated selective prediction.

---

## Repository Structure

```text
seqnabp/
├── config.json                     # Relative paths and model/training hyperparameters
├── requirements.txt                # Tested Python package dependencies
├── data/
│   └── proteins_example.csv        # Tested 160-protein balanced example (40 per class)
└── src/
    ├── utils.py                    # Configuration, seeding, and label definitions
    ├── embeddings.py               # ESM-2 residue embedding extraction (.safetensors)
    ├── data_utils.py               # PyTorch Dataset and variable-length padding collate
    ├── model.py                    # SeqNABP-MS network architecture
    ├── train.py                    # Multi-task training loop and probability fusion
    ├── evaluate.py                 # Binary and four-class evaluation metrics
    ├── cv.py                       # 5-fold cluster-grouped stratified cross-validation
    └── run_exact_calibration.py    # Post-hoc temperature scaling and risk-coverage evaluation
```

---

## Installation & Tested Environment

### Verified Software Versions
All experiments and scripts were verified on Linux with an NVIDIA Tesla V100-PCIE GPU (32 GB) using the following exact package versions:
* **Python**: `3.12.11`
* **PyTorch**: `2.5.1` (`CUDA 12.4`)
* **mamba-ssm**: `2.2.4` *(runs directly via its built-in PyTorch selective-scan fallback; compiling `causal-conv1d` separately is not required)*
* **scikit-learn**: `1.7.2`
* **safetensors**: `0.8.0`
* **numpy**: `2.3.1`
* **pandas**: `2.3.2`
* **fair-esm**: `2.0.0`

### Step-by-Step Setup
1. **Create and activate a Conda environment:**
   ```bash
   conda create -n seqnabp python=3.12.11 -y
   conda activate seqnabp
   ```

2. **Install PyTorch 2.5.1 with CUDA 12.4 support:**
   ```bash
   pip install torch==2.5.1 torchvision torchaudio --index-url https://pytorch.org
   ```

3. **Install remaining dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `mamba-ssm` requires a CUDA-capable NVIDIA GPU (`sm_70` or newer) to execute the selective state-space operator; CPU-only execution is not supported.)*

---

## Hardware & Memory Requirements

* **Full Benchmark Dataset (23,084 proteins, `float32` per-residue embeddings):**
  * **System RAM:** ~95–120 GiB peak RAM during embedding extraction and accumulation before `.safetensors` serialization.
  * **GPU VRAM:** >= 16 GB (32 GB Tesla V100 used in this study).
* **Included 160-Protein Example (`data/proteins_example.csv`):**
  * **System RAM:** < 1 GiB.
  * **GPU VRAM:** >= 8 GB.

---

## Usage

### 1. Prepare Pretrained ESM-2 Weight Files
Download the official ESM-2 3B checkpoint and its companion contact-regression weights from the [Meta FAIR ESM repository](https://github.com) into `data/`:

| File Path | Purpose |
| :--- | :--- |
| `data/esm2_t36_3B_UR50D.pt` | Pretrained ESM-2 3B model weights |
| `data/esm2_t36_3B_UR50D-contact-regression.pt` | Companion contact-regression weights required by `fair-esm` |

```bash
mkdir -p data
wget -P data https://fbaipublicfiles.com
wget -P data https://fbaipublicfiles.com
```

### 2. Prepare Input CSV (`data/proteins.csv`)
A ready-to-run 160-protein balanced example (`40` sequences per class, unique `protein_id`s, and CD-HIT `cluster_id`s) is provided at `data/proteins_example.csv` (set `"data_csv": "data/proteins_example.csv"` in `config.json` for a quick test run, or place the full dataset at `data/proteins.csv`).

Required columns:
* `protein_id`: Unique sequence identifier
* `sequence`: Amino acid sequence (40–1,500 aa)
* `label`: Exact class label (`nonNABP`, `RBP`, `DSB`, or `SSB`)
* `cluster_id`: Homology cluster identifier (e.g., CD-HIT at 40% sequence identity)

### 3. Extract ESM-2 Residue Embeddings
Generate per-residue embeddings in `.safetensors` format alongside the metadata sidecar JSON:
```bash
python -m src.embeddings --config config.json
```

### 4. Run 5-Fold Cluster-Grouped Cross-Validation
Train and evaluate SeqNABP-MS across all five homology-contr
```bash
python -m src.cv --config config.json
```
This saves model checkpoints (`fold_1.pt`–`fold_5.pt`), fold-wise metrics (`fold_metrics.

### 5. Run Post-Hoc Temperature Scaling & Selective Prediction
To fit per-fold temperature parameters (T1–T5) on each fold's internal validation split and evaluate calibrated probabilities
```bash
python -m src.run_exact_calibration --config config.json
```

---

## Citation

If you use SeqNABP-MS in your research, please cite:

```bibtex
Citation to be added once available.
```
