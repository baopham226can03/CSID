# Content-Style Invariant Detector (CSID)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Enhancing Fake News Detection Resilience Against Style Attacks**

Official implementation of CSID from the paper accepted at ICCIES 2026.

---

## 🎯 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python main.py --dataset_name politifact --n_epochs 5 --batch_size 4

# Evaluate
python evaluate.py --dataset politifact --model_path checkpoints/politifact_iter0.m
```

---

## 📁 Project Structure

```
CSID/
├── models/              # Model implementation
│   ├── csid_model.py   # CSID architecture
│   ├── dataset.py      # Dataset classes
│   ├── losses.py       # Contrastive loss (CRS)
│   ├── trainer.py      # Training pipeline
│   └── utils.py        # Utilities
├── src/                 # Legacy implementations
├── utils/               # Data utilities
├── data/                # Data directory
├── scripts/             # 🔧 Utility scripts
├── main.py             # 🚀 Training entry point
├── evaluate.py         # 📊 Evaluation script
└── README.md           # This file
```

---

## 🚀 Key Features

- ✅ **Semantic Anchoring**: Multi-view supervision across style variants
- ✅ **CRS Loss**: Contrastive Representation Stabilization with hard negative mining
- ✅ **Content-Style Disentanglement**: Independent prediction heads
- ✅ **Robust to LLM Attacks**: <1% accuracy drop on GossipCop restyle test

---

## 📊 Performance

| Dataset | Accuracy | Restyle Acc | Drop |
|---------|----------|-------------|------|
| PolitiFact | 88.89% | 80.56% | 8.33% |
| **GossipCop** | **76.80%** | **76.15%** | **0.65%** ⭐ |
| LUN | 92.93% | 86.80% | 6.13% |

---

## 💻 Usage

### Training

```bash
# Basic
python main.py --dataset_name politifact

# Custom
python main.py --dataset_name gossipcop --batch_size 8 --n_epochs 10 --iters 3
```

### Evaluation

```bash
# Standard test
python evaluate.py --dataset politifact --model_path checkpoints/politifact_iter0.m

# Restyle test
python evaluate.py --dataset politifact --model_path checkpoints/politifact_iter0.m --test_restyle
```

### As Library

```python
from models import RobertaClassifierCSI, train_model
from transformers import RobertaTokenizer

tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
model = RobertaClassifierCSI(n_classes=4)

train_model(tokenizer, max_len=512, n_epochs=5, 
            batch_size=4, datasetname='politifact', iter=0)
```

---

## 🛠️ Requirements

- Python 3.8+
- PyTorch 1.10+
- Transformers 4.44.2
- See [requirements.txt](requirements.txt)

**Installation:**
```bash
pip install -r requirements.txt
```

---

## 📂 Data

Data files not included. See [docs/DATA_NOTE.md](docs/DATA_NOTE.md) for:
- Download sources (FakeNewsNet, LUN)
- Required formats
- Preparation guide

---

## 🔬 Architecture

```
Input Text → RoBERTa Encoder → [CLS] Token
                                   ↓
           ┌───────────────────────┼───────────────────────┐
           ↓                       ↓                       ↓
    Projection Head         Veracity Head          Attribute Head
           ↓                       ↓                       ↓
   Contrastive Loss        Fake/Real (Binary)      Content Features
```

**Key Components:**
1. **Semantic Encoding**: RoBERTa-base (125M params)
2. **Multi-View Supervision**: Original + 2 style variants
3. **CRS Module**: Hard negative mining in contrastive space
4. **Dual Classification**: Veracity + content attributes

---

## 📝 Citation

```bibtex
@inproceedings{nguyen2026csid,
  title={Enhancing Fake News Detection Resilience Against Style Attacks: 
         The Content-Style Invariant Detector},
  author={Nguyen, Hong Vu and Pham, Ngoc Bao and others},
  booktitle={Proceedings of ICCIES 2026},
  year={2026},
  publisher={Springer CCIS}
}
```

---

## 👥 Authors

**Faculty of Information Technology**  
Ho Chi Minh City University of Industry and Trade

- Nguyen Hong Vu (First Author)
- **Pham Ngoc Bao** (Corresponding: baopn@huit.edu.vn)
- Hoang Thi Minh Anh, Vu Phu Loc, Huynh Thi Cam Dung
- Nguyen Minh Y, Luu Van Nhat Hao, Thien Khai Tran

---

## 📄 License

MIT License - See [LICENSE](LICENSE) file.

---

## 📮 Contact

- **Email**: baopn@huit.edu.vn
- **Conference**: ICCIES 2026
- **Status**: ✅ Accepted for Oral Presentation

---

**⭐ If you find this work useful, please star the repository and cite our paper!**
