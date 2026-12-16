# AMH - AdaGrad-Momentum Hybrid

[![Paper](https://img.shields.io/badge/Paper-OpenReview-blue)](https://openreview.net/pdf?id=uCLEPFKSR7)
[![ICML](https://img.shields.io/badge/ICML%202026-MusIML%20Workshop-purple)](https://openreview.net/forum?id=uCLEPFKSR7)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)

A hybrid gradient optimization algorithm designed for robust deep learning under limited training data, combining adaptive gradient scaling, momentum smoothing and controlled forgetting.

## Research Paper

**AMH: AdaGrad-Momentum Hybrid for Robust Training on Small Coresets**

**Authors:** Sri Advaita Varakavi, Saleh Abdillahi Saleh, Umniya Bakari Maulid

**Affiliation:** Indian Institute of Technology Madras, Zanzibar Campus

**Faculty Guide:** Prof. Tushar Shinde

**Venue:** Accepted @ ICML 2026 - MusIML Workshop

[Read Paper (PDF)](https://openreview.net/pdf?id=uCLEPFKSR7) | [OpenReview](https://openreview.net/forum?id=uCLEPFKSR7)

## Overview

This research investigates adaptive gradient scaling and momentum under limited training data. AMH was evaluated across three datasets, two neural network architectures and three training fractions.

| Component | Configuration |
|---|---|
| Datasets | CIFAR-10, EuroSAT, BloodMNIST |
| Architectures | ResNet-18, EfficientNet-B0 |
| Training fractions | 100%, 25%, 5% |
| Framework | PyTorch |
| Evaluation | Classification accuracy and convergence |

## Method

AMH combines three principal mechanisms:

- Adaptive per-parameter gradient scaling.
- Leaky squared-gradient accumulation to retain responsiveness to recent gradients.
- Momentum smoothing applied to normalized gradients.

See `src/amh.py` for a reconstructed PyTorch implementation.

The default rho is 0.995, consistent with the paper equations; some experiment notes state 0.99. The original training configuration should be verified before claiming exact reproduction. Weight decay is implemented as coupled L2 regularization in this reconstruction.

## Results

Experimental results are preserved in `results/`. Seed-42 comparisons and BloodMNIST multi-seed summaries are reported separately.

| Dataset and configuration | AMH | Baseline |
|---|---:|---:|
| CIFAR-10, ResNet-18, 5% | 46.96% | Adam: 52.01% |
| CIFAR-10, EfficientNet-B0, 5% | 10.09% | — |
| BloodMNIST, ResNet-18, 5%, multi-seed | 70.60 ± 6.07% | Mini-batch GD (16): 78.91 ± 3.70% |

AMH does not consistently outperform the strongest baselines. Its performance depends on the dataset, architecture and training fraction. These comparisons are descriptive rather than statistical significance tests.

## Usage

```bash
pip install -r requirements.txt
python src/plot_convergence.py
```

The plotting script selects learning rate and batch size using maximum validation accuracy and plots unsmoothed epoch-level training loss.

## Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{saleh2026amh,
  title={AMH: AdaGrad-Momentum Hybrid for Robust Training on Small Coresets},
  author={Saleh, Saleh Abdillahi and Varakavi, Sri Advaita and Maulid, Umniya Bakari},
  booktitle={MusIML Workshop at ICML 2026},
  year={2026},
  url={https://openreview.net/forum?id=uCLEPFKSR7}
}
```

## Reproducibility

This repository serves as a research results archive and reconstructed optimizer implementation.

The original training notebooks, exact preprocessing code, per-update loss logs and model checkpoints are not currently included. Existing figures and experimental results are archived as supplied.

This repository should therefore not be considered a fully reproducible training pipeline.

## Acknowledgements

This research was conducted at the Indian Institute of Technology Madras, Zanzibar Campus, under the guidance of Prof. Tushar Shinde.
