# AMH — AdaGrad-Momentum Hybrid

Coursework investigation of adaptive gradient scaling and momentum under limited training data. Evaluated on CIFAR-10, EuroSAT and BloodMNIST using ResNet-18 and EfficientNet-B0 at 100%, 25% and 5% training fractions.

## Method
AMH maintains a leaky squared-gradient accumulator and applies momentum to the normalized gradient. See `src/amh.py` for a reconstructed PyTorch implementation. The default rho is 0.995 as in the supplied equations; some experiment notes state 0.99. Verify the original training configuration before claiming exact reproduction. Weight decay is implemented as coupled L2 regularization in this reconstruction.

## Results
The supplied results are preserved in `results/`. Seed-42 comparisons and BloodMNIST multi-seed summaries are separate. AMH does not consistently outperform the strongest baselines: for example, CIFAR-10 ResNet-18 at 5% gives 46.96% versus Adam's 52.01%; EfficientNet-B0 gives 10.09%. BloodMNIST ResNet-18 at 5% gives 70.60 ± 6.07% across runs versus 78.91 ± 3.70% for mini-batch GD (16). These are descriptive comparisons, not significance tests.

## Usage
```bash
pip install -r requirements.txt
python src/plot_convergence.py
```
The plotting script selects learning rate and batch size using maximum validation accuracy and plots unsmoothed epoch-level training loss. Per-update loss logs are not available here. The original training notebooks, exact preprocessing code, and checkpoints were not supplied in this package; this is a results archive and reconstructed optimizer, not a fully reproducible training pipeline. Existing figures are archived as supplied.
