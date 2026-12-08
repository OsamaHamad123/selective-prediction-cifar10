# When should an image classifier refuse to answer?

A small selective-prediction and out-of-distribution (OOD) study on CIFAR-10, run on a laptop CPU.

I built a product-image pipeline that publishes only what it can verify and sends the rest to a person ([repository](https://github.com/OsamaHamad123/product-image-automation-pipeline)). This study asks the same question of a model I trained myself: if the model may abstain, how many errors does that remove, and what happens when it sees images unlike anything in training?

## Setup

- **Model:** small CNN (three conv blocks 64-128-256, batch norm, dropout 0.3), trained from scratch for 15 epochs (SGD, one-cycle learning rate, crop and flip augmentation).
- **Data:** CIFAR-10 training set split once (seed 0) into 45,000 training and 5,000 validation images. CIFAR-10 test (10,000) is used once, at the end. OOD set: SVHN test (26,032 house-number images).
- **Rule:** the temperature and every threshold are fitted on the validation split only, then applied unchanged to the test set. (In my product-image pipeline I first tuned thresholds on the same set I reported on; this study keeps them apart.)
- **Confidence scores compared:** maximum softmax probability (MSP), negative entropy, MC-dropout MSP (20 passes), and the energy score for OOD.
- 95% intervals are percentile bootstrap intervals over test images.

## Results

**Accuracy and calibration (CIFAR-10 test, 10,000 images)**

| | |
|---|---|
| Accuracy | 89.7% (95% CI 89.0–90.2) |
| Temperature fitted on validation | T = 1.25 |
| Expected calibration error | 2.1% before → 0.7% after temperature scaling |
| Negative log-likelihood | 0.310 → 0.303 |

**Selective prediction (CIFAR-10 test)**

| Score | AURC ×100 (lower is better) | Error at 80% coverage | Error at 90% coverage |
|---|---|---|---|
| Max softmax | 1.63 (1.46–1.76) | 3.0% | 5.7% |
| Entropy | 1.70 (1.53–1.84) | 3.1% | 6.2% |
| MC dropout (20 passes) | 1.64 (1.47–1.78) | 3.0% | 5.8% |
| Oracle (perfect ranking) | 0.56 | 0% | 0% |

Answering every image gives 10.35% error.

**Thresholds chosen on validation, applied once to test (max softmax)**

| Target error | Validation: coverage / error | Test: coverage / error (95% CI) |
|---|---|---|
| 2% | 75.3% / 1.99% | 74.7% / 1.98% (1.70–2.27) |
| 5% | 87.9% / 4.98% | 88.0% / 5.05% (4.59–5.48) |

The thresholds carried over: the test error stayed at the target.

**OOD detection: CIFAR-10 test vs SVHN**

| Score | AUROC | SVHN images accepted when 95% of CIFAR-10 is kept |
|---|---|---|
| Max softmax | 0.948 | 32.1% |
| Entropy | 0.963 | 20.8% |
| MC dropout | 0.937 | 40.8% |
| Energy | 0.968 | 18.7% |

**Mixed stream: CIFAR-10 test plus 2,500 SVHN images (20%), SVHN counted as errors, threshold for 5% error chosen on clean validation data**

| Score | Coverage | Error | SVHN images accepted |
|---|---|---|---|
| Max softmax | 72.9% | 8.3% | 12.4% |
| Energy | 64.0% | 5.6% | 2.0% |

## What I take from it

1. Simple confidence (max softmax) already ranks errors well. On this model, entropy and MC dropout did not beat it for selective prediction.
2. A threshold chosen on a separate validation split held on the test set, because both come from the same distribution.
3. That guarantee breaks when unfamiliar images arrive: with 20% SVHN mixed in, the same max-softmax threshold gave 8.3% error instead of 5%. The energy score rejected far more of the unfamiliar images and stayed near the target, but ranked in-distribution errors slightly worse (mixed-stream AURC 6.5 vs 5.9 ×100). Choosing the score depends on which failure matters more.
4. MC dropout was the worst OOD detector here, which surprised me; with dropout only before the last layer it may add little.

## Limits

One small model, one seed, 15 epochs, 32×32 images, and one kind of OOD data (digits), which is very different from CIFAR-10 and therefore easy. No comparison with deep ensembles, conformal prediction or larger pretrained models. These are the next steps.

## Run it

```
python -m pytest -q tests          # hand-checked metric tests
python src/train.py --epochs 15    # ~50 min on a laptop CPU, downloads CIFAR-10 and SVHN
python src/evaluate.py             # writes results/report.json and results/figures/
```

Requires PyTorch, torchvision, NumPy, SciPy, Matplotlib.

Figures: `results/figures/risk_coverage.png`, `reliability.png`, `ood_histograms.png`, `risk_coverage_mixed.png`.
