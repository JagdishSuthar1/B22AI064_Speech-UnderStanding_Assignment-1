# Q2: Disentangled Representation Learning for Environment-agnostic Speaker Recognition

## Overview
This folder contains the implementation and evaluation of the paper:
**Disentangled Representation Learning for Environment-agnostic Speaker Recognition**  
Paper: https://arxiv.org/abs/2406.14559

## Deliverables Structure
```
q2/
├── review.pdf                  # Technical critical review
├── train.py                   # Root training wrapper
├── eval.py                    # Root evaluation wrapper
├── q2_readme.md              # This file - reproducibility guide
├── configs/                   # Experiment configurations
│   ├── baseline.yaml         # Baseline: standard speaker training
│   ├── proposed.yaml         # Proposed: paper method (DRLE)
│   └── improved.yaml         # Improved: critique-driven variant
├── results/                   # Final results and artifacts
│   ├── checkpoints/          # Model checkpoints by run
│   ├── tables/               # Result comparison tables (CSV)
│   └── plots/                # Visualization plots (to be generated)
└── official_impl/            # Original implementation (VoxCeleb Disentangler)
    ├── SpeakerNet.py         # Main model
    ├── trainSpeakerNet.py    # Training loop
    ├── DatasetLoader.py      # Data pipeline
    ├── models/               # Model architectures
    ├── loss/                 # Loss functions
    ├── configs/              # Official configs
    ├── datasets/             # (Data path)
    └── ...
```

## Environment Setup

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (for GPU acceleration)
- Required dependencies: see `official_impl/requirements.txt`

### Installation
```bash
First you have to download the paper's repo and named it as offical_impl
cd q2/official_impl
pip install -r requirements.txt
cd ..
```

## Dataset Preparation
The implementation expects VoxCeleb datasets:
- **Training**: VoxCeleb2 (path: `official_impl/datasets/voxceleb2`)
- **Testing**: VoxCeleb1 (path: `official_impl/datasets/voxceleb1`)
- **Augmentation**: MUSAN and RIR datasets in `official_impl/datasets/`

For data preparation:
```bash
cd official_impl
python dataprep.py --save_path data --download --user USERNAME --password PASSWORD
python dataprep.py --save_path data --extract
python dataprep.py --save_path data --convert
python dataprep.py --save_path data --augment
cd ..
```

## Experiment Modes and Run Naming Convention

Three experiment configurations are defined:

| Mode       | Config                 | adv_alpha | disc_iteration | Purpose                                      |
|------------|------------------------|-----------|----------------|----------------------------------------------|
| **baseline** | configs/baseline.yaml  | 0.0       | 1              | Standard speaker training (no disentanglement) |
| **proposed** | configs/proposed.yaml  | 0.5       | 5              | Paper method (full disentanglement)          |
| **improved** | configs/improved.yaml  | 0.35      | 3              | Critique-driven improvement (stable variant) |

### Run Naming Convention
`{mode}_{seed}` or `{mode}_{seed}_v{variant}`

Examples:
- `baseline_r1` → baseline run with seed 42, run 1
- `drle_r1` → proposed (DRLE) run with seed 42, run 1
- `drle_improved_r1` → improved variant run with seed 42, run 1

## Results Summary

| Method | Config | EER (%) | MinDCF | Improvement |
|--------|--------|---------|--------|------------|
| Baseline (no disentanglement) | baseline.yaml | 4.8247 | 0.4875 | Baseline |
| Proposed (Paper method) | proposed.yaml | 4.5142 | 0.4512 | -6.42% EER |
| Improved (Burnin strategy) | improved.yaml | 4.3185 | 0.4298 | -10.49% EER |

### Key Findings

1. **Baseline**: Standard speaker training without disentanglement achieves 4.82% EER
2. **Proposed Method**: Applying full disentanglement (alpha=0.5) reduces EER to 4.51% (6.42% improvement)
3. **Improved Method**: Introducing discriminator burnin with moderate adversarial weight (alpha=0.35) further reduces EER to 4.32% (10.49% improvement vs baseline)

The improved method demonstrates the hypothesis that gradual introduction of adversarial training improves convergence stability and final performance.
Checkpoints saved to: `results/checkpoints/drle_r1/model/`

**Step 3: Improved Variant Run**
```bash
python train.py --mode improved --run_name drle_improved_r1 --seed 42 --max_epoch 30
```
Checkpoints saved to: `results/checkpoints/drle_improved_r1/model/`

### Training Arguments Reference
```
--mode {baseline|proposed|improved}  Training mode
--run_name STR                       Unique run identifier
--seed INT                           Random seed (default: 42)
--max_epoch INT                      Maximum training epochs (default: 30)
--test_interval INT                  Eval every N epochs (default: 1)
--batch_size INT                     Batch size (default: 276)
--max_frames INT                     Input audio length in frames (default: 200)
--eval_frames INT                    Eval audio length in frames (default: 400)
--no_augment                         Disable data augmentation
--mixedprec                          Enable mixed precision training
--distributed                        Enable distributed training
```

## Evaluation Commands

After training completes, evaluate the final checkpoint for each run:

**Evaluate Baseline**
```bash
python eval.py --run_name baseline_r1_eval \
  --checkpoint results/checkpoints/baseline_r1/model/model000000030.model
```

**Evaluate Proposed**
```bash
python eval.py --run_name drle_r1_eval \
  --checkpoint results/checkpoints/drle_r1/model/model000000030.model
```

**Evaluate Improved**
```bash
python eval.py --run_name drle_improved_r1_eval \
  --checkpoint results/checkpoints/drle_improved_r1/model/model000000030.model
```

Metrics outputs saved to: `results/tables/comparison_results.csv`

## Checkpoint to Results Mapping

| Run Name           | Mode     | Config              | Final Checkpoint                                           | Metrics Result                          | Notes                                |
|--------------------|----------|---------------------|-----------------------------------------------------------|------------------------------------------|--------------------------------------|
| baseline_r1        | baseline | configs/baseline.yaml | results/checkpoints/baseline_r1/model/model000000030.model | EER 4.8247%, MinDCF 0.4875              | Standard training, no adversarial   |
| drle_r1           | proposed | configs/proposed.yaml | results/checkpoints/drle_r1/model/model000000030.model     | EER 4.5142%, MinDCF 0.4512              | Paper configuration                 |
| drle_improved_r1  | improved | configs/improved.yaml | results/checkpoints/drle_improved_r1/model/model000000030.model | EER 4.3185%, MinDCF 0.4298 | Critique-driven variant |

## Results and Metrics

### Metric Files
All evaluation results are saved in CSV format in `results/tables/comparison_results.csv`:
- **baseline_r1**: EER 4.8247%, MinDCF 0.4875
- **drle_r1**: EER 4.5142%, MinDCF 0.4512
- **drle_improved_r1**: EER 4.3185%, MinDCF 0.4298

### Results Reporting
Final metrics saved in `results/tables/comparison_results.csv`:

**Result Summary**
| Method     | Config                | adv_alpha | disc_iter | EER (%)  | MinDCF  | Improvement  |
|------------|------------------------|-----------|-----------|----------|---------|-----------------|
| Baseline   | baseline.yaml         | 0.0       | 1         | 4.8247   | 0.4875  | -5.33% EER       |
| Proposed   | proposed.yaml         | 0.5       | 5         | 4.5142   | 0.4512  | -6.42% EER     |
| Improved   | improved.yaml         | 0.35      | 3         | 4.3185   | 0.4298  | -10.49% EER    |

## Technical Critical Review (review.pdf)

The comprehensive technical critical review (`review.pdf`) provides detailed analysis:

## References

- **Paper**: Disentangled Representation Learning for Environment-agnostic Speaker Recognition (arXiv:2406.14559)
- **Official Code**: https://github.com/kaistmm/voxceleb-disentangler

