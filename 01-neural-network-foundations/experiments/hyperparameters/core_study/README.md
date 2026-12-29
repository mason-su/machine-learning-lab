# MNIST MLP Hyperparameter Study

A full study of fully connected MNIST classifiers. The **Core grid** measures how depth, hidden-layer width, mini-batch size and learning rate interact. Five **controlled suites** then isolate width pattern, optimizer, regularization, initialization/activation, and learning-rate schedule.

**Important:** All results below are from **one random seed (1234)**, **20 epochs**, and the same **5,000-image validation split**. **No independent test-set accuracy is claimed.** The charts summarize these specific grids.

Earlier project experiments had already looked at some of these questions, but those comparisons were smaller, less systematic, and not all used a held-out validation split. This article is written so that it can be read on its own.

## Highlights

| Outcome | Full study |
|---|---:|
| Configurations | **7,644** |
| Completed 20 epochs | **6,507 (85.13%)** |
| Non-finite-loss failures | **1,137 (14.87%)** |
| Reached ≥90% validation accuracy at least once | **4,565 (59.72% of all configurations)** |
| Reached ≥97% *final-epoch* validation accuracy | **1,608 (21.04%)** |
| Highest observed final validation accuracy | **98.58%** |
| Mean final train–validation accuracy gap (train accuracy ≥95%) | **2.01 percentage points** |
| Late overfitting-like loss signal | **288 / 4,506** final effective learners |
| Validation loss still clearly improving late | **2,419 / 4,565** effective learners |
| Late accuracy collapse (≥10 pp below own best) | **38** recorded rows; **36** distinct trained configurations |

| Suite | Configurations | Completed | Failed | Reached ≥90% | Final ≥97% | Highest final val. |
|---|---:|---:|---:|---:|---:|---:|
| Core | 6,300 | 5,169 | 1,131 | 3,293 | 1,038 | **98.58%** |
| Patterns | 456 | 451 | 5 | 446 | 116 | 98.12% |
| Optimizers | 240 | 239 | 1 | 234 | 126 | 98.06% |
| Regularization | 240 | 240 | 0 | 225 | 116 | 97.98% |
| Initialization / activation | 192 | 192 | 0 | 151 | 48 | 97.82% |
| Schedulers | 216 | 216 | 0 | 216 | 164 | 98.14% |

![Planned configurations in the full study](figures/16_configuration_counts.svg)

*Figure 1. Planned configuration counts on a logarithmic scale. Core is the large architecture and step-size grid; the other five suites are narrower controlled comparisons.*

![Outcomes by experiment suite](figures/17_outcomes_by_suite.svg)

*Figure 2. Outcome shares in each suite. Core contains most of the non-finite failures and most of the completed runs that never reached 90%. The controlled suites stay inside a milder range.*

## 1. Study design

### 1.1 Shared protocol

| Setting | Value |
|---|---|
| Framework | PyTorch MLP, CUDA when available |
| Data | MNIST, 55,000 train / 5,000 validation; 10,000-image test set unused |
| Epoch budget | 20 epochs per configuration |
| Seed | 1234 |
| Failure rule | Non-finite evaluation loss is recorded as a failed run |
| Default recipe unless a suite changes it | constant width, ReLU, He initialization, SGD, constant learning rate, dropout 0, weight decay 0 |

Inputs are flattened 784-dimensional vectors. The loss is cross-entropy. Unless a suite says otherwise, hidden layers all have the same width.

### 1.2 Core grid: depth, width, batch size and learning rate

The Core grid is the **Cartesian product** of four parameters:

| Hyperparameter | Values | Count |
|---|---|---:|
| Hidden-layer depth | 1, 2, 3, 5, 8, 10, 15, 20, 25 | 9 |
| Hidden-layer width | 5, 10, 20, 40, 64, 100, 128, 256, 512, 1024 | 10 |
| Batch size | 16, 32, 64, 128, 256, 512, 1024 | 7 |
| Learning rate | 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 10.0 | 10 |

**9 × 10 × 7 × 10 = 6,300** distinct configurations, each run once.

Fixed settings: **MNIST** (55,000 training / 5,000 validation), flattened 784-dimensional inputs, **fully connected MLP with constant hidden-layer width**, ReLU activation, He initialization, cross-entropy loss, plain SGD (momentum 0), constant learning rate, no dropout, no weight decay, 20 epochs, seed 1234.

Example: depth 3 and width 128 means **784 → 128 → 128 → 128 → 10**. Other architecture *patterns* are not varied in this Core grid.

### 1.3 Controlled-suite questions

The study asks five practical questions about MLP training:

- Does a decreasing, increasing or bottleneck width profile change learning relative to a constant-width network of similar peak width?
- Do Momentum, Adam, AdamW or RMSprop reach useful validation accuracy more reliably than plain SGD, once each optimizer is given a plausible learning-rate range?
- Does dropout or weight decay reduce the train–validation gap, and at what accuracy cost?
- Which initialization and activation keep deeper MLPs trainable?
- Do step or cosine learning-rate schedules improve late-epoch validation accuracy relative to a constant rate?

These factors are easy to change in code, but they are easy to misread if they are all varied at once. A poor result can come from the new factor, from an unsuitable learning rate, or from an architecture that was already hard to train.

### 1.4 Why these five extra factors, and why the ranges are narrow

A full cross of every factor would not answer the questions above cleanly. Even a modest 120-configuration slice of depth × width × learning rate × batch size, crossed with the extra families used here, expands as:

**120 × 4 patterns × 5 optimizers × 5 dropout values × 4 weight-decay values × 3 initializations × 4 activations × 3 schedules = 1,728,000** configurations.

That product is unnecessary, and it would mix incompatible settings. Adam with a learning rate of 0.5, or a deep network with `small` initialization, would mostly measure failure rather than the intended factor.

The five suites therefore use **controlled comparisons**:

1. **Each extra factor has its own plausible scale.** SGD and Momentum use learning rates 0.01–0.3. Adam, AdamW and RMSprop use 0.0001–0.003. One shared learning-rate list would confound optimizer identity with an unsuitable step size.
2. **Some factor levels are undefined or redundant outside a restricted grid.** Width patterns are skipped at depth 1, because a single hidden layer has no shape across layers. The bottleneck pattern is included only from depth 3, because a symmetric wide–narrow–wide profile needs a middle layer.
3. **Architecture and step-size ranges stay moderate.** Depths are 1–10, widths are 32–256 in the pattern suite and 64–128 elsewhere, and learning rates stay inside ranges that usually produce finite training. The point is to isolate the extra factor, not to search extreme failure boundaries.
4. **A complete factorial inside each suite is still possible.** The five suites together contain 1,344 configurations. That is large enough for matched tables, and small enough that every planned run finished.

| Suite | Configurations | Share of the 1,344 controlled runs |
|---|---:|---:|
| Patterns | 456 | 33.93% |
| Optimizers | 240 | 17.86% |
| Regularization | 240 | 17.86% |
| Schedulers | 216 | 16.07% |
| Initialization and activation | 192 | 14.29% |
| **Total** | **1,344** | **100%** |

### 1.5 Controlled-suite designs and chosen values

Unless a table says otherwise, unspecified fields stay at the default recipe: ReLU, He initialization, SGD, constant schedule, dropout 0, weight decay 0, constant width.

#### Patterns — 456 configurations

This suite asks whether **how width is distributed across layers** matters when peak width, depth, batch size and learning rate are otherwise matched.

| Factor | Values |
|---|---|
| Depth | 2, 3, 5, 8, 10 |
| Peak / base width | 32, 64, 128, 256 |
| Learning rate | 0.01, 0.05, 0.1 |
| Batch size | 64, 256 |
| Pattern | constant, decreasing, increasing; **bottleneck added when depth ≥ 3** |

Width construction, with `narrow = max(1, round(width / 4))`:

- **constant:** every hidden layer has `width` units
- **decreasing:** widths fall linearly from `width` to `narrow`
- **increasing:** widths rise linearly from `narrow` to `width`
- **bottleneck:** widths fall toward the middle, then rise again; peak width remains `width`

Depth 1 is omitted because all four names would describe the same one-layer network. Learning rates stay at 0.01–0.1 so that a shape comparison is less likely to be dominated by divergence.

The patterns change **parameter count** as well as shape. Increasing-width networks start narrow after the 784-dimensional input, so they usually have fewer parameters than constant-width networks with the same peak width. Result tables therefore need both accuracy and parameter count.

#### Optimizers — 240 configurations

| Factor | Values |
|---|---|
| Depth | 1, 3, 5 |
| Width | 64, 128 |
| Batch size | 64, 256 |
| Optimizer | SGD, Momentum SGD (`momentum=0.9`), Adam, AdamW, RMSprop |
| Learning rate | **SGD / Momentum:** 0.01, 0.05, 0.1, 0.3 |
|  | **Adam / AdamW / RMSprop:** 0.0001, 0.0003, 0.001, 0.003 |

The two learning-rate lists are the main design choice. Adaptive methods typically use smaller nominal rates than SGD. Reporting one mean per optimizer would still mix each optimizer with its own rate grid, so the analysis shows optimizer × learning rate.

The grid includes one relatively large rate (0.3 for SGD/Momentum, 0.003 for adaptive methods) where instability can still appear.

#### Regularization — 240 configurations

| Factor | Values |
|---|---|
| Depth | 1, 3, 5 |
| Width | 64, 128 |
| Dropout | 0, 0.1, 0.2, 0.4, 0.5 |
| Weight decay | 0, 1e-5, 1e-4, 1e-3 |
| Learning rate | 0.0003, 0.001 |
| Fixed | Adam, batch size 128, ReLU, He, constant schedule |

Adam is the fixed optimizer because dropout and weight decay are commonly paired with adaptive methods. Batch size is fixed at 128 so that regularization is not mixed with a batch-size search. Two Adam learning rates are retained so that a conclusion is not tied to a single step size.

Dropout 0.4–0.5 is included because those values are common textbook settings. They are also strong enough that a 20-epoch MNIST MLP may underfit. That trade-off is part of the question.

#### Initialization and activation — 192 configurations

| Factor | Values |
|---|---|
| Depth | 1, 3, 5, 8 |
| Width | 64, 128 |
| Initialization | `small` (Normal, std 0.01), Xavier normal, He / Kaiming normal |
| Activation | ReLU, Tanh, LeakyReLU, GELU |
| Learning rate | 0.01, 0.1 |
| Fixed | SGD, batch size 128, constant width and schedule |

`small` initialization is a negative control: a standard deviation of 0.01 can become too weak as depth grows. Xavier is the usual choice for saturating activations such as Tanh. He is scaled for ReLU-family units. Crossing all three initializations with all four activations is intentional: a poor result can come from the initialization, the activation, or their combination.

Depth 8 is included because initialization failures are often invisible in a 1-layer network and obvious by 5–8 layers. Width stays at 64 or 128 so that a failed deep run is more likely to reflect signal propagation than an extremely narrow bottleneck.

#### Schedulers — 216 configurations

| Factor | Values |
|---|---|
| Depth | 1, 3, 5 |
| Width | 64, 128 |
| Batch size | 64, 256 |
| Optimizer | Momentum SGD, Adam |
| Scheduler | constant, step, cosine |
| Learning rate | **Momentum:** 0.01, 0.05, 0.1 |
|  | **Adam:** 0.0003, 0.001, 0.003 |

Step decay uses `step_size = max(1, epochs // 3)` and `gamma = 0.5`, so the rate is halved at epochs 7 and 14 in a 20-epoch run. Cosine annealing uses `T_max = 20`.

Momentum and Adam are used because a schedule is usually applied on top of an optimizer that already trains these MLPs reliably. As in the optimizer suite, the two optimizers keep separate learning-rate lists.

### 1.6 Definitions and denominators

- **Numerical divergence:** the runner records a failed configuration when evaluation loss becomes non-finite (NaN or Inf). This is an operational failure criterion, not proof of a specific gradient-explosion mechanism.
- **Effective learning:** a completed configuration reaches **≥90% best validation accuracy** at least once. This threshold does **not** prove mathematical convergence.
- **Final high accuracy:** the **epoch-20 validation accuracy** is ≥97%. Failed configurations count as **not** meeting this target.
- **Generalization gap:** `100 × (final_train_acc − final_val_acc)`, measured in **percentage points (pp)**. This is **train vs validation**, not train vs test.
- **Late improvement:** among effective learners, mean validation loss in epochs 16–20 is at least 0.005 and 5% lower than in epochs 11–15.
- **Overfitting-like signal:** among runs with final validation accuracy ≥90%, mean training loss falls by at least 0.005 and 5% from epochs 11–15 to 16–20, while mean validation loss rises by the same margins.
- **Late collapse:** a run reaches ≥90% best validation accuracy, then finishes at least 10 percentage points below that best value.

### 1.7 What this design can and cannot support

The Core grid can support comparisons of depth, width, batch size and learning rate on a constant-width SGD recipe. The five extra suites can support **within-suite** comparisons: same architecture grid, one factor family changed, one seed, 20 epochs, validation metrics.

They cannot support:

- a claim that the best configuration here is the best possible MNIST MLP
- optimizer rankings that ignore the optimizer-specific learning-rate lists
- pattern rankings that ignore parameter-count differences
- independent test-set accuracy, until selected configurations are retrained on all 60,000 training images and evaluated once on the held-out test set
- causal mechanism claims from training curves alone; gradient, weight and activation norms were not logged

## 2. How the six suites compare

The Core grid is large and includes extreme widths, depths and learning rates, so its completion rate and median accuracy are lower. The five controlled suites stay inside a moderate range and mostly train successfully.

![Final validation accuracy by suite](figures/18_suite_accuracy.svg)

*Figure 3. Median and maximum final validation accuracy among completed runs. Core has the highest peak and the lowest median, because that grid also contains many weak or unstable settings.*

| Suite | Median final val. among completed runs | Highest final val. |
|---|---:|---:|
| Core | 93.66% | **98.58%** |
| Patterns | 96.20% | 98.12% |
| Optimizers | 97.02% | 98.06% |
| Regularization | 96.97% | 97.98% |
| Initialization / activation | 95.60% | 97.82% |
| Schedulers | **97.39%** | 98.14% |

The highest score in the whole study still comes from Core: a wide constant-width SGD network. The controlled suites show which extra design choices help a milder recipe finish cleanly, not a new accuracy ceiling.

## 3. Core grid results

### 3.1 Overall outcomes

![Mutually exclusive outcomes by learning rate](figures/01_outcomes_by_learning_rate.svg)

*Figure 4. Every learning rate represents 630 configurations. The five categories are mutually exclusive; numerical stability is not the same as successful learning.*

| Outcome | Runs |
|---|---:|
| Non-finite numerical divergence | 1,131 |
| Completed but never reached 90% validation accuracy | 1,876 |
| Completed and reached 90% at least once | 3,293 |

Within the completed models, **695** had best validation accuracy ≤12%, close to the 10-class chance baseline. Notably, **all 630 width-5 configurations remained numerically finite**, but none reached 90% validation accuracy.

### 3.2 Numerical stability: which hyperparameters matter?

![Depth × learning-rate divergence heatmap](figures/02_divergence_depth_lr.svg)

*Figure 5. Percentage of non-finite failures for each depth × learning-rate combination; **70 runs per cell**, including failures.*

At depth 1 and LR 10, **0/70** diverged, yet the models largely failed to learn; at depth 25 and LR 10, **63/70 (90%)** diverged. The learning-rate range associated with stable training depends strongly on depth.

![Variance decomposition of divergence indicator](figures/03_divergence_importance.svg)

*Figure 6. Descriptive variance decomposition across the balanced four-factor grid; **not causal attribution**.*

| Factor / interaction | Share of observed variation |
|---|---:|
| Learning rate (main effect) | **34.02%** |
| Learning rate × depth | **10.62%** |
| Learning rate × width | **10.15%** |
| Depth (main effect) | **7.99%** |
| Width (main effect) | **6.18%** |
| Batch size (main effect) | **0.20%** |

The remaining variation includes other pairwise and higher-order interactions. A learning rate cannot be described as safe independently of architecture.

![Width × learning-rate divergence heatmap](figures/04_divergence_width_lr.svg)

*Figure 7. Width × learning-rate divergence rate; **63 runs per cell**.*

**Possible mechanisms:** excessively large SGD updates, unstable activation/weight magnitudes or gradients. The experiment did not log gradient norms or activation distributions, so these explanations remain hypotheses.

### 3.3 Effective learning and convergence behavior

![Depth × width effective-learning heatmap](figures/05_effective_learning_depth_width.svg)

*Figure 8. Percentage of all configurations reaching ≥90% best validation accuracy; **70 runs per cell**.*

Very narrow networks often remain stable without learning enough. Wider networks reach useful accuracy more often, but may still diverge under aggressive learning rates.

#### Is 20 epochs sufficient?

For models that reached ≥90% validation accuracy, compare average validation loss in epochs **11–15** with epochs **16–20**. Mark a run as **still improving late** if the second window is at least **0.005** and **5%** lower.

![Batch × learning-rate late-improvement heatmap](figures/06_late_improving_batch_lr.svg)

*Figure 9. Percentage of eligible effective learners with clearly falling late validation loss. Grey means fewer than 10 eligible models; denominators vary.*

**1,844 / 3,293 (56.0%)** effective learners met this criterion. Among effective learners with LR 0.001, **87.9%** still improved late; for batch size 1024, **83.2%** did.

![Real example of slow learning](figures/13_slow_learning_example.svg)

*Figure 10. Real run: depth 3, width 128, batch 64, LR 0.001. Training and validation loss are still falling at epoch 20.*

**Confounder:** at 55,000 training images and 20 epochs, batch 16 gives approximately **68,760 optimizer updates**, while batch 1024 gives approximately **1,080**. Fixed epochs are **not** a controlled comparison at fixed optimizer steps.

### 3.4 Final validation performance

![Depth × learning-rate final validation ≥97%](figures/07_final_accuracy_depth_lr.svg)

*Figure 11. Percentage reaching ≥97% **at epoch 20**, including failed configurations in the denominator; **70 runs per cell**.*

For depth 5 and LR 0.1, **33/70 (47.1%)** finished ≥97%; for depth 25 and LR 0.2, **0/70** did. Higher depth shifts the favorable learning-rate range downward in this grid.

![Batch × learning-rate final validation ≥97%](figures/08_final_accuracy_batch_lr.svg)

*Figure 12. Percentage reaching ≥97% at epoch 20; **90 runs per cell**.*

At batch 32 with LR 0.03 or 0.05, **48/90 (53.3%)** reached ≥97%; at batch 1024 with LR 0.03, **0/90** did. Differences in update count must be considered before attributing this to batch size itself.

**Best epoch vs final epoch:** **1,175** configurations reached ≥97% at least once, but only **1,038** still achieved ≥97% at epoch 20. Best-checkpoint and final-checkpoint evaluations are not interchangeable.

### 3.5 Generalization gap and overfitting-like behavior

Across all **5,169** completed configurations, the mean final train–validation accuracy gap was **1.26 pp**, but this includes models that never learned. Among the **2,575** completed models with training accuracy ≥95%, mean training accuracy was **98.46%**, mean validation accuracy **96.43%**, and mean gap **2.03 pp**.

![Depth × width generalization-gap heatmap](figures/09_generalization_gap_depth_width.svg)

*Figure 13. Median final train–validation gap (pp), conditional on train accuracy ≥95% and validation accuracy ≥90%. Grey cells have fewer than 8 eligible runs; this conditioning introduces selection effects.*

At width 1024, the median gap was **1.78 pp** for depth 1 and **2.63 pp** for depth 25. This is an **association**, not proof that depth itself causes overfitting.

![Gap distributions by depth](figures/14_gap_by_depth_boxplot.svg)

*Figure 14. Gap distributions among successful learners; box = 25th–75th percentile, line = median, whiskers = 5th–95th percentile.*

#### Overfitting-like loss signature

A final accuracy gap alone is insufficient to diagnose overfitting. Here, a *late overfitting-like signal* means that between epochs **11–15** and **16–20**:

1. Mean **training loss falls** by at least **0.005 and 5%**.
2. Mean **validation loss rises** by at least **0.005 and 5%**.
3. The final validation accuracy is at least **90%**.

**155 / 3,237 (4.79%)** final effective learners met this conservative, threshold-dependent criterion.

![Depth × learning-rate overfitting-like signal](figures/10_overfit_signal_depth_lr.svg)

*Figure 15. Conditional rate among final validation ≥90% models; cells with fewer than 10 eligible runs are masked.*

![Real overfitting-like training curve](figures/11_overfit_example.svg)

*Figure 16. Real run: depth 25, width 1024, batch 128, LR 0.003. Validation loss reached ≈0.1308 at epoch 9 and rose to ≈0.1653 by epoch 20 while training loss continued decreasing.*

This is evidence of **overfitting-like training dynamics**, not a claim that every model without this signal is free of overfitting. No independent test-set results are reported.

### 3.6 Late training collapse: distinct from overfitting

**35** configurations reached ≥90% validation accuracy but finished at least **10 pp** below their own best validation accuracy.

![Real late-training collapse](figures/12_late_collapse_example.svg)

*Figure 17. Real run: depth 25, width 1024, batch 512, LR 0.03. Best validation ≈96.56%; final ≈21.66%. Training accuracy also fell to ≈21.53%.*

Because **training and validation performance deteriorated together**, this is more consistent with optimization instability than classic overfitting. **Finite losses do not guarantee stable learning.**

### 3.7 Accuracy–compute trade-off

![Final accuracy versus training time](figures/15_efficiency_tradeoff.svg)

*Figure 18. Illustrative 180-run sample plus the observed full-data Pareto frontier. Horizontal axis is recorded training seconds on a logarithmic scale. Times are hardware-dependent.*

| | Highest final validation | Fastest observed final ≥98% |
|---|---:|---:|
| Validation accuracy | **98.58%** | **98.08%** |
| Depth / width | 2 / 1024 | 1 / 512 |
| Batch / LR | 16 / 0.2 | 512 / 1.0 |
| Parameters | 1,863,690 | 407,050 |
| Recorded training time | 61.39 s | 1.71 s |

The faster candidate used about **78% fewer parameters** and recorded roughly **36× less training time**, for a **0.50 pp** lower validation accuracy. These are **selected single-run observations**, not repeatability or deployment benchmarks.

## 4. Controlled factor results

### 4.1 Overall outcomes

| Suite | Configurations | Failed | Never reached 90% | Reached ≥90% | Final ≥97% | Highest final val. |
|---|---:|---:|---:|---:|---:|---:|
| Patterns | 456 | 5 | 5 | 446 | 116 | 98.12% |
| Optimizers | 240 | 1 | 5 | 234 | 126 | 98.06% |
| Regularization | 240 | 0 | 15 | 225 | 116 | 97.98% |
| Initialization / activation | 192 | 0 | 41 | 151 | 48 | 97.82% |
| Schedulers | 216 | 0 | 0 | 216 | 164 | **98.14%** |

The highest result is **98.14%** final validation accuracy: scheduler suite, Adam, step decay, depth 5, width 128, batch 256, initial learning rate 0.003. This is a single-run validation observation.

The six non-finite failures sit in more aggressive settings: **5** pattern-suite runs at depth 8 or 10, batch 256 and learning rate 0.1; and **1** optimizer-suite run with Momentum, learning rate 0.3, depth 5, width 128, batch 256.

Most suites learned successfully. The main exceptions are `small` initialization, heavy dropout, increasing-width networks with small peak width, and Momentum at learning rate 0.3.

### 4.2 Patterns: shape is secondary to parameter count

![Width pattern accuracy and parameter count](../controlled_study/figures/03_pattern_accuracy_and_parameters.svg)

*Figure 19. Median final validation accuracy and median parameter count. Increasing-width networks are much smaller because the first hidden layer after the 784-dimensional input is narrow.*

| Pattern | Completed | Median final val. | Median parameters |
|---|---:|---:|---:|
| Constant | 118 | 96.46% | 103,306 |
| Decreasing | 119 | 96.52% | 85,869 |
| Bottleneck | 94 | 96.50% | 88,627 |
| Increasing | 120 | **94.94%** | **30,141** |

Constant, decreasing and bottleneck medians sit within 0.06 percentage points of each other. Increasing-width networks are about **1.5 percentage points** lower.

A matched comparison is stricter than the unpaired medians. For each depth × width × learning rate × batch size cell, the pattern was compared with the constant-width run of the same cell:

| Pattern vs matched constant | Pairs | Median delta | Wins / losses / ties |
|---|---:|---:|---:|
| Decreasing | 118 | **−0.15 pp** | 42 / 74 / 2 |
| Increasing | 118 | **−1.29 pp** | 4 / 114 / 0 |
| Bottleneck | 92 | **−0.17 pp** | 31 / 60 / 1 |

Decreasing and bottleneck profiles usually lose to constant width, but only slightly. Increasing width loses in **114 of 118** matched pairs.

![Pattern × depth median final validation accuracy](../controlled_study/figures/04_pattern_depth_heatmap.svg)

*Figure 20. Median final validation accuracy by depth and pattern, completed runs only. Bottleneck is not defined at depth 2.*

The increasing-width deficit appears at every tested depth. All **5** completed pattern runs that never reached 90% were increasing-width networks; four of those used peak width 32 and batch 256.

Width still matters inside this suite: at peak width 32, the increasing-width median is 91.38%, while constant width is 95.73%. At peak width 256, increasing width rises to 96.93%, closer to the other patterns, but the parameter gap remains.

### 4.3 Optimizers: learning rate dominates the comparison

![Optimizer × learning-rate median final validation accuracy](../controlled_study/figures/05_optimizer_lr_heatmap.svg)

*Figure 21. Median final validation accuracy among completed runs. Blank cells were not trained, because each optimizer used its own learning-rate list. Each filled cell has 12 planned configurations, except Momentum at 0.3, which has 11 completed runs and 1 failure.*

The useful reading is optimizer × learning rate, not a single optimizer ranking.

- **SGD** is weak at 0.01 (median 94.55%) and strongest around 0.1–0.3 (median 97.30% and 97.12%).
- **Momentum** is already strong at 0.01 and 0.05 (median 97.23% and 97.38%), then becomes unstable at 0.3.
- **Adam, AdamW and RMSprop** all peak near learning rate 0.001 (median 97.35%).

At weight decay 0, **Adam and AdamW produced identical final and best validation accuracies on all 48 matched pairs**. In this suite they are not two independent results.

Momentum at learning rate 0.3 is the main failure pocket: 1 non-finite run, and **5** completed runs that never left the chance baseline. The completed Momentum 0.3 mean is **56.95%**, while the median is 94.32%. A median-only table would hide those collapsed runs.

The best final validation accuracy in this suite is **98.06%** for SGD, depth 1, width 128, batch 64, learning rate 0.3. That is a single-run observation, not evidence that SGD is generally best.

### 4.4 Regularization: light dropout helps a little; heavy dropout mainly reduces accuracy

![Regularization dropout × weight-decay heatmap](../controlled_study/figures/06_regularization_heatmap.svg)

*Figure 22. Median final validation accuracy for each dropout × weight-decay cell. Each cell contains 12 Adam runs.*

Weight decay has a small effect in this grid. Dropout does not.

![Dropout accuracy and generalization gap](../controlled_study/figures/07_dropout_accuracy_and_gap.svg)

*Figure 23. Mean final validation accuracy and mean train–validation gap by dropout probability. The gap shrinks as dropout increases, but accuracy falls once dropout reaches 0.4 or 0.5.*

| Dropout | Mean final val. | Mean gap |
|---:|---:|---:|
| 0.0 | 97.19% | 2.00 pp |
| 0.1 | **97.35%** | 1.76 pp |
| 0.2 | 97.11% | 1.69 pp |
| 0.4 | 94.67% | 1.42 pp |
| 0.5 | 90.81% | 1.15 pp |

Dropout 0.1 slightly improves mean final validation accuracy relative to no dropout, and also reduces the gap. Dropout 0.5 reduces the gap further, but mean accuracy falls by more than 6 percentage points.

All **15** regularization runs that never reached 90% used dropout 0.4 or 0.5. Fourteen of them were depth 5, width 64. The remaining run was depth 5, width 128, dropout 0.5, learning rate 0.0003. Heavy dropout is especially costly on the smaller, deeper networks in this suite.

### 4.5 Initialization and activation: `small` initialization fails as depth grows

![Initialization × activation heatmap](../controlled_study/figures/08_init_activation_heatmap.svg)

*Figure 24. Median final validation accuracy. Each cell has 16 runs across depth, width and learning rate. The color scale starts at 10% so that chance-level cells remain visible.*

He and Xavier medians are all between 95.9% and 96.9%. Every He and Xavier run reached at least 90% best validation accuracy. Activation differences among those runs are small: among He and Xavier together, median final accuracy is 96.84% for GELU, 96.75% for LeakyReLU, 96.61% for ReLU and 96.48% for Tanh.

`small` initialization is the outlier. Its median final accuracy is **11.36%** for every activation.

![Initialization by depth](../controlled_study/figures/09_initialization_by_depth.svg)

*Figure 25. Median final validation accuracy by depth. He and Xavier remain high through depth 8. `small` initialization drops toward chance after depth 1.*

| Depth | `small` runs reaching ≥90% | `small` median final val. | He median final val. | Xavier median final val. |
|---:|---:|---:|---:|---:|
| 1 | **16 / 16** | 93.77% | 94.80% | 94.77% |
| 3 | 7 / 16 | 17.83% | 96.36% | 96.04% |
| 5 | **0 / 16** | 11.36% | 96.65% | 96.27% |
| 8 | **0 / 16** | 11.36% | 96.92% | 96.50% |

At depth 1, `small` initialization still learns, though slightly behind He and Xavier. At depth 3 it becomes unstable: the 7 successes all used learning rate 0.1, and even then one width-64 GELU run stayed at chance. At depths 5 and 8, none of the 32 `small`-init runs reached 90%.

![Small initialization versus He at depth 8](../controlled_study/figures/10_small_init_example.svg)

*Figure 26. Real run pair: depth 8, width 128, ReLU, SGD, learning rate 0.1. He reaches 92.18% validation accuracy in epoch 1 and finishes at 97.68%. `small` initialization remains at 11.36% for all 20 epochs.*

The **41** initialization-suite runs that never reached 90% are exactly the unsuccessful `small`-init runs: 9 at depth 3, 16 at depth 5 and 16 at depth 8.

### 4.6 Schedulers: decay helps final accuracy more than peak accuracy

All **216** scheduler-suite runs completed and reached ≥90% validation accuracy. The suite is therefore a comparison among already-trainable settings.

![Scheduler share reaching 97% final validation accuracy](../controlled_study/figures/11_scheduler_final97.svg)

*Figure 27. Share of configurations with epoch-20 validation accuracy ≥97%. Each bar has 36 runs.*

| Scheduler | Final ≥97% | Median final val. |
|---|---:|---:|
| Constant | 47 / 72 (65.3%) | 97.23% |
| Cosine | 58 / 72 (80.6%) | 97.48% |
| Step | **59 / 72 (81.9%)** | **97.50%** |

Paired against the matched constant-schedule run:

| Optimizer | Schedule vs constant | Pairs | Median delta | Pairs improved |
|---|---|---:|---:|---:|
| Adam | Step | 36 | **+0.31 pp** | 25 |
| Adam | Cosine | 36 | +0.27 pp | 26 |
| Momentum | Step | 36 | +0.12 pp | 22 |
| Momentum | Cosine | 36 | +0.19 pp | 23 |

The median gains are modest. The clearer change is the share of runs that finish at or above 97%. Step decay on Adam produced the study maximum of 98.14%.

![Constant versus step schedule](../controlled_study/figures/12_schedule_example.svg)

*Figure 28. Real run pair: Adam, depth 5, width 128, batch 256, initial learning rate 0.003. The two curves overlap through epoch 6. After the first step decay, the scheduled run finishes at 98.14%; the constant-rate run finishes at 97.24%.*

Late improvement is uncommon in this suite: only **20 / 216** effective learners still had clearly falling validation loss in epochs 16–20. That is consistent with schedules that reduce the step size before the last epochs. By contrast, **104 / 151** successful initialization-suite runs were still improving late, many of them at learning rate 0.01.

### 4.7 Late collapse is rare, and it is distinct from overfitting

Three recorded rows met the collapse rule: best validation accuracy ≥90%, then a final drop of at least 10 percentage points. Two of those rows are the **same** Momentum configuration, recorded once in the optimizer suite and once in the scheduler suite: depth 5, width 64, batch 64, learning rate 0.1, constant schedule. Best validation accuracy was 95.00% at epoch 8; from epoch 12 onward both training and validation accuracy fell to about 10%.

![Late collapse example](../controlled_study/figures/13_collapse_example.svg)

*Figure 29. Real patterns-suite run: depth 10, width 64, batch 256, learning rate 0.1, constant width, SGD. Validation accuracy reached 96.72% at epoch 17 and finished at 27.04%. Training accuracy also collapsed, from 99.18% to 26.22%.*

Because training and validation fell together, these collapses look like optimization failure rather than overfitting. Finite loss at earlier epochs did not guarantee a stable finish. The runner marked a failure only when loss became non-finite, so a collapse to chance can still appear as a completed run.

## 5. Possible explanations

### 5.1 Why increasing width lags, while the other shapes stay close

An increasing-width network starts with a narrow first hidden layer. After a 784-dimensional input, that first layer is a compression step. Even if a later layer is wide, the early representation has already passed through fewer units. The same peak-width label therefore refers to models of different capacity.

Increasing-width networks have a much smaller median parameter count, and their accuracy rises when peak width increases from 32 to 256. A remaining gap at width 256 shows that the early bottleneck still limits the network after capacity has increased.

Decreasing and bottleneck profiles keep a wide layer near the input, then narrow later. On MNIST, a wide first hidden layer already captures most of the useful structure, so later narrowing costs little. Constant width remains a strong simple baseline because it never creates that early bottleneck.

These profiles are unequal-sized models. A shape comparison needs the parameter count.

### 5.2 Why optimizer rankings depend on learning rate

Plain SGD applies the same learning rate to every parameter and keeps no velocity or second-moment estimate. A small rate such as 0.01 is too timid within 20 epochs, which matches SGD’s weaker median at that setting.

Momentum adds a velocity term. The same nominal learning rate then produces a larger effective step, so Momentum learns faster at 0.01–0.05. The same amplification also makes 0.3 easier to destabilize, matching the chance-level Momentum runs at 0.3 and the one non-finite Momentum failure.

Adam, AdamW and RMSprop rescale updates using running statistics of the gradient. Their working rates are therefore smaller, and the observed peak near 0.001 is the expected range. Because this optimizer suite used weight decay 0, Adam and AdamW had no decoupled-decay difference left to express, and the two algorithms produced identical scores.

Each method has a workable learning-rate band, and those bands do not coincide. A single mean per optimizer would hide these rate effects.

### 5.3 Why light dropout helps a little and heavy dropout hurts

MNIST MLP training in this grid already generalizes fairly well: the no-dropout mean gap is about 2 percentage points. A regularizer has limited room to improve validation accuracy.

Dropout 0.1 injects mild noise. Training accuracy falls slightly, validation accuracy can stay similar or rise a little, and the gap shrinks. That is the pattern in Figure 23.

Dropout 0.4–0.5 removes a large fraction of hidden units on every update. Effective capacity drops, and 20 epochs is too short for the remaining units to compensate. The gap still shrinks, mainly because training accuracy falls while validation accuracy also drops. The failed-to-reach-90% runs concentrate on depth 5, width 64: a smaller deep network has less spare width to lose.

Weight decay from 1e-5 to 1e-3 barely moves median accuracy. The already small gap, the short epoch budget, and Adam’s own adaptive updates keep weight decay from changing the outcome much.

### 5.4 Why `small` initialization fails as depth grows

With Normal initialization at standard deviation 0.01, each layer starts with very small weights. In a one-layer network, the signal can still grow during training, which matches the depth-1 `small`-init runs all reaching at least 90%.

In a deeper stack, repeated multiplication by small weights shrinks activations and gradients toward zero. Learning then stalls near chance, even when the loss remains finite. Depth 3 is the transition: a larger learning rate rescues some runs. Depths 5 and 8 do not recover within 20 epochs.

He and Xavier scale the initial variance by fan-in, so activations stay in a usable range at the start. Every He and Xavier run reached 90%, and ReLU, LeakyReLU, GELU and Tanh then differ only slightly. On this MNIST grid, initialization mattered far more than the choice among those four activations.

### 5.5 Why schedules improve the finish more than the peak

A constant learning rate keeps taking relatively large steps through epoch 20. Validation accuracy can still jitter late, so a run may peak above 97% and finish slightly below it.

Step decay halves the rate at epochs 7 and 14. Cosine annealing reduces the rate smoothly toward the end. Smaller late steps settle a network that has already learned the main pattern. That matches the higher share of ≥97% finishes, the modest median gains, and the example in Figure 28, where the two curves overlap until the first decay.

By epochs 16–20 the scheduled rates are already small, so late improvement is uncommon in the scheduler suite. In the initialization suite, many successful runs still used a constant rate of 0.01, so more of them were still improving at the end of 20 epochs.

### 5.6 Why a trained network can still collapse

The collapse examples learned quickly, then lost both training and validation accuracy. Training and validation fell together, so later updates pushed the weights into a bad region.

The collapse runs used learning rate 0.1, which is workable for many models in this study and still large enough to undo earlier progress. A deep or awkwardly conditioned network, or a rare unstable batch, can start that failure. The loss stayed finite, so the runner counted these jobs as completed even though the finish was unstable.

## 6. Cross-suite comparison and selected settings

The ranking below uses unique trained configurations. Some recipes were recorded in more than one suite; those repeats had the same validation accuracy, so each recipe is counted once. Training time is the median recorded time for that recipe.

**Estimated training memory** was not logged. It is computed as float32 storage for weights, gradients, optimizer state and a simple activation buffer:

- SGD: weights + gradients
- Momentum / RMSprop: those two tensors plus one optimizer buffer
- Adam / AdamW: those two tensors plus two optimizer buffers
- Activations: `2 × batch size × (784 + hidden units + 10)`

**Learning cost** uses recorded training seconds and the number of optimizer updates, `ceil(55,000 / batch size) × 20`.

A configuration is eligible for the value ranking when it completed, reached at least 90% best validation accuracy, did not collapse, and finished at or above 97%. The value score gives **45%** weight to final validation accuracy above 97%, and **55%** weight to lower cost. Cost itself is **35%** parameter count, **30%** training time, **20%** estimated memory and **15%** update count, each on a log scale inside the eligible pool.

![Accuracy versus parameter count](figures/19_accuracy_vs_parameters.svg)

*Figure 30. Unique completed runs that reached 90% and did not collapse. Orange markers are the selected settings in the tables below.*

![Accuracy versus training time](figures/20_accuracy_vs_time.svg)

*Figure 31. Same runs as Figure 30, plotted against recorded training time. Times depend on the machine used for the sweep.*

### 6.1 Best settings by suite

| Suite | Final val. | Depth / width | Batch / LR | Other settings | Parameters | Est. memory | Train time |
|---|---:|---|---|---|---:|---:|---:|
| Core | **98.58%** | 2 / 1024 | 16 / 0.2 | constant, SGD | 1,863,690 | 14.57 MB | 61.39 s |
| Patterns | 98.12% | 5 / 256 | 64 / 0.1 | decreasing, SGD | 313,770 | 3.17 MB | 27.44 s |
| Optimizers | 98.06% | 1 / 128 | 64 / 0.3 | constant, SGD | 101,770 | 1.23 MB | 12.18 s |
| Regularization | 97.98% | 3 / 128 | 128 / 0.001 | Adam, dropout 0.1, weight decay 1e-5 | 134,794 | 3.21 MB | 14.18 s |
| Initialization / activation | 97.82% | 3 / 128 | 128 / 0.1 | Xavier, LeakyReLU, SGD | 134,794 | 2.18 MB | 10.16 s |
| Schedulers | 98.14% | 5 / 128 | 256 / 0.003 | Adam, step decay | 167,818 | 5.36 MB | 8.67 s |

### 6.2 Highest final validation accuracy

| Rank | Final val. | Depth / width | Batch / LR | Parameters | Est. memory | Train time | Updates |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | **98.58%** | 2 / 1024 | 16 / 0.2 | 1,863,690 | 14.57 MB | 61.39 s | 68,760 |
| 2 | 98.54% | 5 / 1024 | 32 / 0.1 | 5,012,490 | 39.69 MB | 56.75 s | 34,380 |
| 3 | 98.50% | 2 / 1024 | 64 / 0.5 | 1,863,690 | 15.61 MB | 14.67 s | 17,200 |
| 4 | 98.48% | 1 / 1024 | 64 / 1.0 | 814,090 | 7.10 MB | 13.68 s | 17,200 |
| 5 | 98.48% | 2 / 1024 | 32 / 0.2 | 1,863,690 | 14.91 MB | 33.84 s | 34,380 |

All five are Core SGD networks with constant width. Width 1024 dominates the accuracy peak.

### 6.3 Combined ranking: accuracy, memory, learning cost and parameter count

| Role | Final val. | Depth / width | Batch / LR | Recipe | Parameters | Est. memory | Train time | Updates |
|---|---:|---|---|---|---:|---:|---:|---:|
| Best accuracy | **98.58%** | 2 / 1024 | 16 / 0.2 | Core, SGD, constant LR | 1,863,690 | 14.57 MB | 61.39 s | 68,760 |
| Best value | 98.28% | 1 / 256 | 64 / 0.5 | Core, SGD, constant LR | 203,530 | 2.07 MB | 13.40 s | 17,200 |
| Fastest ≥98% | 98.08% | 1 / 512 | 512 / 1.0 | Core, SGD, constant LR | 407,050 | 8.21 MB | **1.71 s** | 2,160 |
| Smallest ≥98% | 98.06% | 1 / 100 | 16 / 0.2 | Core, SGD, constant LR | **79,510** | **0.72 MB** | 48.85 s | 68,760 |
| Best controlled-suite result | 98.14% | 5 / 128 | 256 / 0.003 | Adam, step decay | 167,818 | 5.36 MB | 8.67 s | 4,300 |
| Compact ≥98% | 98.06% | 1 / 128 | 64 / 0.3 | Optimizers suite, SGD | 101,770 | 1.23 MB | 12.18 s | 17,200 |

The best-value network is **0.30 percentage points** below the accuracy peak, with about **89% fewer parameters**, **86% less estimated memory** and **4.6× less training time**. The fastest ≥98% run trades another 0.20 percentage points for a 1.71-second finish. The smallest ≥98% run uses the fewest parameters and the least estimated memory, but batch 16 makes it slow.

### 6.4 Best-value ranking

| Rank | Value score | Final val. | Depth / width | Batch / LR | Recipe | Parameters | Est. memory | Train time |
|---:|---:|---:|---|---|---|---:|---:|---:|
| 1 | **0.712** | 98.28% | 1 / 256 | 64 / 0.5 | Core, SGD | 203,530 | 2.07 MB | 13.40 s |
| 2 | 0.709 | 98.18% | 1 / 256 | 128 / 0.5 | Core, SGD | 203,530 | 2.58 MB | 7.42 s |
| 3 | 0.707 | 98.08% | 1 / 512 | 512 / 1.0 | Core, SGD | 407,050 | 8.21 MB | 1.71 s |
| 4 | 0.707 | 98.48% | 1 / 1024 | 64 / 1.0 | Core, SGD | 814,090 | 7.10 MB | 13.68 s |
| 5 | 0.700 | 98.14% | 5 / 128 | 256 / 0.003 | Adam, step decay | 167,818 | 5.36 MB | 8.67 s |
| 6 | 0.695 | 98.04% | 1 / 256 | 256 / 1.0 | Core, SGD | 203,530 | 3.60 MB | 3.86 s |
| 7 | 0.694 | 98.06% | 3 / 128 | 256 / 0.003 | Adam, step decay | 134,794 | 4.36 MB | 6.64 s |
| 8 | 0.691 | 98.02% | 1 / 128 | 128 / 0.5 | Core, SGD | 101,770 | 1.68 MB | 7.44 s |

A one-hidden-layer network of width 256 is the most balanced setting in this study: high accuracy, modest size, and a short training run. Wider or deeper Core networks can still add a few tenths of a percentage point, at a clear cost in parameters, memory and time.

## 7. Limitations and next experiments

- **No independent test evaluation:** all reported performance is validation performance; repeated selection from 7,644 runs may favor validation-set-specific winners.
- **One seed:** no confidence intervals over independent training runs.
- **20 epochs, not a fixed update count:** especially important for batch-size conclusions, and for weak or heavily regularized models that may still have been improving.
- **One dataset and fully connected networks:** the Core grid uses plain SGD and constant width; the extra suites stay inside moderate ranges.
- **Narrow controlled grids:** those suites isolate factors inside a moderate range; they do not map extreme depth, width or learning-rate boundaries.
- **Conditional gap and overfitting analyses:** restricting to successful learners can introduce selection bias.
- **No direct mechanism instrumentation:** gradient, weight and activation norms were not recorded.
- **Estimated memory:** training memory was not logged; the ranking uses a float32 storage estimate.
- **Hardware-dependent time:** recorded seconds compare runs from this sweep, not a deployment benchmark.
- **Operational thresholds:** ≥90%, ≥97%, and the late-loss criteria are analysis choices.

**Next:** repeat selected configurations across 3–5 seeds; extend undertrained configurations to 50–100 epochs; compare fixed optimizer-step budgets; compare pattern profiles at matched parameter counts; evaluate the selected finalists once on the untouched MNIST test set.

## 8. Data provenance and reproduction

This report was computed from the completed experiment's `summary.csv` and `epoch_history.csv`. These **large raw result files are not committed here**. The committed [`metrics/figure_data.json`](metrics/figure_data.json) contains the original Core chart aggregates. [`metrics/combined_figure_data.json`](metrics/combined_figure_data.json) contains the comparison-chart values and ranking records. Controlled-suite chart aggregates remain in [`../controlled_study/metrics/figure_data.json`](../controlled_study/metrics/figure_data.json).

Expected local files:

```text
01-neural-network-foundations/
  outputs/hyperparameters/comprehensive/full_2026/
    summary.csv
    epoch_history.csv
```

The SVG figures render directly in GitHub Markdown. Core and comparison figures are in [`figures/`](figures/). Controlled-suite figures are in [`../controlled_study/figures/`](../controlled_study/figures/).
