# Inside the experiment

[Back to RegionBDA](../README.md) · [Data dictionary](../data/README.md)

## From pairs to teaching points

ScoNe-NLI asks whether a premise entails a hypothesis when the scope of negation changes. We used the binary entailment/neutral task. The experiment used 4,380 training examples, 816 development examples and 300 calibration examples from a separate 816-example pool. The official test split has 200 contrast sets of six examples each.

1. Pair structurally compatible training inputs with opposite labels. Keep paths for which the teacher gets both endpoints right. The stored training pool starts here.
2. Interpolate the two word-embedding sequences in each model’s own space, using the same fraction $t=j/64$ in both spaces. The teacher has hidden size 768 and the student 256.
3. Compare the initial FP32 student with its per-channel INT8 version. At each of the 65 locations, record whether their class predictions differ.
4. Rank training paths by disagreement. Of 186 eligible paths, 146 had a nonzero score. Select the first 38 (20% rounded up). Resolve equal scores by ascending path ID.
5. Allocate nine positions per selected path, giving 342 positions. Reuse this selection for the subsequent per-tensor and per-channel comparisons.

For indicators $I_j$ of different class predictions at each sampled point, the score is

$$
D = \frac{I_0/2 + \sum_{j=1}^{63} I_j + I_{64}/2}{64}.
$$

The half weights implement trapezoidal integration. The score describes sampled disagreement along this particular line. Its value depends on the chosen endpoints and grid resolution. The intermediate points have no verified semantic labels.

### How the methods differ

| Method | Path ranking | Position rule |
|---|---|---|
| CE Recovery | No auxiliary paths | Cross-entropy on real inputs only |
| Teacher Region Matched | Mean of $\exp(-\lvert z_1^T - z_0^T\rvert)$ over the grid | Regular |
| BDA Region | Student FP32/INT8 disagreement | Regular |
| BDA Focused | Same paths as BDA Region | Focused |

Regular positions use the nearest grid indices to 0.1, 0.2, …, 0.9. The focused rule reserves indices 6, 32 and 58 for coverage. It then chooses up to three disagreement points, each as far as possible from the nearest existing choice. Next it uses grid neighbors where either prediction changes beside a disagreement. Remaining positions come from the regular grid. Ties favor the smaller index.

For example, path 121 uses **6, 32, 58, 38, 52, 11, 26, 4, 9** in selection order. The [replay](../regionbda/results.py) checks the entire ordered list against the training log before printing results.

### Recovery and export

The teacher and the student's word-embedding table stayed frozen during recovery. Each batch used supervised cross-entropy on 32 real examples (or a smaller final batch). KD runs also used four auxiliary positions per step. The loss combined real-example cross-entropy with a teacher-to-student KL term.

$$
L = L_{CE} + 0.1 T^2 D_{KL}(p_{teacher} \parallel p_{student}), \qquad
p=\mathrm{softmax}(z/T),\quad T=2.
$$

For two classes, a single logit difference determines each distribution. The [binary loss implementation](../regionbda/selection.py) evaluates the initial, unweighted KD term at the selected positions. That calculation uses fixed pre-recovery logits. It cannot reconstruct the changing loss during optimization.

Each recovery run used two epochs, 274 AdamW steps, a learning rate of 0.00002, weight decay 0.01 and 10% warmup. We used ONNX static post-training quantization for selected MatMul/Gemm operators with 8-bit weights and activations. Embeddings and some other operators stayed in FP32. The recovery model retained the student architecture.

## Which choice helped?

Official test accuracy (%) by recovery seed, per-tensor weights.

| Seed | CE | Teacher matched | BDA Region | BDA Focused |
|---|---:|---:|---:|---:|
| 42 | 78.58 | 79.08 | 80.83 | **81.08** |
| 43 | 78.75 | 80.00 | **81.58** | 81.50 |
| 44 | 78.67 | 77.75 | 79.67 | **82.42** |
| Mean | 78.67 | 78.94 | 80.69 | **81.67** |

CE and Focused differ in both auxiliary supervision and selection. The teacher-matched comparison isolates the ranking change while retaining regular positions. Comparing Region to Focused isolates placement. Their paired differences were +0.25, −0.08 and +2.75 percentage points (sample SD 1.55). Seed 44 accounts for most of that gain.

With per-channel weights, mean accuracies were 78.33%, 78.75%, 80.47% and 81.42%, respectively. These runs reuse the recovered FP32 models.

## What does the reference change?

The initial student defines the same three high-disagreement test paths for every method (IDs 1, 8, 10). These test paths are separate from the training paths. Recovered INT8 traces here use per-tensor weights.

| Mean disagreement | CE | Focused |
|---|---:|---:|
| Recovered FP32 vs. its INT8, top 3 | 36.02% | 21.18% |
| Recovered FP32 vs. its INT8, all 14 | 18.27% | 16.59% |
| Initial FP32 vs. recovered INT8, all 14 | 19.55% | 26.36% |
| Initial FP32 vs. recovered FP32, all 14 | 12.56% | 18.02% |

Only 14 paths from a single family met the test path criteria. The original team viewed the official test set during earlier exploration, so the results should be treated as exploratory. Only the recovery seed varied. Development-set harmful flips did not consistently improve. The experiment cannot establish statistical significance or transfer to other tasks.

## Device checks

The NVIDIA Jetson Nano ran ONNX Runtime 1.10.0 on the ARM Cortex-A57 CPU with two threads, batch size one and sequence length 64. Each fresh process measured model-only inference after 20 warm-ups for 200 trials. We report the median across three rounds for each measurement. Peak RSS includes the interpreter, runtime and model.

The separate diagnostic used 30 development inputs on x86-64 (ORT 1.20.1) and Nano (ORT 1.10.0). With graph optimization set to All, the per-tensor focused model agreed on 30/30 class predictions, yet the maximum absolute logit difference was 0.193379 and numerical tolerance failed (absolute and relative tolerances 0.01). The per-channel focused model agreed on 29/30 predictions. CPU architecture and runtime version changed together. These checks cannot isolate either cause or establish device accuracy on the full test split.
