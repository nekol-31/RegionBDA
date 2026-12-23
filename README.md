# RegionBDA

**Where should a teacher guide a compact Transformer before INT8 deployment?**

Two sentences can keep their labels after quantization even when the model changes its mind between them. On **142 of 186** eligible training paths, FP32 and INT8 both classified the endpoints correctly but disagreed somewhere in between. RegionBDA uses those changes to decide where to spend a limited knowledge distillation budget.

On ScoNe-NLI, the focused method reached **81.67%** mean per-tensor INT8 accuracy, up from **78.67%** with cross-entropy recovery. On a Jetson Nano CPU, the two INT8 models took **26.58 ms** and **26.51 ms** respectively. The selection step runs during training and adds no layers at inference.

[Run locally](#run-locally) · [How it works](docs/experiment.md) · [Data guide](data/README.md) · [한국어](docs/ko.md)

![Training path 121. Orange marks disagreements between FP32 and INT8. Diamonds compare nine regular and nine focused teaching locations.](docs/path.svg)

*The highest-scoring training path. Each column is one interpolation point. The two models agree at both endpoints, yet disagree across 29.69% of this sampled path.*

## My contribution

I proposed looking for **regions where quantization changes predictions**, including regions between correctly classified inputs, and using the teacher to guide the student there. The comparison I wanted to make was simple. With nine teaching points per path, does their placement matter?

This is my portfolio edition of a two-person Embedded AI project at Chung-Ang University (Team 9, 2026). We conducted the experiments as a team. This repository packages the selection algorithm, recorded outcomes and an offline visual walkthrough.

## Run locally

From the repository root, use Python 3.10+ with the standard library. No GPU, model downloads or credentials are required.

```bash
python -m regionbda
python -m regionbda.explore
python -m unittest discover -s tests -v
```

1. **Check the run.** The first command ranks 186 recorded training paths and checks all 342 selected positions against the original log, in order. It then calculates accuracy, harmful flips, path disagreement and CPU timing summaries.
2. **Explore the paths.** Open the generated `paths.html` locally. Move the slider through the 38 selected paths to see how focused and regular positions differ.
3. **Check the implementation.** Tests cover endpoint weighting, tie breaking, the distillation loss, both quantization recipes, the figure and device measurements.

The code starts from recorded predictions and measurements. It does not retrain BERT, export ONNX models or rerun the hardware benchmarks.

## What changed after quantization?

We used BERT-base as the teacher and BERT-Mini as the student. All four methods started from the same student. Each recovery run used 274 optimizer steps. The three distillation methods used 38 paths with nine teaching points each.

| Recovery method | FP32 accuracy | INT8 accuracy ± SD | Accuracy loss | Harmful flips |
|---|---:|---:|---:|---:|
| Cross-entropy only | 80.89% | 78.67% ± 0.08 | 2.22 pp | 4.33% |
| Teacher Region Matched | 80.72% | 78.94% ± 1.13 | 1.78 pp | 4.17% |
| BDA Region | 81.69% | 80.69% ± 0.97 | 1.00 pp | 3.40% |
| **BDA Focused** | **81.83%** | **81.67% ± 0.68** | **0.17 pp** | **2.45%** |

*Official ScoNe-NLI test split, 1,200 examples. Per-tensor weights, partial W8A8. Means and sample SD across recovery seeds 42–44. The harmful flip rate uses each model’s FP32-correct examples as its denominator.*

**Path choice gave the steadier gain.** Keeping regular positions but changing the ranking from teacher proximity to student disagreement improved accuracy in all three runs (+1.75 percentage points on average). Focusing the positions added 0.97 points on average, with a small reversal on seed 43. [See the individual runs](docs/experiment.md#which-choice-helped).

**A smaller quantization gap can coexist with a changed classifier.** Across 14 test paths, the focused student disagreed less with its own FP32 version than the baseline did (16.59% vs. 18.27%). Against the *initial* FP32 student, disagreement grew from 19.55% to 26.36%. These measurements support a narrower claim about robustness to quantization. Global boundary preservation remains unproven.

## Jetson Nano deployment

| Seed 42 · CPU | Median latency | P95 | Peak process RSS |
|---|---:|---:|---:|
| BDA Focused FP32 | 34.34 ms | 35.37 ms | 132.44 MiB |
| Cross-entropy INT8 | 26.51 ms | 27.42 ms | 115.15 MiB |
| BDA Focused INT8 | 26.58 ms | 26.76 ms | 115.43 MiB |

Quantizing the focused model cut median latency by 22.6% relative to its own FP32 version. The baseline and focused INT8 models had similar latency. On 30 separate development probes, the focused per-tensor model matched all host class predictions despite logit differences. [Device setup and limitations](docs/experiment.md#device-checks)

## Code and evidence

- [Selection and binary KD](regionbda/selection.py) implements the 65-point score and the nine-position allocation.
- [Metric calculations](regionbda/results.py) separates training selection, test evaluation and device timing.
- [Experiment notes](docs/experiment.md) document the controls, test exposure and limits of the evidence.
- [Recorded data](data/) contains numeric traces, outcome counts and timing rounds. Raw sentences, model checkpoints and private notebook outputs are excluded.
