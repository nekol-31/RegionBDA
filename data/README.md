# Recorded data

[Project](../README.md) · [Methods](../docs/experiment.md)

The CSV files are reduced exports of the project’s original training analysis, final evaluation and Jetson Nano benchmark. The replay reads them locally. All path IDs are zero-based and local to their split.

| File | Rows | Contents |
|---|---:|---|
| [train_paths.csv](train_paths.csv) | 186 | Teacher-eligible paths, initial FP32 and per-channel INT8 class strings and a flag for four correct endpoint decisions |
| [recorded_slots.csv](recorded_slots.csv) | 342 | Original BDA Focused allocation order, used only as an answer key |
| [slot_gaps.csv](slot_gaps.csv) | 342 | Initial FP32 student and teacher logit gaps at recorded training positions |
| [outcomes.csv](outcomes.csv) | 24 | Counts from paired argmax predictions on 1,200 labeled test examples for each seed, method and weight recipe |
| [test_paths.csv](test_paths.csv) | 182 | 14 initial path pairs plus 14 × 4 methods × 3 recovery seeds. Initial INT8 uses per-channel weights. All recovered INT8 traces use per-tensor weights. |
| [nano.csv](nano.csv) | 18 | Six models × three rounds, with median latency, P95 and peak process memory |

Read each prediction column as a **string**, preserving initial zeros. Character j gives the predicted class at j/64. A positive logit gap (class 1 minus class 0) gives class 1. Ties go to class 0. The training trace export omits input text and endpoint labels. The flag all_endpoints_correct comes from the original training audit. It equals 1 if both endpoints were correct in both precisions.

For each outcome row let B, H, R and W denote both correct, harmful flips, recovered predictions and both wrong. Then N = B + H + R + W.

- FP32 accuracy = (B + H) / N
- INT8 accuracy = (B + R) / N
- Accuracy loss = 100 × (H − R) / N percentage points
- Harmful flip rate = H / (B + H)

For seed 42 CE per-tensor, 38 correct predictions were lost and 17 errors were corrected. Net loss was 21/1,200, or 1.75 percentage points. The harmful flip rate was 38/964, or 3.94%. Aggregate results average each rate across seeds.

The training run used the BERT-base teacher and BERT-Mini student on ScoNe-NLI ([dataset description](https://aclanthology.org/2023.acl-short.154/)). The archive excludes source sentences, model weights, identifying information from logs and raw notebooks.
