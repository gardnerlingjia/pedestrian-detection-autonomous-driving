# Experimental Results

The model was developed and evaluated through a series of controlled experiments on a BDD100K subset.

The final model documented in this Model Card corresponds to the best-performing configuration identified during these experiments:

**C3 – Faster R-CNN with pedestrian oversampling**

Key characteristics:

- Faster R-CNN with MobileNetV3-Large FPN backbone
- Transfer learning from pretrained weights
- Pedestrian/rider oversampling enabled
- 5 training epochs
- Full dataset (1,959 images)
- SGD optimizer with cosine learning-rate decay

## Final Validation Performance

### All Classes

| Metric | Value |
|---------|---------|
| mAP | 19.58% |
| Precision | 65.47% |
| Recall | 17.64% |
| Overall Score | 36.4 |

### Pedestrian-Focused Evaluation

| Metric | Value |
|---------|---------|
| mAP | 22.05% |
| Precision | 58.49% |
| Recall | 11.19% |
| Overall Score | 37.2 |

## Baseline Comparison

Compared with the provided baseline detector:

| Metric | Baseline | Final Model |
|---------|---------|---------|
| All-class mAP | 6.09% | 19.58% |
| Pedestrian mAP | 3.36% | 22.05% |
| Pedestrian Recall | 4.33% | 11.19% |

The final model substantially improves detection quality, particularly for pedestrian detection, which was the primary optimization target.

## Experiment Documentation

Additional experiments, ablation studies, benchmark comparisons, loss curves, controlled oversampling studies, architecture comparisons, and future experiment plans are documented separately in:

```text
experiment_summary_2026-07-06.md