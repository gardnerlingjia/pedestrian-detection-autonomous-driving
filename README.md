# Pedestrian / Object Detection — Autonomous Driving ML Engineering Project

This project demonstrates a PyTorch object-detection workflow for street-scene perception, developed as part of a team ML engineering project.

## Focus

- Faster R-CNN with MobileNetV3 backbone
- Pedestrian and road-object detection
- Clean and repaired-data training workflows
- Pedestrian/rider oversampling strategy
- Training experiment comparison across baseline, C2 and C3
- MLflow-based experiment evaluation
- CPU/GPU latency benchmarking
- Video inference with bounding-box visualization
- Model footprint and runtime evaluation
- Trade-off between detection performance and computational efficiency

## Training Strategy

The experiments investigated how data quality and training strategy affect pedestrian detection.

C2 used the cleaned dataset as a controlled training experiment.

C3 extended this approach using repaired/confirmed data and pedestrian oversampling to increase the model's exposure to underrepresented pedestrian examples.

The final model decision is based not only on mAP50, but also on inference latency and model footprint.

## Model Evaluation

The project evaluates candidate architectures using:

- mAP50
- Pedestrian detection performance
- CPU inference latency
- GPU inference latency
- Model size / footprint

A lightweight SSDLite + MobileNetV3 architecture was also considered as an efficiency-oriented alternative to Faster R-CNN.

## Autonomous Driving Relevance

The project demonstrates the ML engineering workflow from:

Data → Training → Evaluation → Benchmarking → Video inference

The final objective is to identify a model that provides a practical balance between perception performance and computational efficiency for autonomous-driving applications.

## Repository Structure

- `src/` — training and inference code
- `results/` — experiment results and trained models
- `documents/` — project documentation and presentation
- `experiment_summary_2026-07-06.md` — experiment documentation
- `requirements.txt` — project dependencies

## Note

Dataset and model binaries may be excluded from parts of the repository due to size and licensing constraints.