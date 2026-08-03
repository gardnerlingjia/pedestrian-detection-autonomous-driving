# Pedestrian / Object Detection Project

A hands-on exercise: train an object-detection model on a limited slice of the
[BDD100K](https://bdd-data.berkeley.edu/) driving dataset, then have it scored
by an independent benchmark.

# ML Pipeline

This project is organized as a modular machine learning pipeline with three main components: `split`, `training`, and `inference`. The pipeline uses Hydra for configuration, so each stage can be run independently from the command line while sharing a common configuration structure. The repository layout shown below reflects the current project structure from the provided folder view, excluding folders marked in red that are not part of the repository. [1]

## Tools and Hardware
GitHub(code base) --> Hydra(Experiments Sweeps) --> MLFlow(Local Device: Tracking, Experiments and Model versioning) --> Dagshub (MLFlow Remote Mirroring)
DagsHub: https://dagshub.com/kunalchandmare/ped_detect.mlflow (current State of experiments)
Hardware used for Training:
CPU: Intel i7-12800H 14 Cores
GPU: NVIDIA RTX A2000 8Gb 
RAM: 32 Gb 
### Required
Python 3.12 and refer to requirement.txt for dependencies


## Project structure

```text
ml-project-grp-3-berlin-pedestrian-detection-assignment/
├── clean_data/
├── documents/
├── logs/
├── mlruns/
├── models/
├── multirun/
├── outputs/
├── results/
├── shared/
├── src/
│   ├── data_augmentation/
│   ├── data_ingestion/
│   ├── inference/
│   ├── split/
│   └── training/
├── Students/
├── tools/
├── videos/
├── .gitattributes
└── .gitignore
```

## Pipeline components

### `split`
The `split` component is responsible for data preparation and preprocessing. This stage is used to organize raw data, prepare clean input datasets, and create train/validation/test splits before model training.

### `training`
The `training` component handles model training. This stage reads the prepared data, loads the configured training parameters, trains the model, and stores checkpoints, logs, and metrics.

### `inference`
The `inference` component is used to test the best trained model on new inputs such as videos or images. This stage loads the selected checkpoint, runs prediction, and saves output artifacts for review.

## Repository folders

- `clean_data/` stores processed or cleaned datasets ready for pipeline use.
- `documents/` contains project documentation and supporting material.
- `logs/` stores run-time logs generated during experiments or pipeline execution.
- `models/` stores trained models and checkpoints.
- `multirun/` contains Hydra multirun outputs when launching multiple experiment configurations.
- `results/` contains inference outputs and generated annotated videos.
- `shared/` contains shared utilities, constants, and reusable helpers across components.
- `src/` contains the main source code for the pipeline. [1]
- `tools/` contains shared tools which are useful for supporting features such as benchmark and mirroring in dagshub.

## Source modules

Inside `src/`, the main modules are:

- `data_augmentation/` for augmentation-related logic (Not in Use).
- `data_ingestion/` for loading and preparing source data (Not in Use).
- `inference/` for model prediction and evaluation on new data.
- `split/` for dataset splitting and preprocessing stages.
- `training/` for model fitting, checkpointing, and training logic. [1]

## Configuration

All pipeline parameters are centralized in `params.yaml`. This file contains the default configuration for the project, including data settings, training hyperparameters, inference options, and stage-specific values.

Hydra is used to select which stage to run and to override parameters at execution time. This makes it easy to reuse the same pipeline structure while changing only the required settings.

## Running the pipeline

A single stage can be launched by selecting it through Hydra from the command line.

### Run whole pipeline

```bash
python main.py main.steps=all

### Run data processing

```bash
python main.py main.steps=split
```

### Run training

```bash
python main.py main.steps=training
```

### Run inference

```bash
python main.py main.steps=inference
```

## Parameter overrides

Default values are defined in `params.yaml`, and Hydra allows overrides directly from the command line.

Example:

```bash
python main.py main.steps=training training.epochs=20 training.learning_rate=0.001
```

This makes experiments reproducible and easier to manage because pipeline behavior is controlled through configuration rather than hard-coded changes.

## Typical workflow

1. Run `split` to prepare and structure the dataset.
2. Run `training` to train the model and save the best checkpoint.
3. Run `inference` to evaluate the best model on new data.

## Model architecture
The model architecture is defined in `src/training/train_model.py`. It can be modified to experiment with different architectures, loss functions, or training strategies. The current implementation uses a Faster R-CNN
<img src="documents/images/model_architecture.png" alt="Faster R-CNN Architecture" width="600"/>>



## Notes

- `split` covers data preparation tasks.
- `training` covers model fitting and validation.
- `inference` covers prediction using the selected trained model.
- Hydra-style execution allows each component to run independently.
- `params.yaml` is the central argument configuration file for the pipeline.
