# MLflow to DagsHub sync guide

This project logs local MLflow metadata to `mlflow.db` and artifacts to `mlruns/`.
Use the Python sync command below to export those local runs and sync them to the
DagsHub MLflow server:

```text
https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow
```

## 1. Install dependencies

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
python -m pip install -r requirements-mlflow-export.txt
```

## 2. Set DagsHub credentials

Create a DagsHub access token and set it in the same terminal where you run the
sync command.

```bat
set "MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>"
```

Optional overrides:

```bat
set "MLFLOW_TRACKING_URI=https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow"
set "MLFLOW_TRACKING_USERNAME=kunalchandmare"
```

Do not commit tokens to Git.

## 3. Run the sync

```bat
python tools\mlflow_export_import_compat.py sync-dagshub
```

This command automatically:

1. starts a local MLflow server over `mlflow.db` and `mlruns/`
2. exports local experiments and model metadata to `mlflow-export-fixed`
3. verifies DagsHub write access
4. imports runs/artifacts idempotently using source-run tags
5. registers model versions on DagsHub from imported run artifacts
6. stops the local MLflow server it started

## Useful commands

Sync only one experiment by name:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --experiments pipeline_construct
```

Sync multiple experiments by name:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --experiments pipeline_construct,dev
```

Check DagsHub write access only:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --preflight-only
```

Only export local MLflow data:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --export-only
```

Import an already-created `mlflow-export-fixed` folder:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --import-only
```

Skip model registration:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --skip-register-models
```

Register all exported model versions instead of only the latest:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --all-model-versions
```

Clean the previous duplicate-run situation where DagsHub had 23 tagged runs and
23 old untagged duplicate runs:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --import-only --cleanup-duplicates --expected-tagged-count 23 --expected-untagged-count 23
```

## Verify in DagsHub

After sync, open the DagsHub MLflow UI and check:

- experiments such as `dev` and `pipeline_construct`
- imported runs, params, metrics, and artifacts
- registered model `frcnn_mobilenet`

You can also verify from the terminal:

```bat
python -c "import mlflow; print(mlflow.get_tracking_uri()); print([(e.experiment_id, e.name) for e in mlflow.search_experiments()])"
```

## Troubleshooting

### 403 on `/api/2.0/mlflow/runs/create`

DagsHub rejected write access. Check:

- `MLFLOW_TRACKING_PASSWORD` is a DagsHub access token, not a Git password
- `MLFLOW_TRACKING_USERNAME` matches the DagsHub token owner
- the user has write access to `kunalchandmare/pedestrian_detection`

Run this to confirm write access:

```bat
python tools\mlflow_export_import_compat.py sync-dagshub --preflight-only
```

### Duplicate runs

The sync command is idempotent when source tags are present. If older imports
created duplicate untagged runs, use the guarded cleanup command shown above.

### Preflight experiments

Current preflight checks use the existing `Default` experiment and delete the
temporary test run immediately, so they should not create `_mlflow_import_preflight`
experiments anymore.

If old preflight experiments already exist, inspect them first:

```bat
python tools\mlflow_export_import_compat.py cleanup-preflight
```

Then soft-delete them if the dry run looks correct:

```bat
python tools\mlflow_export_import_compat.py cleanup-preflight --delete
```

