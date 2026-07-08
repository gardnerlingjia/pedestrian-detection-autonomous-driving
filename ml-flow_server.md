# MLflow export/import guide for this project

This guide explains how to export the local MLflow tracking data from this
project and import it into the DagsHub MLflow remote server.

The project stores local MLflow metadata in:

```text
mlflow.db
```

and local artifacts in:

```text
mlruns/
```

The DagsHub MLflow tracking URI used for project is:

```text
https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow
```

## 1. Install export/import dependencies

From the project root:

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
python -m pip install -r requirements-mlflow-export.txt
```

This installs:

- `mlflow==3.12.0`
- `mlflow-export-import==1.2.0`
- `tabulate`

## Recommended automation: Python sync command

The most reliable automation for this project is the Python command below. It is
cross-platform and avoids Bash/PowerShell path differences:

```bat
set "MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>"
python tools\mlflow_export_import_compat.py sync-dagshub
```

Useful modes:

```bat
REM Only verify DagsHub credentials and write permissions
python tools\mlflow_export_import_compat.py sync-dagshub --preflight-only

REM Only export local MLflow data
python tools\mlflow_export_import_compat.py sync-dagshub --export-only

REM Import an existing export directory to DagsHub
python tools\mlflow_export_import_compat.py sync-dagshub --import-only

REM Cleanup the old 23 untagged duplicate runs if DagsHub shows 46 total runs
python tools\mlflow_export_import_compat.py sync-dagshub --import-only --cleanup-duplicates --expected-tagged-count 23 --expected-untagged-count 23
```

The command runs the complete safe flow:

1. Start a local MLflow server over `mlflow.db` and `mlruns/`.
2. Export local experiments/models to `mlflow-export-fixed`.
3. Run a DagsHub preflight write test.
4. Import runs/artifacts idempotently with source tags.
5. Register model versions on DagsHub from imported run artifacts.

## Optional: automated Bash script

Instead of running every step manually, you can use the Bash script:

```bash
export MLFLOW_TRACKING_PASSWORD="<your_dagshub_token>"
bash tools/sync_mlflow_to_dagshub.sh
```

Useful modes:

```bash
# Print what would run without changing MLflow/DagsHub
bash tools/sync_mlflow_to_dagshub.sh --dry-run

# Only verify DagsHub credentials and write permissions
bash tools/sync_mlflow_to_dagshub.sh --preflight-only

# Only export local MLflow data
bash tools/sync_mlflow_to_dagshub.sh --export-only

# Import an existing export directory to DagsHub
bash tools/sync_mlflow_to_dagshub.sh --import-only

# Cleanup the old 23 untagged duplicate runs if DagsHub shows 46 total runs
bash tools/sync_mlflow_to_dagshub.sh --import-only --cleanup-duplicates --expected-tagged-count 23 --expected-untagged-count 23
```

The script runs the same safe flow documented below:

1. Start a local MLflow server over `mlflow.db` and `mlruns/`.
2. Export local experiments/models to `mlflow-export-fixed`.
3. Run a DagsHub preflight write test.
4. Import runs/artifacts idempotently with `--import-source-tags`.
5. Register model versions on DagsHub from imported run artifacts.

## 2. Start a local MLflow HTTP server

For registered-model export, do **not** export directly from the SQLite URI.
Start a local MLflow server in front of the local `mlflow.db` instead.

Open terminal 1:

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
mlflow server --backend-store-uri sqlite:///C:/Data/Repos/ml-project-grp-3-berlin-pedestrian-detection-assignment/mlflow.db --default-artifact-root file:///C:/Data/Repos/ml-project-grp-3-berlin-pedestrian-detection-assignment/mlruns --host 127.0.0.1 --port 5000
```

Keep this terminal running.

Open the UI in a browser:

```text
http://127.0.0.1:5000
```

## 3. Export local experiments and registered models

Open terminal 2:

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
set "MLFLOW_TRACKING_URI=http://127.0.0.1:5000"
python tools\mlflow_export_import_compat.py export-all --output-dir mlflow-export-fixed
```

Use the project wrapper above instead of raw `export-all`. It applies runtime
compatibility fixes for `mlflow-export-import==1.2.0` on Windows and MLflow 3.x,
without editing `.venv\Lib\site-packages`.

## 4. Validate the export

Check that experiments exported:

```bat
dir mlflow-export-fixed\experiments
```

Check that registered models exported:

```bat
type mlflow-export-fixed\models\models.json
```

The model export is healthy when `models.json` contains:

```json
"num_failed_models": 0
```

For this project, a successful full export should include:

- experiments under `mlflow-export-fixed\experiments`
- registered model metadata under `mlflow-export-fixed\models`
- model `frcnn_mobilenet` if it exists in the local registry

## 5. Configure DagsHub credentials

Create a DagsHub access token in DagsHub, then set environment variables in the
same terminal where you will import.

Do **not** commit tokens to Git.

```bat
set "MLFLOW_TRACKING_URI=https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow"
set "MLFLOW_TRACKING_USERNAME=kunalchandmare"
set "MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>"
```

Verify that Python can see the DagsHub tracking URI:

```bat
python -c "import mlflow; print(mlflow.get_tracking_uri()); print([e.name for e in mlflow.search_experiments()])"
```

Before importing, run a write-permission preflight check:

```bat
python tools\mlflow_export_import_compat.py preflight --write-test
```

If this fails with `403` on `/api/2.0/mlflow/runs/create`, DagsHub is rejecting
write access for the current credentials. Check that:

- `MLFLOW_TRACKING_URI` points to the correct repo:
  `https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow`
- `MLFLOW_TRACKING_USERNAME` is the DagsHub user that owns or can write to the repo
- `MLFLOW_TRACKING_PASSWORD` is a DagsHub access token, not your Git password
- the token/user has write access to `kunalchandmare/pedestrian_detection`

## 6. Import experiments/runs/artifacts into DagsHub

Recommended first import: import experiments, runs, params, metrics, and run
artifacts while skipping registered-model import.

This is the safest DagsHub path because `mlflow-export-import==1.2.0` can fail
when importing MLflow 3.x registered models whose source is stored as
`models:/m-...`.

Important: include `--import-source-tags`. The next step uses those tags to map
each original local run ID to its new imported DagsHub run ID.

```bat
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed --skip-models --import-source-tags --preflight-write-test
```

Equivalent experiment-only command:

```bat
python tools\mlflow_export_import_compat.py import-experiments --input-dir mlflow-export-fixed\experiments --import-source-tags
```

## 7. Register models on DagsHub

`--skip-models` does **not** create DagsHub registered models by itself. It only
gets the runs and artifacts into DagsHub reliably.

After step 6 completes, create DagsHub registered model entries from the imported
run artifacts:

```bat
python tools\mlflow_export_import_compat.py register-models --input-dir mlflow-export-fixed --latest-only
```

For this project, the default model-version source artifact is:

```text
trained_model/checkpoints/frcnn_mobilenet_final.pt
```

If you want to register all exported model versions instead of only the latest,
remove `--latest-only`:

```bat
python tools\mlflow_export_import_compat.py register-models --input-dir mlflow-export-fixed
```

If your model artifact path changes, pass it explicitly:

```bat
python tools\mlflow_export_import_compat.py register-models --input-dir mlflow-export-fixed --artifact-path trained_model/checkpoints/frcnn_mobilenet_final.pt --latest-only
```

After this step, the model should appear in the DagsHub MLflow Model Registry.

## 8. Optional: try upstream registered-model import

After experiments and artifacts are visible in DagsHub, you can try registered
model import:

```bat
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed
```

If the registered model already exists on DagsHub and you intentionally want to
replace it, use:

```bat
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed --delete-model
```

If this fails, keep the experiment import from step 6 and use step 7 instead.
For this project, training logs the model with:

```python
mlflow.pytorch.log_model(..., artifact_path="pedestrian_detection_model", registered_model_name=args.model_name)
```

Another reliable way to create the DagsHub registered model is to run the
training step once with `MLFLOW_TRACKING_URI` pointing to DagsHub.

## 9. Safer fallback: import experiments only

If DagsHub rejects registered-model import, import experiments only:

```bat
python tools\mlflow_export_import_compat.py import-experiments --input-dir mlflow-export-fixed\experiments --import-source-tags
```

Then re-register the model manually from the imported run artifacts in the
DagsHub MLflow UI, or by running training again against the DagsHub tracking URI.

## 10. Verify import in DagsHub

Open the DagsHub repository MLflow page and check:

- experiment names are present, for example `dev` and `pipeline_construct`
- runs are present
- params and metrics are present
- artifacts are downloadable
- registered model `frcnn_mobilenet` is present if model import succeeded

You can also verify from the terminal:

```bat
python -c "import mlflow; print(mlflow.get_tracking_uri()); print([(e.experiment_id, e.name) for e in mlflow.search_experiments()])"
```

## 11. If DagsHub shows duplicate runs

If DagsHub shows 46 runs in `pipeline_construct` while the local export has 23,
the import was run more than once. MLflow imports create new destination run IDs,
so repeated imports duplicate runs unless the wrapper can detect source IDs.

The wrapper now skips already imported source runs when `--import-source-tags` is
used. Always import with:

```bat
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed --skip-models --import-source-tags --preflight-write-test
```

To inspect duplicates already present on DagsHub:

```bat
python tools\mlflow_export_import_compat.py dedupe-runs --experiment-name pipeline_construct
```

This is a dry run. It groups runs by the original local source run ID tag:

```text
mlflow_exim.run_info.run_id
```

To soft-delete duplicates and keep the latest imported copy for each source run:

```bat
python tools\mlflow_export_import_compat.py dedupe-runs --experiment-name pipeline_construct --keep latest --delete
```

To keep the earliest imported copy instead:

```bat
python tools\mlflow_export_import_compat.py dedupe-runs --experiment-name pipeline_construct --keep earliest --delete
```

Notes:

- MLflow deletion is usually a soft delete; deleted runs disappear from normal UI views.
- Deduplication only works for runs imported with `--import-source-tags`.
- If older duplicates were imported without source tags, they must be cleaned manually in the UI or by another rule.

If the dry run reports this pattern:

```text
Experiment 'pipeline_construct' total active runs scanned: 46
Runs with source-id tags: 23
Runs without source-id tags: 23
Duplicate source-run groups: 0
```

then the duplicates are old untagged imports. In that case, use the guarded
untagged cleanup command:

```bat
python tools\mlflow_export_import_compat.py dedupe-runs --experiment-name pipeline_construct --delete --delete-untagged --expect-tagged-count 23 --expect-untagged-count 23
```

This command only deletes runs without `mlflow_exim.run_info.run_id`, and only if
the tagged/untagged counts match the expected values.

## 12. Known issues and fixes

### Problem: raw `export-all` fails for registered models on Windows

Symptoms may include URLs like:

```text
http://127.0.0.1:5000\api/2.0/mlflow/registered-models/get
```

Cause: `mlflow-export-import==1.2.0` builds HTTP URLs using OS path joining,
which creates backslashes on Windows.

Fix: use this project wrapper:

```bat
python tools\mlflow_export_import_compat.py export-all --output-dir mlflow-export-fixed
```

### Problem: `ModelVersionDeploymentJobState is not JSON serializable`

Cause: `mlflow-export-import==1.2.0` is not fully compatible with some MLflow
3.x registry objects.

Fix: use this project wrapper. It safely serializes newer MLflow objects during
export.

### Problem: export command succeeds but models actually failed

`mlflow-export-import` can return exit code `0` even when registered-model
export failed. Always inspect:

```bat
type mlflow-export-fixed\models\models.json
```

and confirm:

```json
"num_failed_models": 0
```

### Problem: import fails with `Experiment(name=...) already exists`

Cause: the raw `mlflow-export-import` bulk experiment importer can create
experiments concurrently even when threading is disabled.

Fix: use the project wrapper, which imports experiments sequentially and reuses
existing experiments safely:

```bat
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed --skip-models --import-source-tags
```

### Problem: registered-model import fails for `models:/m-...` sources

Cause: MLflow 3.x may store registered-model version sources as `models:/m-...`.
`mlflow-export-import==1.2.0` expects older run-artifact source paths and may not
be able to reconstruct the model-version source on import.

Fix: import experiments/runs/artifacts with `--skip-models --import-source-tags`,
then run:

```bat
python tools\mlflow_export_import_compat.py register-models --input-dir mlflow-export-fixed --latest-only
```

This creates DagsHub registered model versions from the imported DagsHub run
artifacts.

### Problem: `403` on `/api/2.0/mlflow/runs/create`

Example error:

```text
mlflow.exceptions.MlflowException: API request to endpoint /api/2.0/mlflow/runs/create failed with error code 403 != 200. Response body: ''
```

Cause: DagsHub rejected write access. This is almost always credentials or repo
permissions, not an export-format problem.

Run:

```bat
python tools\mlflow_export_import_compat.py preflight --write-test
```

Fix checklist:

1. Re-set credentials in the same terminal:

   ```bat
   set "MLFLOW_TRACKING_URI=https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow"
   set "MLFLOW_TRACKING_USERNAME=kunalchandmare"
   set "MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>"
   ```

2. Make sure `<your_dagshub_token>` is a DagsHub access token with write access.
3. Make sure the DagsHub user can write to the repo `kunalchandmare/pedestrian_detection`.
4. If using another DagsHub account, set that account as `MLFLOW_TRACKING_USERNAME`
   and give it collaborator/write access on the repo.

## 13. Quick command summary

Terminal 1, start local server:

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
mlflow server --backend-store-uri sqlite:///C:/Data/Repos/ml-project-grp-3-berlin-pedestrian-detection-assignment/mlflow.db --default-artifact-root file:///C:/Data/Repos/ml-project-grp-3-berlin-pedestrian-detection-assignment/mlruns --host 127.0.0.1 --port 5000
```

Terminal 2, export:

```bat
cd /d C:\Data\Repos\ml-project-grp-3-berlin-pedestrian-detection-assignment
set "MLFLOW_TRACKING_URI=http://127.0.0.1:5000"
python tools\mlflow_export_import_compat.py export-all --output-dir mlflow-export-fixed
```

Terminal 2, import runs/artifacts to DagsHub:

```bat
set "MLFLOW_TRACKING_URI=https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow"
set "MLFLOW_TRACKING_USERNAME=kunalchandmare"
set "MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>"
python tools\mlflow_export_import_compat.py preflight --write-test
python tools\mlflow_export_import_compat.py import-all --input-dir mlflow-export-fixed --skip-models --import-source-tags --preflight-write-test
```

Terminal 2, create registered models on DagsHub:

```bat
python tools\mlflow_export_import_compat.py register-models --input-dir mlflow-export-fixed --latest-only
```
