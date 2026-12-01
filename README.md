# SpaMOT

## 1. Installation

Activate the Python environment and install the required dependencies:

```bash
conda activate SpaMOT
cd SpaMOT
pip install -r requirements.txt
```

## 2. Data Preparation

SpaMOT supports cross-modal prediction between RNA, ATAC, and ADT modalities.

The following three input files are required for model training:

- `reference_source.h5ad`: source modality of the reference dataset.
- `reference_target.h5ad`: target modality of the reference dataset.
- `query_source.h5ad`: observed source modality of the query dataset.

Each H5AD file should contain:

- Unique spot and feature identifiers.
- Nonnegative count data in `.X`.
- Two-dimensional spatial coordinates in `.obsm['spatial']`.

Reference modalities are paired using shared spot IDs. Source features are automatically matched and reordered by feature names. For ATAC data, peak identifiers or genomic intervals must be consistent across datasets.

## 3. Model Training

Train SpaMOT from scratch using paired reference data and the observed query source modality:

```bash
python train.py \
    --train-source /path/to/reference_source.h5ad \
    --train-target /path/to/reference_target.h5ad \
    --query-source /path/to/query_source.h5ad \
    --source-modality atac \
    --target-modality rna \
    --output training_runs/my_data \
    --device cuda:0
```

Both source and target modalities can be specified as `rna`, `atac`, or `adt`.

SpaMOT does not require query target data or annotation labels during training.

### Optional Arguments

| Argument                    | Description                                                                           |
| --------------------------- | ------------------------------------------------------------------------------------- |
| `--pairing pairs.csv`     | Specify reference spot correspondences using `source_id` and `target_id` columns. |
| `--source-layer counts`   | Specify the source count layer.                                                       |
| `--target-layer counts`   | Specify the target count layer.                                                       |
| `--source-features`       | Specify a source feature list.                                                        |
| `--target-features`       | Specify a target feature list.                                                        |
| `--n-clusters`            | Specify the number of clusters for KMeans clustering.                                 |
| `--cluster-method leiden` | Perform Leiden clustering.                                                            |

### Training Outputs

After training, model weights, training logs, and prediction results are saved in the specified output directory:

```text
training_runs/my_data/
├── model/
├── logs/
└── prediction.h5ad
```

- `model/`: trained model weights and associated model artifacts.
- `logs/`: training logs.
- `prediction.h5ad`: predicted target modality of the query dataset.

## 4. Model Loading and Inference

Once training is complete, the saved model weights can be loaded for inference without retraining.

```python
from spamot.data import load_run

model = load_run(
    "training_runs/my_data/model",
    device="cuda:0"
)
```

The inference workflows provided in the example notebooks can be used to generate cross-modal predictions and perform downstream analyses, including visualization and optional spatial clustering.

## 5. Example Workflows

Six example notebooks are provided to demonstrate cross-modal prediction and downstream analyses across different modality combinations.

To reproduce the example results:

1. Open an example notebook, such as `01_brain_ATAC_to_RNA.ipynb`, in Jupyter or VS Code.
2. Select the `SpaMOT` Python environment.
3. Set `DATA_ROOT` to the feature-cache directory (e.g., `./data/feature_cache`).
4. Run all cells sequentially to load the model, generate predictions, and perform downstream analyses.

The same workflow applies to all six example notebooks.

Predictions and figures are saved in:

```text
outputs/<example_name>/
```

The predicted target modality is saved as `SpaMOT_prediction.h5ad`.
