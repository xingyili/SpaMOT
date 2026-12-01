"""Small, explicit evaluation helpers for the selected development examples."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score
import anndata as ad

from .spatial_metrics import spatial_cluster_metrics


def clustering_metrics(inputs, result):
    labels = result.obs["SpaMOT_cluster"].astype(str).to_numpy()
    key = inputs.config["label_key"]
    if key:
        truth = result.obs[key]
        valid = truth.notna() & ~truth.astype(str).isin(["nan", "None", ""])
        expected, actual = truth[valid].astype(str), labels[valid.to_numpy()]
        values = dict(ARI=float(adjusted_rand_score(expected, actual)),
                      NMI=float(normalized_mutual_info_score(expected, actual)),
                      AMI=float(adjusted_mutual_info_score(expected, actual)))
    else:
        order = np.argsort(result.obs_names.astype(str), kind="stable")
        values, _, _ = spatial_cluster_metrics(result.obsm["spatial"][order], labels[order], k=10)
    return pd.DataFrame([values])


def _dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def marker_signals(inputs, result):
    """Read query measurements only after prediction; gate plots by raw PCC."""
    gates = inputs.config["marker_gates"]
    if not gates:
        return [], pd.DataFrame(columns=["feature", "PCC", "target", "show"])
    truth = ad.read_h5ad(inputs.cache / "query_target.h5ad")
    if truth.var_names.to_list() != result.var_names.to_list():
        raise ValueError("Measured and generated target features are inconsistent")
    rows = truth.obs_names.get_indexer(result.obs_names)
    if (rows < 0).any():
        raise ValueError("Measured query spots do not match prediction")
    source = truth.X[rows]
    signals, records = [], []
    projection = inputs.assets / "marker_peak_mapping.csv"
    mapping = pd.read_csv(projection) if projection.exists() else None
    for gate in gates:
        feature = gate["feature"]
        if gate["scale"] == "gene_activity":
            columns = mapping.loc[mapping.gene.eq(feature), "output_column"].to_numpy(dtype=int)
            measured = np.asarray(source[:, columns].mean(1)).ravel()
            generated = np.asarray(result.X[:, columns], dtype="float64").mean(1)
            measured_label, generated_label = "Measured gene activity", "Predicted gene activity"
        else:
            column = result.var_names.get_loc(feature)
            measured = _dense(source[:, column]).ravel().astype("float64")
            generated = np.asarray(result.X[:, column], dtype="float64").ravel()
            if gate["scale"] == "adt_clr":
                whole = _dense(source).astype("float64")
                measured = np.log1p(measured / np.exp(np.log1p(whole).mean(1)))
                measured_label, generated_label = "Measured protein (CLR)", "Predicted protein (CLR)"
            else:
                measured_label, generated_label = "Measured RNA (counts)", "Predicted RNA (logCP10k)"
        coefficient = float(pearsonr(measured.astype("float64"), generated)[0])
        shown = bool(np.isfinite(coefficient) and coefficient >= gate["target"])
        records.append(dict(feature=feature, PCC=coefficient, target=gate["target"], show=shown,
                            target_scope=gate["target_scope"], comparison_scale=gate["scale"]))
        if shown:
            signals.append(dict(feature=feature, measured=measured, predicted=generated, PCC=coefficient,
                                target=gate["target"], measured_label=measured_label, predicted_label=generated_label))
    return signals, pd.DataFrame(records)
