"""Spatial H5AD readers and loaders for pretrained examples and general runs."""
from pathlib import Path
from types import SimpleNamespace
import json

import anndata as ad
import h5py
import numpy as np
import torch


def read_assay(path, device):
    meta = ad.read_h5ad(path, backed="r")
    shape = meta.shape
    obs, var = meta.obs.copy(), meta.var.copy()
    xy = np.asarray(meta.obsm["spatial"], dtype="float32")
    meta.file.close()
    with h5py.File(path, "r") as stream:
        node = stream["X"]
        if isinstance(node, h5py.Dataset):
            x = torch.as_tensor(node[:], dtype=torch.float32, device=device)
        else:
            values = torch.as_tensor(node["data"][:], dtype=torch.float32, device=device)
            indices = torch.as_tensor(node["indices"][:], device=device).long()
            pointers = torch.as_tensor(node["indptr"][:], device=device).long()
            encoding = node.attrs["encoding-type"]
            if isinstance(encoding, bytes):
                encoding = encoding.decode()
            constructor = torch.sparse_csc_tensor if encoding == "csc_matrix" else torch.sparse_csr_tensor
            x = constructor(pointers, indices, values, size=shape, device=device).to_dense()
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("Assay contains nonfinite or negative counts")
    return x, obs, var, xy


def transform_counts(x, modality):
    if modality == "rna":
        return torch.log1p(x * 10000 / x.sum(1, keepdim=True).clamp_min(1))
    if modality == "atac":
        return (x > 0).float()
    if modality == "adt":
        return torch.log1p(x / torch.exp(torch.log1p(x).mean(1, keepdim=True)))
    raise ValueError(modality)


def standard(x):
    return x.mean(0, keepdim=True), x.std(0, unbiased=False, keepdim=True).clamp_min(1e-3)


def load_example(project_root, example_id, data_root, device):
    root = Path(project_root)
    assets = root / "assets" / example_id
    config = json.loads((assets / "config.json").read_text())
    feature_ids = json.loads((assets / "feature_ids.json").read_text())
    cache = Path(data_root) / config["cache_relative"]
    reference, robs, rvar, rxy = read_assay(cache / "train_source.h5ad", device)
    query, qobs, qvar, qxy = read_assay(cache / "query_source.h5ad", device)
    if rvar.index.to_list() != feature_ids["source"] or not rvar.index.equals(qvar.index):
        raise ValueError("Source feature identities/order differ from this checkpoint")
    rows = robs.index.get_indexer(config["reference_spot_ids"])
    if (rows < 0).any():
        raise ValueError("Reference spots differ from this example")
    reference, rxy = reference[rows], rxy[rows]
    if qobs.index.to_list() != config["query_spot_ids"]:
        raise ValueError("Query spot identities/order differ from this example")
    target_meta = ad.read_h5ad(assets / "target_features.h5ad")
    if target_meta.var_names.to_list() != feature_ids["target"]:
        raise ValueError("Target feature metadata is inconsistent")
    return SimpleNamespace(
        root=root, example_id=example_id, assets=assets, cache=cache,
        config=config, device=torch.device(device), reference_counts=reference,
        query_counts=query, reference_xy=rxy, query_xy=qxy,
        query_obs=qobs, target_var=target_meta.var.copy(),
    )


def inspect_input(path, spatial_key="spatial", layer=None):
    """Inspect arbitrary spatial H5AD metadata without loading assay values."""
    path = Path(path).resolve()
    meta = ad.read_h5ad(path, backed="r")
    try:
        if not meta.obs_names.is_unique or not meta.var_names.is_unique:
            raise ValueError(f"Spot and feature IDs must be unique: {path}")
        if not meta.n_obs or not meta.n_vars:
            raise ValueError(f"Empty assay: {path}")
        if spatial_key not in meta.obsm:
            raise ValueError(f"Missing obsm[{spatial_key!r}]: {path}")
        xy = np.asarray(meta.obsm[spatial_key], dtype="float32")
        if xy.shape != (meta.n_obs, 2) or not np.isfinite(xy).all():
            raise ValueError(f"Expected finite n_spots × 2 spatial coordinates: {path}")
        if layer is not None and layer not in meta.layers:
            raise ValueError(f"Missing layer {layer!r}: {path}")
        return SimpleNamespace(path=path, obs=meta.obs.copy(), var=meta.var.copy(), xy=xy,
                               layer=layer, spatial_key=spatial_key)
    finally:
        meta.file.close()


def read_input(info, spot_ids, feature_ids, device):
    """Read and align selected rows/columns, preserving the requested order."""
    from scipy import sparse
    rows = info.obs.index.get_indexer(spot_ids)
    columns = info.var.index.get_indexer(feature_ids)
    if (rows < 0).any() or (columns < 0).any():
        raise ValueError(f"Missing requested spot or feature IDs: {info.path}")
    with h5py.File(info.path, "r") as stream:
        node = stream["X"] if info.layer is None else stream["layers"][info.layer]
        if isinstance(node, h5py.Dataset):
            # h5py requires sorted unique fancy row indices. Reorder afterwards.
            order = np.argsort(rows)
            values = node[rows[order], :][np.argsort(order)][:, columns]
        else:
            encoding = node.attrs["encoding-type"]
            if isinstance(encoding, bytes):
                encoding = encoding.decode()
            constructor = {"csr_matrix": sparse.csr_matrix, "csc_matrix": sparse.csc_matrix}.get(encoding)
            if constructor is None:
                raise ValueError(f"Unsupported sparse encoding: {encoding}")
            matrix = constructor((node["data"][:], node["indices"][:], node["indptr"][:]),
                                 shape=tuple(node.attrs["shape"]))
            values = matrix[rows][:, columns].toarray()
    tensor = torch.as_tensor(np.asarray(values, dtype="float32"), device=device)
    if not torch.isfinite(tensor).all() or (tensor < 0).any():
        raise ValueError(f"Expected nonnegative finite counts/signals: {info.path}")
    return tensor, info.obs.iloc[rows].copy(), info.var.iloc[columns].copy(), info.xy[rows]


def load_run(model_dir, device="cpu"):
    """Reload a general training run for the same paired reference/query inputs."""
    model_dir = Path(model_dir).resolve()
    config = json.loads((model_dir / "config.json").read_text())
    ids = json.loads((model_dir / "feature_ids.json").read_text())
    paths = config["input_paths"]
    reference_info = inspect_input(paths["train_source"], config["spatial_key"], config.get("source_layer"))
    query_info = inspect_input(paths["query_source"], config["spatial_key"], config.get("source_layer"))
    reference, _, _, reference_xy = read_input(reference_info, config["reference_spot_ids"], ids["source"], device)
    query, query_obs, _, query_xy = read_input(query_info, config["query_spot_ids"], ids["source"], device)
    target = ad.read_h5ad(model_dir / "target_features.h5ad")
    return SimpleNamespace(root=model_dir.parent, example_id=config["run_name"], assets=model_dir,
        config=config, device=torch.device(device), reference_counts=reference, query_counts=query,
        reference_xy=reference_xy, query_xy=query_xy, query_obs=query_obs, target_var=target.var.copy())
