"""Train SpaMOT on arbitrary paired spatial H5AD reference and query-source data.

No example assets, dataset names, tissue annotations or query target are needed.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import hashlib
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".runtime/numba"))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from spamot.data import inspect_input, read_input
from spamot.inference import generate_latent, decode_prediction, as_anndata
from spamot.training import seed, save, transform, edges, optimize_representation, source_encoding, train_candidate


MODALITIES = ("rna", "atac", "adt")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train-source", type=Path, required=True, help="Paired reference source H5AD")
    parser.add_argument("--train-target", type=Path, required=True, help="Paired reference target H5AD")
    parser.add_argument("--query-source", type=Path, required=True, help="Observed query source H5AD")
    parser.add_argument("--source-modality", choices=MODALITIES, required=True)
    parser.add_argument("--target-modality", choices=MODALITIES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--pairing", type=Path, help="Optional CSV with unique source_id,target_id columns")
    parser.add_argument("--feature-policy", choices=("intersection", "strict"), default="intersection",
                        help="Match source/reference features by exact names, never by column position")
    parser.add_argument("--source-features", type=Path, help="Optional source feature IDs, one per line")
    parser.add_argument("--target-features", type=Path, help="Optional target feature IDs, one per line")
    parser.add_argument("--spatial-key", default="spatial", help="obsm key containing n_spots x 2 coordinates")
    parser.add_argument("--source-layer", help="Source layer in both source H5ADs; default uses X")
    parser.add_argument("--target-layer", help="Target layer; default uses X")
    parser.add_argument("--source-transform", choices=("auto", "none"), default="auto")
    parser.add_argument("--target-transform", choices=("auto", "none"), default="auto")
    parser.add_argument("--alignment", choices=("none", "mnn"), default="mnn")
    parser.add_argument("--generation", choices=("residual", "direct"), default="residual")
    parser.add_argument("--markers", nargs="+", default=[], help="Optional target feature IDs or mapped gene names")
    parser.add_argument("--peak-gene-map", type=Path, help="Optional CSV with peak,gene columns for ATAC gene-activity loss")
    parser.add_argument("--aux-scale", choices=("normalized", "raw"), default="normalized")
    parser.add_argument("--aux-weight", type=float, default=1.)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--denoiser-dim", type=int, default=64)
    parser.add_argument("--denoiser-layers", type=int, default=2)
    parser.add_argument("--diffusion-lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--representation-epochs", type=int, default=240)
    parser.add_argument("--peak-epochs", type=int, default=120)
    parser.add_argument("--source-epochs", type=int, default=300)
    parser.add_argument("--alignment-epochs", type=int, default=150)
    parser.add_argument("--diffusion-epochs", type=int, default=500)
    parser.add_argument("--sampling-draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cluster-method", choices=("none", "kmeans", "leiden"), default="none")
    parser.add_argument("--n-clusters", type=int, help="KMeans cluster count; specifying this enables KMeans")
    parser.add_argument("--leiden-resolution", type=float, default=.5)
    parser.add_argument("--smoke-test", action="store_true", help="Two epochs per stage; execution check only")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    for key in ("latent_dim", "denoiser_dim", "denoiser_layers", "batch_size", "sampling_draws",
                "representation_epochs", "peak_epochs", "source_epochs", "alignment_epochs", "diffusion_epochs"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.denoiser_dim % 4:
        parser.error("--denoiser-dim must be divisible by four")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")
    if not np.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("--aux-weight must be nonnegative and finite")
    if not np.isfinite(args.diffusion_lr) or args.diffusion_lr <= 0:
        parser.error("--diffusion-lr must be positive and finite")
    if not np.isfinite(args.leiden_resolution) or args.leiden_resolution <= 0:
        parser.error("--leiden-resolution must be positive and finite")
    if len(set(args.markers)) != len(args.markers):
        parser.error("--markers must be unique")
    if args.n_clusters is not None:
        if args.n_clusters < 2:
            parser.error("--n-clusters must be at least two")
        if args.cluster_method == "leiden":
            parser.error("Use --n-clusters for KMeans or --leiden-resolution for Leiden")
        args.cluster_method = "kmeans"
    if args.cluster_method == "kmeans" and args.n_clusters is None:
        parser.error("--cluster-method kmeans requires --n-clusters")
    if args.peak_gene_map and (args.target_modality != "atac" or not args.markers):
        parser.error("--peak-gene-map requires --target-modality atac and --markers")
    return args


def feature_list(path, available):
    if path is None:
        return list(available)
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Feature list must be nonempty and unique: {path}")
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(f"Feature IDs absent from inputs: {missing[:8]}")
    return names


def prepare(args):
    source = inspect_input(args.train_source, args.spatial_key, args.source_layer)
    target = inspect_input(args.train_target, args.spatial_key, args.target_layer)
    query = inspect_input(args.query_source, args.spatial_key, args.source_layer)
    if args.pairing:
        pairs = pd.read_csv(args.pairing, dtype=str, keep_default_na=False)
        if not {"source_id", "target_id"}.issubset(pairs.columns):
            raise ValueError("Pairing CSV needs source_id,target_id columns")
        if (pairs[["source_id", "target_id"]] == "").any().any() or any(not pairs[k].is_unique for k in ("source_id", "target_id")):
            raise ValueError("Pairing must be one-to-one with nonempty IDs")
        source_spots, target_spots = pairs.source_id.to_list(), pairs.target_id.to_list()
        if not set(source_spots).issubset(source.obs.index) or not set(target_spots).issubset(target.obs.index):
            raise ValueError("Pairing CSV contains IDs missing from the reference assays")
    else:
        source_spots = source.obs.index.intersection(target.obs.index, sort=False).to_list()
        target_spots = source_spots.copy()
    if len(source_spots) < 4:
        raise ValueError("Need at least four paired reference spots; supply --pairing when assay IDs differ")
    if args.feature_policy == "strict" and set(source.var.index) != set(query.var.index):
        raise ValueError("Strict feature policy requires identical source/query feature sets")
    shared = source.var.index.intersection(query.var.index, sort=False).to_list()
    source_features = feature_list(args.source_features, shared)
    target_features = feature_list(args.target_features, target.var.index)
    if not source_features:
        raise ValueError("No shared source features; align gene/protein IDs or peak genomic intervals first")
    if args.source_modality == "atac" and len(source_features) < 2:
        raise ValueError("ATAC LSI requires at least two shared peaks")
    if args.cluster_method == "kmeans" and args.n_clusters > len(query.obs):
        raise ValueError("--n-clusters exceeds the number of query spots")
    if args.cluster_method == "leiden" and len(query.obs) < 3:
        raise ValueError("Leiden requires at least three query spots")
    if not args.peak_gene_map:
        missing = set(args.markers) - set(target_features)
        if missing:
            raise ValueError(f"Target marker IDs are missing: {sorted(missing)}")
    return source, target, query, source_spots, target_spots, source_features, target_features


def projection_from_csv(path, feature_ids, genes, device):
    mapping = pd.read_csv(path, dtype={"peak": str, "gene": str})
    if not {"peak", "gene"}.issubset(mapping.columns):
        raise ValueError("Peak mapping CSV needs peak,gene columns")
    mapping = mapping[["peak", "gene"]].drop_duplicates()
    mapping = mapping[mapping.peak.isin(feature_ids) & mapping.gene.isin(genes)]
    positions = {name: i for i, name in enumerate(feature_ids)}
    projection = np.zeros((len(feature_ids), len(genes)), dtype="float32")
    for column, gene in enumerate(genes):
        peaks = mapping.loc[mapping.gene.eq(gene), "peak"].to_list()
        if not peaks:
            raise ValueError(f"No selected peaks map to gene {gene}")
        projection[[positions[p] for p in peaks], column] = 1. / len(peaks)
    return torch.as_tensor(projection, device=device), mapping


def add_clusters(prediction, args):
    if args.cluster_method == "none":
        return
    representation = np.asarray(prediction.obsm["generated_latent"])
    scale = np.maximum(representation.std(0, keepdims=True), 1e-3)
    representation = (representation - representation.mean(0, keepdims=True)) / scale
    if args.cluster_method == "kmeans":
        labels = KMeans(n_clusters=args.n_clusters, random_state=args.seed, n_init=20).fit_predict(representation)
    else:
        import scanpy as sc
        # No query annotations are passed to this clustering calculation.
        temporary = ad.AnnData(np.zeros((len(representation), 1), dtype="float32"))
        temporary.obsm["latent"] = representation
        sc.pp.neighbors(temporary, use_rep="latent", n_neighbors=min(15, len(representation)-1), random_state=args.seed)
        sc.tl.leiden(temporary, resolution=args.leiden_resolution, random_state=args.seed, key_added="cluster")
        labels = temporary.obs.cluster.astype(str).to_numpy()
    prediction.obs["SpaMOT_cluster"] = pd.Categorical(np.asarray(labels).astype(str))


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    output = args.output.resolve()
    if output == ROOT or output == ROOT / "assets" or ROOT / "assets" in output.parents:
        raise ValueError("Choose a separate output directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}; choose a new directory")
    source, target_info, query_info, source_spots, target_spots, source_features, target_features = prepare(args)
    if any(info.path.is_relative_to(output) for info in (source, target_info, query_info)):
        raise ValueError("Input data must be outside the output directory")
    if args.source_modality == args.target_modality:
        print("Training a same-modality model.", flush=True)
    seed(args.seed)
    model_dir, logs = output / "model", output / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir()
    epochs = {name: getattr(args, name) for name in ("representation_epochs", "peak_epochs", "source_epochs", "alignment_epochs", "diffusion_epochs")}
    if args.smoke_test:
        epochs = {name: min(value, 2) for name, value in epochs.items()}
    paths = dict(train_source=str(source.path), train_target=str(target_info.path), query_source=str(query_info.path))
    save(logs / "protocol.json", dict(
        input_paths=paths, source_modality=args.source_modality, target_modality=args.target_modality,
        seed=args.seed, epochs=epochs, smoke_test=args.smoke_test,
        query_target_read=False, query_annotations_used_for_training=False,
        selection="Reference diffusion train/validation split; no query target or annotation selection",
        representation_scope="All paired reference spots and observed query source (transductive)",
        feature_matching="Exact feature names; no peak correspondence inferred by column position",
    ))
    save(logs / "data_alignment.json", dict(
        source_reference_spots=len(source.obs), target_reference_spots=len(target_info.obs), paired_reference_spots=len(source_spots),
        dropped_source_reference_spots=len(source.obs)-len(source_spots), dropped_target_reference_spots=len(target_info.obs)-len(target_spots),
        source_input_features=len(source.var), query_input_features=len(query_info.var), shared_source_features=len(source_features),
        dropped_source_features=len(source.var)-len(source_features), dropped_query_features=len(query_info.var)-len(source_features),
        target_input_features=len(target_info.var), selected_target_features=len(target_features),
        pairing="Explicit source_id,target_id table" if args.pairing else "Exact shared obs_names",
    ))
    print("TRAIN", args.source_modality, "->", args.target_modality,
          "paired spots", len(source_spots), "query spots", len(query_info.obs),
          "features", len(source_features), "->", len(target_features), flush=True)
    sx, _, _, sxy = read_input(source, source_spots, source_features, device)
    tx, _, tvar, txy = read_input(target_info, target_spots, target_features, device)
    qx, qobs, _, qxy = read_input(query_info, query_info.obs.index, source_features, device)
    if args.target_modality == "atac" and args.target_transform == "none" and tx.max() > 1:
        raise ValueError("ATAC targets with --target-transform none must lie in [0,1]; use auto for counts")
    columns = [] if args.peak_gene_map else [target_features.index(gene) for gene in args.markers]
    projection = None
    if args.peak_gene_map:
        projection, mapping = projection_from_csv(args.peak_gene_map, target_features, args.markers, device)
        mapping.to_csv(model_dir / "marker_peak_mapping.csv", index=False)
    raw_truth = tx @ projection if projection is not None else tx.clone() if args.aux_scale == "raw" else None
    sx = transform(sx, args.source_modality) if args.source_transform == "auto" else sx
    qx = transform(qx, args.source_modality) if args.source_transform == "auto" else qx
    tx = transform(tx, args.target_modality) if args.target_transform == "auto" else tx
    latent, fitted = optimize_representation(
        tx, args.target_modality, torch.as_tensor(edges(txy), device=device, dtype=torch.long), logs / "target",
        epochs=epochs["representation_epochs"], latent_dim=args.latent_dim, markers=columns,
        peak_epochs=epochs["peak_epochs"], rng_seed=args.seed)
    branch = "aligned" if args.alignment == "mnn" else "plain"
    conditions = source_encoding(sx, qx, args.source_modality, sxy, qxy, logs / "source",
        source_epochs=epochs["source_epochs"], alignment_epochs=epochs["alignment_epochs"], rng_seed=args.seed, branch=branch)
    del sx, qx
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    fixed = dict(name="diffusion", source=branch, residual=args.generation == "residual", aux=args.aux_weight,
                 dim=args.denoiser_dim, layers=args.denoiser_layers, lr=args.diffusion_lr)
    summary = train_candidate(conditions[branch + "_reference"], latent, tx, raw_truth, fitted,
        columns, logs / "diffusion", fixed, epochs["diffusion_epochs"], projection,
        rng_seed=args.seed, validation_fraction=args.validation_fraction, batch_size=args.batch_size)
    shutil.copy2(logs / "target/representation.pt", model_dir / "target_representation.pt")
    shutil.copy2(logs / "diffusion/best.pt", model_dir / "diffusion.pt")
    for filename in ("source_pca.pt", "source_lsi.pt", "shared_source_vq.pt", "mnn_aligner.pt"):
        if (logs / "source" / filename).exists():
            shutil.copy2(logs / "source" / filename, model_dir / filename)
    torch.save(conditions[branch + "_query"].cpu(), model_dir / "reference_condition.pt")
    save(model_dir / "feature_ids.json", dict(source=source_features, target=target_features))
    ad.AnnData(sparse.csr_matrix((0, len(tvar)), dtype="float32"), var=tvar).write_h5ad(model_dir / "target_features.h5ad")
    scale = {"rna": "logCP10k", "atac": "accessibility probability", "adt": "CLR"}[args.target_modality]
    if args.target_transform == "none":
        scale = "Input target signal scale" if args.target_modality != "atac" else "accessibility probability"
    config = dict(
        format_version=1, run_name=output.name, input_paths=paths, source_modality=args.source_modality,
        target_modality=args.target_modality, source_branch=branch, source_transform=args.source_transform,
        target_transform=args.target_transform, source_layer=args.source_layer, target_layer=args.target_layer,
        spatial_key=args.spatial_key, reference_spot_ids=source_spots, target_reference_spot_ids=target_spots,
        query_spot_ids=qobs.index.to_list(), prediction_scale=scale, label_key=None,
        clustering=dict(method=args.cluster_method, n_clusters=args.n_clusters, resolution=args.leiden_resolution),
        diffusion=dict(steps=100, sampling_draws=args.sampling_draws, checkpoint=summary),
        markers=args.markers, aux_scale=args.aux_scale, smoke_test=args.smoke_test, seed=args.seed,
        performance_scope="Reference-only training; no query target or query-annotation model selection",
        assets_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model_dir.glob("*.pt")},
    )
    save(model_dir / "config.json", config)
    inputs = SimpleNamespace(root=output, assets=model_dir, example_id=output.name, config=config, device=device,
                             query_obs=qobs, query_xy=qxy, target_var=tvar)
    generated = generate_latent(inputs, conditions[branch + "_query"])
    prediction = as_anndata(inputs, decode_prediction(inputs, generated), generated)
    prediction.uns["smoke_test"] = args.smoke_test
    prediction.uns["performance_scope"] = "Reference-only training; no query target or query-annotation model selection"
    add_clusters(prediction, args)
    prediction.write_h5ad(output / "prediction.h5ad", compression="gzip")
    save(logs / "complete.json", dict(trained_from_scratch=True, query_target_read=False,
        query_annotations_used_for_training=False, smoke_test=args.smoke_test,
        prediction_shape=list(prediction.shape), prediction=str(output / "prediction.h5ad")))
    print("COMPLETE", output / "prediction.h5ad", flush=True)


if __name__ == "__main__":
    args = parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args)
