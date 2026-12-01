"""Fixed SpaMOT source encoding, conditional generation, and target decoding.

This module neither searches hyperparameters nor reads query target assays.
"""
import gc
import json

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from .data import standard, transform_counts
from .models import GraphConditionAligner, PeakAutoencoder, SpatialVGAE, SpatialVQAutoencoder, ResidualDenoiser
from .diffusion import GaussianDDPM, generate


def load_weights(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def spatial_edges(xy, offset=0):
    neighbors = NearestNeighbors(n_neighbors=min(7, len(xy))).fit(xy).kneighbors(xy, return_distance=False)
    source = np.repeat(np.arange(len(xy)), neighbors.shape[1])
    destination = neighbors.ravel()
    pairs = np.stack([source, destination])
    return np.unique(np.concatenate([pairs, pairs[::-1]], axis=1), axis=1) + offset


@torch.no_grad()
def encode_source(inputs):
    source_kind = inputs.config["source_modality"]
    preprocess = inputs.config.get("source_transform", "auto")
    x = inputs.reference_counts if preprocess == "none" else transform_counts(inputs.reference_counts, source_kind)
    q = inputs.query_counts if preprocess == "none" else transform_counts(inputs.query_counts, source_kind)
    del inputs.reference_counts, inputs.query_counts
    n = len(x)
    if source_kind == "adt":
        mean, scale = standard(x)
        raw = torch.cat([(x - mean) / scale, (q - mean) / scale])
    elif source_kind == "rna":
        fitted = load_weights(inputs.assets / "source_pca.pt", inputs.device)
        joined = torch.cat([x, q])
        raw = ((joined - fitted["mean"]) / fitted["std"]) @ fitted["basis"]
        del joined, fitted
    else:
        fitted = load_weights(inputs.assets / "source_lsi.pt", inputs.device)
        joined = torch.cat([x, q])
        tfidf = torch.log1p(joined / joined.sum(1, keepdim=True).clamp_min(1) * fitted["idf"] * 10000)
        raw = (tfidf - fitted["mean"]) @ fitted["basis"][:, 1:]
        del joined, tfidf, fitted
    del x, q
    mean, scale = standard(raw[:n])
    raw = (raw - mean) / scale
    graph = None
    if source_kind == "atac" or inputs.config["source_branch"] == "aligned":
        graph = torch.as_tensor(np.concatenate([
            spatial_edges(inputs.reference_xy), spatial_edges(inputs.query_xy, n)
        ], axis=1), device=inputs.device, dtype=torch.long)
    if source_kind == "atac":
        saved = load_weights(inputs.assets / "shared_source_vq.pt", inputs.device)
        encoder = SpatialVQAutoencoder(saved["input_dim"], 128, 64, saved.get("codebook_size", 512), 2).to(inputs.device)
        encoder.load_state_dict(saved["model"])
        encoder.eval()
        plain = encoder.quantize(encoder.encode(raw, graph))[0]
        del encoder, saved
    else:
        plain = raw
    if inputs.config["source_branch"] == "aligned":
        saved = load_weights(inputs.assets / "mnn_aligner.pt", inputs.device)
        aligner = GraphConditionAligner(plain.shape[1], min(64, plain.shape[1])).to(inputs.device)
        aligner.load_state_dict(saved["model"])
        aligner.eval()
        aligned = aligner((plain - saved["mean"]) / saved["std"], graph)[0]
        condition = aligned[n:]
        del aligner, saved
    else:
        condition = plain[n:]
    frozen = load_weights(inputs.assets / "reference_condition.pt", inputs.device)
    difference = float((condition - frozen).abs().max())
    if difference > 5e-4:
        raise ValueError(f"Reconstructed source condition differs from the fixed example: {difference:g}")
    inputs.condition_difference = difference
    print(f"Source condition: {tuple(condition.shape)}; checkpoint consistency error {difference:.2g}")
    return condition


@torch.no_grad()
def generate_latent(inputs, condition):
    saved = load_weights(inputs.assets / "diffusion.pt", inputs.device)
    config = saved["config"]
    normalized = (condition - saved["cm"]) / saved["cs"]
    model = ResidualDenoiser(
        normalized.shape[1], saved["ym"].shape[1], config["dim"], config["layers"], config["residual"]
    ).to(inputs.device)
    model.load_state_dict(saved["model"])
    diffusion = GaussianDDPM(100, "cosine", inputs.device)
    draws = inputs.config.get("diffusion", {}).get("sampling_draws", 8)
    latent = generate(model, diffusion, normalized, draws=draws) * saved["ys"] + saved["ym"]
    print(f"Generated latent: {tuple(latent.shape)}; {draws} draws × 100 DDPM steps")
    return latent


@torch.no_grad()
def decode_prediction(inputs, latent):
    saved = load_weights(inputs.assets / "target_representation.pt", inputs.device)
    kind = saved["kind"]
    if kind == "adt":
        decoded = (latent * saved["std"] + saved["mean"]).clamp_min(0)
    else:
        if kind == "rna":
            decoder = SpatialVGAE(saved["input_dim"], 256, saved["latent_dim"]).to(inputs.device)
        else:
            decoder = SpatialVQAutoencoder(64, 128, saved["latent_dim"], saved.get("codebook_size", 256), 2).to(inputs.device)
        decoder.load_state_dict(saved["model"])
        decoder.eval()
        value = decoder.decoder(latent) * saved["std"] + saved["mean"]
        if kind == "atac":
            peak_decoder = PeakAutoencoder(saved["input_dim"], 256, 64).to(inputs.device)
            peak_decoder.load_state_dict(saved["peak_ae"])
            peak_decoder.eval()
            decoded = peak_decoder.decoder(value).sigmoid()
        else:
            decoded = value.clamp_min(0)
    if not torch.isfinite(decoded).all() or (decoded < 0).any():
        raise ValueError("Invalid generated prediction")
    return decoded


def as_anndata(inputs, decoded, latent):
    result = ad.AnnData(decoded.cpu().numpy(), obs=inputs.query_obs.copy(), var=inputs.target_var.copy())
    result.obsm["spatial"] = inputs.query_xy
    result.obsm["generated_latent"] = latent.cpu().numpy()
    result.uns.update(
        method="SpaMOT", example_id=inputs.example_id,
        source_modality=inputs.config["source_modality"], target_modality=inputs.config["target_modality"],
        prediction_scale=inputs.config["prediction_scale"],
        query_target_used_for_inference=False,
        performance_scope=inputs.config.get("performance_scope", "Selected development example; fixed clustering parameters, not an independent test"),
        clustering_parameters_json=json.dumps(inputs.config["clustering"]),
    )
    return result


def refine(labels, neighbors, iterations):
    labels = np.asarray(labels).astype(str).copy()
    for _ in range(iterations):
        updated = labels.copy()
        for i, adjacent in enumerate(neighbors):
            values, counts = np.unique(labels[adjacent], return_counts=True)
            winners = values[counts == counts.max()]
            updated[i] = labels[i] if labels[i] in winners else winners[0]
        labels = updated
    return labels


@torch.no_grad()
def cluster_prediction(inputs, result, use_selected_partition=False):
    """Apply one frozen configuration; do not search or inspect query annotations."""
    if use_selected_partition:
        expected = np.load(inputs.assets / "reference_latent.npy")
        difference = float(np.abs(np.asarray(result.obsm["generated_latent"]) - expected).max())
        if difference > 1e-4:
            raise ValueError("Prediction differs from the selected example; recompute clustering instead")
        selected = pd.read_csv(inputs.assets / "reference_clusters.csv", dtype={"spot": str, "cluster": str}).set_index("spot")
        labels = selected.reindex(result.obs_names)["cluster"]
        if labels.isna().any():
            raise ValueError("Selected clustering does not cover these query spots")
        result.obs["SpaMOT_cluster"] = pd.Categorical(labels.to_numpy())
        result.uns["clustering_source"] = "Selected development partition for this verified checkpoint and these exact spots; not ground truth"
        result.uns["selected_latent_max_abs_difference"] = difference
        return result
    config = inputs.config["clustering"]
    name = config["representation"]
    latent = torch.as_tensor(result.obsm["generated_latent"], device=inputs.device)
    if name == "latent":
        representation = latent.cpu().numpy()
    elif name == "latent_standardized":
        mean, scale = standard(latent)
        representation = ((latent - mean) / scale).cpu().numpy()
    else:
        decoded = torch.as_tensor(result.X, device=inputs.device)
        if name == "decoded_PCA":
            centered = decoded - decoded.mean(0)
            iterations = 2
        else:
            mean, scale = standard(decoded)
            centered = (decoded - mean) / scale
            iterations = 3
        torch.manual_seed(666)
        _, _, basis = torch.pca_lowrank(centered, q=min(32, centered.shape[1] - 1), center=False, niter=iterations)
        representation = (centered @ basis).cpu().numpy()
        if name.endswith("PCA8"):
            representation = representation[:, :8]
        del decoded, centered, basis
    if config["method"] == "KMeans":
        labels = KMeans(n_clusters=int(config["setting"]), random_state=666, n_init=20).fit_predict(representation)
    else:
        import scanpy as sc
        temporary = ad.AnnData(np.zeros((len(representation), 1), dtype="float32"))
        temporary.obsm["cluster_rep"] = representation
        sc.pp.neighbors(temporary, use_rep="cluster_rep", n_neighbors=15, random_state=666)
        sc.tl.leiden(temporary, resolution=float(config["setting"]), random_state=666, key_added="cluster")
        labels = temporary.obs["cluster"].astype(str).to_numpy()
    if config["neighbors"]:
        adjacent = NearestNeighbors(n_neighbors=13).fit(inputs.query_xy).kneighbors(inputs.query_xy, return_distance=False)[:, 1:]
        labels = refine(labels, adjacent[:, :config["neighbors"]], config["iterations"])
    result.obs["SpaMOT_cluster"] = pd.Categorical(np.asarray(labels).astype(str))
    result.uns["clustering_source"] = "Recomputed with the fixed development-selected configuration; no new parameter search"
    gc.collect()
    if inputs.device.type == "cuda":
        torch.cuda.empty_cache()
    return result
