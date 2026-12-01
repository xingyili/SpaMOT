"""Reference-only SpaMOT training for spatial RNA, ATAC and protein assays.

Adapted from the local experiment training implementation. This module has no
imports from that experiment directory and never reads query target assays.
The 80/20 split selects the diffusion checkpoint; representation fitting uses
all reference spots and the observed query source (transductive setting).
"""
from pathlib import Path
import gc
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans

from .data import read_assay as read_matrix, transform_counts as transform
from .models import SpatialVGAE, SpatialVQAutoencoder, PeakAutoencoder, GraphConditionAligner, ResidualDenoiser
from .diffusion import GaussianDDPM, generate
from .inference import spatial_edges


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def default(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=default, allow_nan=False) + "\n")
    temporary.replace(path)


def edges(xy, offset=0):
    return spatial_edges(xy, offset)

def seed(value=666):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)

def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def standard(x,indices=None):
    selected=x if indices is None else x[indices]
    return selected.mean(0,keepdim=True),selected.std(0,unbiased=False,keepdim=True).clamp_min(1e-3)

def corr(a,b,axis=0):
    varies=(a.amax(axis)>a.amin(axis))&(b.amax(axis)>b.amin(axis))
    a=a-a.mean(axis,keepdim=True);b=b-b.mean(axis,keepdim=True)
    variance_product=a.square().sum(axis)*b.square().sum(axis)
    denominator=variance_product.clamp_min(1e-16).sqrt()
    return torch.where(varies&(variance_product>1e-20),(a*b).sum(axis)/denominator,torch.full_like(denominator,float('nan')))

def correlation_loss(a,b):
    coefficient=corr(a,b)
    valid=torch.isfinite(coefficient)
    return 1-coefficient[valid].mean() if valid.any() else a.sum()*0

def optimize_representation(x,kind,edge,out,epochs=240,latent_dim=32,markers=None,peak_epochs=120,rng_seed=666):
    device=x.device;out.mkdir(parents=True,exist_ok=True)
    if kind=='adt':
        mean,std=standard(x)
        payload=dict(kind=kind,mean=mean.cpu(),std=std.cpu(),latent_dim=x.shape[1])
        torch.save(payload,out/'representation.pt')
        return (x-mean)/std,dict(kind=kind,model=None,mean=mean,std=std)
    mean,std=standard(x)
    if kind=='rna':
        tensor=((x-mean)/std).clamp(-10,10)
        model=SpatialVGAE(x.shape[1],256,latent_dim).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-5)
        best=np.inf;best_weights=None;history=[]
        for epoch in range(1,epochs+1):
            model.train();opt.zero_grad(set_to_none=True)
            recon,mu,lv,z=model(tensor,edge)
            loss=F.mse_loss(recon,tensor)+1e-5*(-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean())
            loss=loss+1e-4*(mu[edge[0]]-mu[edge[1]]).square().mean()
            if markers is not None and len(markers):
                selected=recon[:,markers]*std[:,markers]+mean[:,markers]
                loss=loss+0.5*correlation_loss(selected,x[:,markers])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            value=float(loss.detach())
            if value<best:best=value;best_weights=state(model)
            if epoch==1 or epoch%50==0:
                print('RNA VGAE',epoch,value,flush=True);history.append(dict(epoch=epoch,loss=value))
        model.load_state_dict(best_weights);model.eval()
        with torch.no_grad():latent=model.encode(tensor,edge)[0]
        fitted=dict(kind=kind,model=model,mean=mean,std=std)
        torch.save(dict(kind=kind,model=best_weights,mean=mean.cpu(),std=std.cpu(),input_dim=x.shape[1],latent_dim=latent_dim),out/'representation.pt')
    else:
        # Peak AE -> spatial graph -> two-level VQ -> frozen probability decoder.
        ae=PeakAutoencoder(x.shape[1],256,64).to(device)
        opt=torch.optim.AdamW(ae.parameters(),lr=1e-3,weight_decay=1e-4)
        positive=((1-x.mean(0))/x.mean(0).clamp_min(.001)).clamp(1,30)
        history=[];rng=np.random.default_rng(rng_seed)
        for epoch in range(1,peak_epochs+1):
            ae.train();losses=[]
            for batch in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
                opt.zero_grad(set_to_none=True)
                loss=F.binary_cross_entropy_with_logits(ae(x[batch]),x[batch],pos_weight=positive)
                loss.backward();torch.nn.utils.clip_grad_norm_(ae.parameters(),5);opt.step();losses.append(float(loss.detach()))
            if epoch==1 or epoch%40==0:print('Peak AE',epoch,np.mean(losses),flush=True)
        ae.eval()
        with torch.no_grad():latent=ae.encoder(x)
        latent_mean,latent_std=standard(latent);v=(latent-latent_mean)/latent_std
        codebook_size=min(256,len(x))
        model=SpatialVQAutoencoder(64,128,latent_dim,codebook_size,2).to(device)
        # KMeans initialization is fit only to the supplied observed representation.
        model.eval()
        with torch.no_grad():
            residual=model.encode(v,edge)
            for cb in model.codebooks:
                c=KMeans(n_clusters=codebook_size,random_state=rng_seed,n_init=3).fit(residual.cpu().numpy()).cluster_centers_
                cb.weight.copy_(torch.as_tensor(c,device=device));residual=residual-cb(torch.cdist(residual,cb.weight).argmin(1))
        opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
        for epoch in range(1,epochs+1):
            model.train();opt.zero_grad(set_to_none=True)
            recon,h,q,ids,vql,entropy=model(v,edge,temperature=max(.1,.8*(.15**(epoch/epochs))))
            loss=F.mse_loss(recon,v)+.1*vql+.05*entropy
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            if epoch==1 or epoch%50==0:
                value=float(loss.detach());print('ATAC spatial residual VQ',epoch,value,'active',int(torch.unique(ids[:,0]).numel()),flush=True)
                history.append(dict(epoch=epoch,loss=value,active_codes=int(torch.unique(ids[:,0]).numel())))
        model.eval()
        with torch.no_grad():latent=model.quantize(model.encode(v,edge))[0]
        fitted=dict(kind=kind,model=model,mean=latent_mean,std=latent_std,peak_ae=ae)
        torch.save(dict(kind=kind,model=state(model),peak_ae=state(ae),mean=latent_mean.cpu(),std=latent_std.cpu(),input_dim=x.shape[1],latent_dim=latent_dim,codebook_size=codebook_size),out/'representation.pt')
    pd.DataFrame(history).to_csv(out/'representation_history.csv',index=False)
    for p in fitted['model'].parameters():p.requires_grad_(False)
    if kind=='atac':
        for p in fitted['peak_ae'].parameters():p.requires_grad_(False)
    return latent.detach(),fitted

def decode(z,fitted):
    if fitted['kind']=='adt':return (z*fitted['std']+fitted['mean']).clamp_min(0)
    value=fitted['model'].decoder(z)*fitted['std']+fitted['mean']
    return fitted['peak_ae'].decoder(value).sigmoid() if fitted['kind']=='atac' else value.clamp_min(0)

def restore_representation(path,device):
    p=torch.load(path,map_location='cpu',weights_only=False)
    f=dict(kind=p['kind'],mean=p['mean'].to(device),std=p['std'].to(device),model=None)
    if p['kind']=='rna':f['model']=SpatialVGAE(p['input_dim'],256,p['latent_dim']).to(device)
    elif p['kind']=='atac':
        f['model']=SpatialVQAutoencoder(64,128,p['latent_dim'],p.get('codebook_size',256),2).to(device)
        f['peak_ae']=PeakAutoencoder(p['input_dim'],256,64).to(device)
        f['peak_ae'].load_state_dict(p['peak_ae']);f['peak_ae'].eval()
    if f['model'] is not None:f['model'].load_state_dict(p['model']);f['model'].eval()
    for key in ['model','peak_ae']:
        if f.get(key) is not None:
            for v in f[key].parameters():v.requires_grad_(False)
    return f

def source_encoding(x,q,kind,rx,qx,out,source_epochs=300,alignment_epochs=150,rng_seed=666,branch='aligned'):
    """Shared source weights and disconnected graphs; no independent codebooks."""
    device=x.device;n=len(x);out.mkdir(exist_ok=True)
    if (out/'conditions.pt').exists():
        return torch.load(out/'conditions.pt',map_location=device,weights_only=False)
    graph=torch.as_tensor(np.concatenate([edges(rx),edges(qx,offset=n)],1),device=device,dtype=torch.long)
    if kind=='adt':
        mean,std=standard(x);raw=torch.cat([(x-mean)/std,(q-mean)/std])
    elif kind=='rna':
        joined=torch.cat([x,q]);mean,std=standard(x)
        # Reference centering and common PCA make the large shared feature space manageable.
        torch.manual_seed(rng_seed)
        _,_,basis=torch.pca_lowrank((joined-mean)/std,q=min(64,*joined.shape),center=False,niter=3)
        raw=((joined-mean)/std)@basis
        torch.save(dict(mean=mean.cpu(),std=std.cpu(),basis=basis.cpu()),out/'source_pca.pt')
    else:
        joined=torch.cat([x,q]);idf=torch.log1p(n/(1+x.sum(0)))
        tfidf=torch.log1p(joined/joined.sum(1,keepdim=True).clamp_min(1)*idf*10000)
        torch.manual_seed(rng_seed);mean=tfidf.mean(0)
        _,_,basis=torch.pca_lowrank(tfidf,q=min(65,*tfidf.shape),center=True,niter=3)
        raw=(tfidf-mean)@basis[:,1:]
        torch.save(dict(idf=idf.cpu(),mean=mean.cpu(),basis=basis.cpu()),out/'source_lsi.pt')
    m,s=standard(raw[:n]);raw=(raw-m)/s
    if kind=='atac':
        codebook_size=min(512,len(raw))
        model=SpatialVQAutoencoder(raw.shape[1],128,64,codebook_size,2).to(device)
        model.eval()
        with torch.no_grad():
            residual=model.encode(raw,graph)
            for cb in model.codebooks:
                centers=KMeans(n_clusters=codebook_size,random_state=rng_seed,n_init=3).fit(residual.cpu().numpy()).cluster_centers_
                cb.weight.copy_(torch.as_tensor(centers,device=device));residual=residual-cb(torch.cdist(residual,cb.weight).argmin(1))
        opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
        for epoch in range(1,source_epochs+1):
            model.train();opt.zero_grad(set_to_none=True)
            recon,h,qz,ids,vql,entropy=model(raw,graph,max(.1,.7*(.15**(epoch/source_epochs))))
            loss=F.mse_loss(recon,raw)+.1*vql+.05*entropy
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            if epoch==1 or epoch%100==0:print('Shared ATAC VQ',epoch,float(loss),int(torch.unique(ids[:,0]).numel()),flush=True)
        model.eval()
        with torch.no_grad():plain=model.quantize(model.encode(raw,graph))[0]
        torch.save(dict(model=state(model),input_dim=raw.shape[1],codebook_size=codebook_size),out/'shared_source_vq.pt')
    elif kind=='adt':plain=raw
    else:plain=raw
    if branch=='plain':
        result=dict(plain_reference=plain[:n].detach(),plain_query=plain[n:].detach())
        torch.save({k:v.cpu() for k,v in result.items()},out/'conditions.pt')
        return result
    # Spatial graph attention autoencoder, then MNN triplet fine-tuning.
    aligner=GraphConditionAligner(plain.shape[1],min(64,plain.shape[1])).to(device)
    opt=torch.optim.AdamW(aligner.parameters(),lr=1e-3,weight_decay=1e-4)
    pm,ps=standard(plain[:n]);v=(plain-pm)/ps
    anchor_i=anchor_j=None
    for epoch in range(1,alignment_epochs+1):
        aligner.train();opt.zero_grad(set_to_none=True);z,recon=aligner(v,graph)
        loss=F.mse_loss(recon,v)
        if epoch>alignment_epochs//2:
            if anchor_i is None:
                with torch.no_grad():
                    distance=torch.cdist(z[:n],z[n:]);rq=distance.topk(min(5,len(z)-n),largest=False).indices
                    qr=distance.T.topk(min(5,n),largest=False).indices
                    ai=torch.arange(n,device=device)[:,None].expand_as(rq).flatten();aj=rq.flatten()
                    keep=(qr[aj]==ai[:,None]).any(1);anchor_i=ai[keep];anchor_j=aj[keep]+n
            if len(anchor_i):
                neg=torch.randint(n,len(z),(len(anchor_i),),device=device)
                loss=loss+.05*F.triplet_margin_loss(z[anchor_i],z[anchor_j],z[neg],margin=1)
        loss.backward();torch.nn.utils.clip_grad_norm_(aligner.parameters(),5);opt.step()
    aligner.eval()
    with torch.no_grad():aligned=aligner(v,graph)[0]
    result=dict(plain_reference=plain[:n].detach(),plain_query=plain[n:].detach(),
        aligned_reference=aligned[:n].detach(),aligned_query=aligned[n:].detach())
    torch.save({k:v.cpu() for k,v in result.items()},out/'conditions.pt')
    torch.save(dict(model=state(aligner),mean=pm.cpu(),std=ps.cpu()),out/'mnn_aligner.pt')
    save(out/'alignment.json',dict(reference_spots=n,query_spots=len(q),source_modality=kind,
        disconnected_section_graphs=True,MNN_anchors=0 if anchor_i is None else len(anchor_i),
        query_target_read=False,representation='Direct continuous ADT; reference-scaled common RNA PCA; shared ATAC spatial two-level VQ'))
    del aligner;gc.collect();torch.cuda.empty_cache()
    return result

def train_candidate(condition,target,truth,raw_truth,fitted,markers,out,configuration,epochs,projection=None,rng_seed=666,validation_fraction=.2,batch_size=256):
    out.mkdir(parents=True,exist_ok=True);device=target.device
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    seed(rng_seed);n=len(target);order=np.random.default_rng(rng_seed).permutation(n)
    if n<4:raise ValueError('At least four paired reference spots are required')
    nv=min(n-2,max(2,int(validation_fraction*n)));validation=order[:nv];training=order[nv:]
    cm,cs=standard(condition,training);ym,ys=standard(target,training)
    c=(condition-cm)/cs;y=(target-ym)/ys
    model=ResidualDenoiser(c.shape[1],target.shape[1],configuration['dim'],configuration['layers'],configuration['residual']).to(device)
    ddpm=GaussianDDPM(100,'cosine',device)
    opt=torch.optim.AdamW(model.parameters(),lr=configuration['lr'],weight_decay=1e-4)
    generator=np.random.default_rng(rng_seed+1000);best=-np.inf;best_weights=None;history=[];stale=0
    evaluation_columns=markers if len(markers) else np.arange(min(truth.shape[1],512))
    # A fixed terminal-noise bank screens checkpoints cheaply. Final candidate
    # selection below still uses full 100-step DDPM reference validation draws.
    bank=torch.randn((2,len(validation),target.shape[1]),device=device,
        generator=torch.Generator(device=device).manual_seed(rng_seed+2000))
    save(out/'reference_split.json',dict(seed=rng_seed,training=training,validation=validation))
    # Freeze a validation gene subset before training, unrelated to query outcomes.
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        batches=np.array_split(generator.permutation(training),max(1,int(np.ceil(len(training)/batch_size))))
        for batch in batches:
            mean=model.mean(c[batch])
            clean=y[batch]-mean.detach() if model.residual else y[batch]
            t=torch.randint(100,(len(batch),),device=device);eps=torch.randn_like(clean)
            noisy=ddpm.noise(clean,t,eps)
            prediction=model(noisy,t,c[batch])
            prediction_full=prediction+mean if model.residual else prediction
            loss=F.mse_loss(prediction,clean)
            if model.residual:loss=loss+F.mse_loss(mean,y[batch])
            if configuration['aux']:
                decoded=decode(prediction_full*ys+ym,fitted)
                values=decoded@projection if projection is not None else decoded[:,evaluation_columns]
                actual=raw_truth[batch] if projection is not None else raw_truth[batch][:,evaluation_columns] if raw_truth is not None else truth[batch][:,evaluation_columns]
                loss=loss+configuration['aux']*correlation_loss(values,actual)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diffusion training loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
        if epoch==1 or epoch%50==0 or epoch==epochs:
            model.eval()
            with torch.no_grad():
                terminal=torch.full((len(validation),),99,device=device,dtype=torch.long)
                clean_estimate=torch.stack([model(noise,terminal,c[validation]) for noise in bank]).mean(0)
                if model.residual:clean_estimate=clean_estimate+model.mean(c[validation])
                z=clean_estimate*ys+ym
            decoded=decode(z,fitted)
            actual=raw_truth[validation] if projection is not None else raw_truth[validation][:,evaluation_columns] if raw_truth is not None else truth[validation][:,evaluation_columns]
            coefficient=corr(actual,decoded@projection if projection is not None else decoded[:,evaluation_columns])
            score=float(coefficient.nanmean()) if torch.isfinite(coefficient).any() else None
            mse=float(F.mse_loss(z,target[validation]))
            # Protein/gene PCC is primary; residual latent fidelity breaks ties only.
            criterion=(score if score is not None else 0.)-.001*mse
            entry=dict(epoch=epoch,loss=float(np.mean(losses)),validation_PCC=score,validation_latent_MSE=mse,criterion=criterion)
            history.append(entry);print('DIFFUSION',configuration['name'],entry,flush=True)
            if criterion>best+1e-5:
                best=criterion;best_weights=state(model);best_entry=entry;stale=0
            else:stale+=1
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            if stale>=5 and epoch>=300:break
    torch.save(dict(model=best_weights,cm=cm.cpu(),cs=cs.cpu(),ym=ym.cpu(),ys=ys.cpu(),config=configuration),out/'best.pt')
    # Report full-DDPM reference validation after fixed-bank checkpoint selection.
    model.load_state_dict(best_weights)
    with torch.no_grad():
        z=generate(model,ddpm,c[validation],draws=4)*ys+ym
        decoded=decode(z,fitted)
        actual=raw_truth[validation] if projection is not None else raw_truth[validation][:,evaluation_columns] if raw_truth is not None else truth[validation][:,evaluation_columns]
        coefficient=corr(actual,decoded@projection if projection is not None else decoded[:,evaluation_columns])
        actual_score=float(coefficient.nanmean()) if torch.isfinite(coefficient).any() else None
        actual_mse=float(F.mse_loss(z,target[validation]))
    summary=dict(**configuration,**best_entry,selection='Fixed-bank reference checkpoint screen; full-DDPM reference validation reported for this fixed configuration; no query target or labels',
        checkpoint_screen_PCC=best_entry['validation_PCC'],completed_epochs=epoch)
    summary.update(validation_PCC=actual_score,validation_latent_MSE=actual_mse,criterion=(actual_score if actual_score is not None else 0.)-.001*actual_mse)
    save(out/'complete.json',summary)
    del model,opt;gc.collect();torch.cuda.empty_cache()
    return summary
