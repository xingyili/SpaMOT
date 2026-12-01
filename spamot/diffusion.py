"""SpaMOT 100-step ancestral DDPM inference with fixed noise seeds."""
import math
import numpy as np
import torch
from torch import nn

class GaussianDDPM:
    def __init__(self, steps, schedule, device):
        self.steps, self.device = steps, device
        if schedule == 'linear': beta = torch.linspace(1e-4, 0.02, steps, device=device)
        elif schedule == 'cosine':
            t = torch.linspace(0, 1, steps+1, device=device)
            cumulative = torch.cos((t+0.008)/1.008*math.pi/2).square()
            cumulative = cumulative/cumulative[0]
            beta = (1-cumulative[1:]/cumulative[:-1]).clamp(1e-4, 0.999)
        else: raise ValueError(f'Unknown beta schedule: {schedule}')
        self.beta = beta; self.alpha = 1-beta
        self.abar = self.alpha.cumprod(0)
        self.previous = torch.cat([torch.ones(1, device=device), self.abar[:-1]])
        self.posterior_variance = beta*(1-self.previous)/(1-self.abar)

    def noise(self, clean, t, epsilon):
        return self.abar[t, None].sqrt()*clean+(1-self.abar[t, None]).sqrt()*epsilon

    @torch.no_grad()
    def sample(self, model, condition, target_dim, generator, batch_size=256):
        model.eval(); chunks = []
        for start in range(0, len(condition), batch_size):
            c = torch.as_tensor(condition[start:start+batch_size], device=self.device)
            z = torch.randn((len(c), target_dim), device=self.device, generator=generator)
            for i in reversed(range(self.steps)):
                t = torch.full((len(c),), i, device=self.device, dtype=torch.long)
                epsilon = model(z, t, c)
                predicted_clean = ((z-(1-self.abar[i]).sqrt()*epsilon)/self.abar[i].sqrt()).clamp(-6, 6)
                # Exact DDPM posterior mean, parameterized through the predicted clean latent.
                mean = self.beta[i]*self.previous[i].sqrt()/(1-self.abar[i])*predicted_clean
                mean = mean+(1-self.previous[i])*self.alpha[i].sqrt()/(1-self.abar[i])*z
                if i:
                    noise = torch.randn(z.shape, device=z.device, generator=generator)
                    z = mean+self.posterior_variance[i].sqrt()*noise
                else: z = mean
            chunks.append(z.cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)

class NoiseAdapter(nn.Module):
    def __init__(self,model,ddpm):super().__init__();self.model=model;self.ddpm=ddpm
    def forward(self,noisy,t,c):
        clean=self.model(noisy,t,c);a=self.ddpm.abar[t,None]
        return (noisy-a.sqrt()*clean)/(1-a).sqrt()

@torch.no_grad()
def generate(model,ddpm,condition,draws=4):
    model.eval();out=[];adapted=NoiseAdapter(model,ddpm)
    for repeat in range(draws):
        generator=torch.Generator(device=condition.device).manual_seed(1666+repeat)
        sampled=ddpm.sample(adapted,condition.cpu().numpy(),model.mean[-1].out_features,generator,batch_size=256)
        out.append(torch.as_tensor(sampled,device=condition.device))
    z=torch.stack(out).mean(0)
    if model.residual:z=z+model.mean(condition)
    return z
