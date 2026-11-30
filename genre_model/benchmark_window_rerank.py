"""Time actual model inference and list construction, starting with cached embeddings."""
import json
import time

import joblib
import numpy as np
import torch
from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT
from score_ar_preference import load_net
from train_ar_preference import score
from train_conditional_diffusion import ConditionalDenoiser, noise_schedule, score_vectors


def scorer(name, device):
    if name == "RelativeAR":
        folder = DIRS["ar_preference"]
        feat = joblib.load(folder / "features.joblib")
        nets = [load_net(folder / f"model_{b}.pt", device) for b in ("personal","background")]
        def ar(x):
            z = (feat["pca"].transform(x)/feat["scale"]).astype(np.float32)
            return score(nets[0],z,device)-score(nets[1],z,device)
        return ar
    feat = joblib.load(DIRS["conditional_diffusion"] / "features.joblib")
    nets = []
    for key in ("conditional_diffusion","diffusion_background"):
        c = torch.load(DIRS[key]/"model.pt",map_location="cpu",weights_only=True)
        net = ConditionalDenoiser(c["vocabulary_sizes"]).to(device)
        net.load_state_dict(c["state_dict"])
        nets.append(net)
    alpha = noise_schedule(c["steps"],device)
    def diffusion(x, repeats=8, seed=2026, absolute=False, timesteps=(5,15,30,50)):
        z = ((x-feat["mean"])/feat["std"]).astype(np.float32)
        return (score_vectors(nets[1],z,alpha,device,repeats=repeats,seed=seed,absolute=absolute,timesteps=timesteps)
                - score_vectors(nets[0],z,alpha,device,repeats=repeats,seed=seed,absolute=absolute,timesteps=timesteps))
    return diffusion
