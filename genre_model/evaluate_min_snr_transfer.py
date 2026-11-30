"""Matched continuation of October diffusion networks, evaluated on later additions."""
import csv
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT, load
from msclap_audio import default_vector_cache, read_vectors
from train_conditional_diffusion import (ConditionalDenoiser, TAG_FIELDS, NUMERIC_FIELDS,
                                         MAX_TAG_VALUES, losses, noise_schedule, score_vectors)


def main():
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    personal = DIRS["conditional_diffusion"]
    bg = DIRS["diffusion_background"]
    features = joblib.load(personal / "features.joblib")
    def norm(x):
        return ((x-features["mean"])/features["std"]).astype(np.float32)
    paths, vectors = read_vectors(default_vector_cache())
    lookup = {Path(p).name:v for p,v in zip(paths,vectors)}
    with (OUT/"outside_likes_20261130.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labels = np.array([r["new_like"]=="True" for r in rows])
    windows = []
    for r, liked in zip(rows,labels):
        if liked:
            with np.load(CACHE/(r["file"]+".npz")) as d:
                windows.append(d["windows"])
        else:
            windows.append(np.load(CACHE.parent/"outside_windows_20261130"/(r["file"]+".npy")))
    query = norm(np.concatenate(windows))
    scores = {}
    for seed in (731,2026,319):
        for mode in ("uniform","min_snr"):
            branch = []
            for folder, names in [(personal,load(personal/"split.json")["train"]),
                                  (bg,load(bg/"split.json")["background_train"])]:
                assert set(names).isdisjoint(r["file"] for r in rows)
                x = torch.tensor(norm(np.stack([lookup[n] for n in names])),device=dev)
                ck = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
                net = ConditionalDenoiser(ck["vocabulary_sizes"]).to(dev)
                net.load_state_dict(ck["state_dict"])
                alpha = noise_schedule(ck["steps"],dev)
                snr = alpha/(1-alpha)
                weights = torch.clamp(snr,max=5)/snr
                weights = weights/weights.mean()
                optimizer = torch.optim.AdamW(net.parameters(),lr=1e-5)
                torch.manual_seed(seed)
                net.train()
                tags = torch.zeros((128,len(TAG_FIELDS),MAX_TAG_VALUES),device=dev,dtype=torch.long)
                numeric = torch.zeros((128,len(NUMERIC_FIELDS)),device=dev)
                for _ in range(80):
                    batch = x[torch.randint(len(x),(128,),device=dev)]
                    t = torch.randint(len(alpha),(128,),device=dev)
                    loss = losses(net,batch,t,torch.randn_like(batch),alpha,tags,numeric,numeric)
                    if mode=="min_snr":
                        loss = loss*weights[t]
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
                branch.append(score_vectors(net,query,alpha,dev,repeats=8))
            result = (branch[1]-branch[0]).reshape(-1,15)
            scores[f"{mode}_{seed}"] = result
            for v in (result[:,7],result.mean(axis=1)):
                print(seed,mode,round(roc_auc_score(labels,v),4),
                      int(labels[np.argsort(-v,kind="stable")[:10]].sum()),flush=True)
    np.savez_compressed(OUT/"min_snr_transfer_20261130.npz",files=[r["file"] for r in rows],
                        new_like=labels,**scores)


if __name__=="__main__":
    main()
