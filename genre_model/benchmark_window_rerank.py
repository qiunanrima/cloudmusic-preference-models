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
    def diffusion(x, repeats=8, seed=2026, absolute=False, timesteps=(5,15,30,50), return_errors=False,
                  antithetic=False, repeat_offset=0):
        z = ((x-feat["mean"])/feat["std"]).astype(np.float32)
        background, personal = [score_vectors(net,z,alpha,device,repeats=repeats,seed=seed,
                                               absolute=absolute,timesteps=timesteps,
                                               antithetic=antithetic, repeat_offset=repeat_offset)
                                for net in reversed(nets)]
        if return_errors:
            return personal, background
        return background - personal
    return diffusion


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    with np.load(OUT/"archive_windows_20261130.npz") as d:
        files, delta = d["files"], d["delta"]
        archived = {name:d[name].mean(axis=1) for name in ("RelativeDiff","RelativeAR")}
    windows = []
    for f in files:
        with np.load(CACHE/(f+".npz")) as d:
            windows.append(d["windows"])
    x = np.stack(windows)
    coarse = np.array([2,7,12])
    other = np.setdiff1d(np.arange(15),coarse)
    results = {}
    for name, reference in archived.items():
        compute = scorer(name,device)
        compute(x[:2].reshape(-1,1024))
        timing = {"full":[],"two_stage":[]}
        for mode in ("full","two_stage","two_stage","full","full","two_stage"):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if mode == "full":
                values = compute(x.reshape(-1,1024)).reshape(-1,15).mean(axis=1)
                top = np.argsort(-values,kind="stable")[:100]
            else:
                first = compute(x[:,coarse].reshape(-1,1024)).reshape(-1,3)
                pool = np.argsort(-first.mean(axis=1),kind="stable")[:len(x)//2]
                rest = compute(x[pool][:,other].reshape(-1,1024)).reshape(-1,12)
                values = (first[pool].sum(axis=1)+rest.sum(axis=1))/15
                top = pool[np.argsort(-values,kind="stable")[:100]]
            torch.cuda.synchronize()
            timing[mode].append(time.perf_counter()-start)
            expected = reference if mode=="full" else reference[pool]
            np.testing.assert_allclose(values,expected,atol=.0002,rtol=.0002)
        exact = np.argsort(-reference,kind="stable")[:100]
        results[name] = dict(seconds=timing,overlap=len(set(top)&set(exact)),
                             plays_full=int(delta[exact].sum()),plays_two_stage=int(delta[top].sum()))
        print(name,results[name],flush=True)
    (OUT/"rerank_timing_20261130.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
