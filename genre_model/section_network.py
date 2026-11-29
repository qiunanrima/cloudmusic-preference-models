"""Small neural attention pooler initialized to the fixed section formula."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_sections import pool
from window_replay import fit_ridge


class SectionNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim + 4, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.head = nn.Linear(dim, 1)

    def forward(self, vectors, descriptors, prior):
        inputs = torch.cat((vectors, descriptors), dim=-1)
        adjustments = self.gate(inputs).squeeze(-1)
        weights = torch.softmax(prior + adjustments, dim=1)
        x = F.normalize((weights.unsqueeze(-1) * vectors).sum(dim=1), dim=1)
        return self.head(x).squeeze(-1), weights


def tensors(fields):
    return [torch.as_tensor(v, dtype=torch.float32) for v in fields]


def train(fields, y, learn_weights=True):
    torch.set_num_threads(4)
    torch.manual_seed(731)
    x, _, _ = pool(*fields, np.zeros(4))
    coef, bias = fit_ridge(x, y)
    model = SectionNetwork(x.shape[1])
    model.gate.requires_grad_(learn_weights)
    with torch.no_grad():
        model.head.weight.copy_(torch.tensor(coef[None]))
        model.head.bias.fill_(bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    v, d, p = tensors(fields)
    targets = torch.tensor(y, dtype=torch.float32)
    prior_weights = torch.softmax(p, dim=-1)
    for _ in range(30):
        for ids in torch.randperm(len(y)).split(96):
            prediction, weights = model(v[ids], d[ids], p[ids])
            loss = (F.mse_loss(prediction, targets[ids]) + model.head.weight.square().sum() / len(y)
                    + .1 * (weights - prior_weights[ids]).square().sum(dim=1).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def main():
    import argparse
    import json
    from pathlib import Path
    from cache_liked_windows import CACHE, MODEL
    from learned_sections import describe
    from msclap_audio import AudioEmbedder, PREPROCESS_ID
    from preference_knn import PreferenceModel
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--out", type=Path, required=True)
    query = sub.add_parser("predict")
    query.add_argument("audio", type=Path)
    query.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        ref = PreferenceModel(MODEL)
        ids = np.flatnonzero(np.isfinite(ref.counts))
        rows = []
        for i in ids:
            with np.load(CACHE / (ref.rows[i]["文件"] + ".npz")) as data:
                if str(data["protocol"]) != PREPROCESS_ID:
                    raise ValueError("Window preprocessing mismatch")
                rows.append(describe(data["windows"]))
        model = train([np.stack(field) for field in zip(*rows)], np.log1p(ref.counts[ids]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_suffix(".tmp.pt")
        torch.save({"state": model.state_dict(), "protocol": PREPROCESS_ID,
                    "dim": ref.vectors.shape[1], "training_songs": len(ids)}, temp)
        temp.replace(args.out)
        return
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    if saved["protocol"] != PREPROCESS_ID:
        raise ValueError("Model preprocessing mismatch")
    model = SectionNetwork(saved["dim"])
    model.load_state_dict(saved["state"])
    blocks = AudioEmbedder().embed_file(args.audio, blocks=15)
    fields = describe(blocks)
    with torch.inference_mode():
        score, weights = model.eval()(*tensors([x[None] for x in fields]))
    valid = np.isfinite(fields[-1])
    from msclap_audio import adaptive_pool
    _, sections = adaptive_pool(blocks, np.zeros(len(blocks)))
    details = [{"start": s["start_fraction"], "end": s["end_fraction"],
                "formula_weight": s["weight"], "neural_weight": float(w)}
               for s, w in zip(sections, weights[0].numpy()[valid])]
    print(json.dumps({"file": str(args.audio), "predicted_log_replay": score.item(),
                      "sections": details}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
