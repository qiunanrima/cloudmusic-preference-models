"""Local, aggregate-only background mechanism and retrospective clip audit."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

import audit_recent_seed_audio_20261214 as frozen


NUMERIC = Path('F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz')
METHODS = ('A', '-G', 'B')
Error = frozen.Error


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise Error('invalid vectors')
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise Error('invalid vector norms')
    return x / norms[:, None]


def score(x, references, seeds, keep=None):
    """Arithmetic mean of cosines; reference centroids are NOT renormalized."""
    cosine = x @ references.T
    seeds = np.asarray(seeds, dtype=bool)
    if seeds.shape != (len(references),) or not seeds.any():
        raise Error('invalid seeds')
    if keep is None:
        keep = np.ones(cosine.shape, dtype=bool)
    if keep.shape != cosine.shape:
        raise Error('invalid recording mask')
    seed_keep = keep & seeds[None, :]
    if (keep.sum(axis=1) == 0).any() or (seed_keep.sum(axis=1) == 0).any():
        raise Error('empty reference')
    a = np.where(seed_keep, cosine, 0.).sum(axis=1) / seed_keep.sum(axis=1)
    g = np.where(keep, cosine, 0.).sum(axis=1) / keep.sum(axis=1)
    return np.column_stack((a, -g, a - g))


def auc(positive, unchanged):
    if not len(positive) or not len(unchanged):
        return None
    delta = np.asarray(positive)[:, None] - np.asarray(unchanged)[None, :]
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


def mechanism(scores, growth):
    scores = np.asarray(scores, dtype=np.float64)
    growth = np.asarray(growth, dtype=bool)
    if scores.shape != (len(growth), 3) or not np.isfinite(scores).all():
        raise Error('invalid mechanism input')
    g = -scores[:, 1]
    cuts = np.quantile(g, [.25, .5, .75], method='linear')
    bands = np.searchsorted(cuts, g, side='left')

    def cell(mask):
        pos, neg = mask & growth, mask & ~growth
        return {'songs': int(mask.sum()), 'growth': int(pos.sum()),
                'unchanged': int(neg.sum()), 'pairs': int(pos.sum() * neg.sum()),
                'auc': {m: auc(scores[pos, i], scores[neg, i])
                        for i, m in enumerate(METHODS)}}

    cells = [dict(band=i + 1, **cell(bands == i)) for i in range(4)]
    pairs = sum(c['pairs'] for c in cells)
    ra, rg = rankdata(scores[:, 0]), rankdata(g)
    rho = None if np.ptp(ra) == 0 or np.ptp(rg) == 0 else float(np.corrcoef(ra, rg)[0, 1])
    return {'global': cell(np.ones(len(growth), dtype=bool)), 'G_quartile_cuts': cuts.tolist(),
            'G_bands': cells, 'within_G_band': {'pairs': pairs, 'auc': {
                m: sum(c['pairs'] * c['auc'][m] for c in cells if c['pairs']) / pairs
                if pairs else None for m in METHODS}}, 'spearman_A_G': rho}


def clip_summary(groups, endpoints, scores):
    groups, endpoints, scores = np.asarray(groups), np.asarray(endpoints), np.asarray(scores)
    n = len(groups)
    if (groups.shape != (n,) or groups.dtype.kind not in 'iu' or n == 0
            or endpoints.ndim != 2 or endpoints.shape[1] != 3
            or endpoints.dtype.kind not in 'iu' or not len(endpoints)
            or scores.shape != (n, 3, 3) or not np.isfinite(scores).all()):
        raise Error('invalid clip evaluation')
    if (endpoints[:, 0].min() < 0 or endpoints[:, 0].max() >= n
            or endpoints[:, 1:].min() < 0 or endpoints[:, 1:].max() > 2
            or (endpoints[:, 1] == endpoints[:, 2]).any()
            or len(np.unique(endpoints, axis=0)) != len(endpoints)):
        raise Error('invalid preference pairs')
    # Pool strict pairs within source song, then give every source song equal weight.
    s, preferred, other = endpoints.T
    delta = scores[s, preferred] - scores[s, other]
    correctness = (delta > 0) + .5 * (delta == 0)
    pair_groups = groups[s]
    unique = np.unique(groups)
    if set(unique) != set(pair_groups):
        raise Error('song without strict pairs')
    per_song = np.stack([correctness[pair_groups == g].mean(axis=0) for g in unique])
    difference = per_song[:, 2] - per_song[:, 0]
    rng = np.random.default_rng(2026)
    boot = difference[rng.integers(0, len(unique), size=(10_000, len(unique)))].mean(axis=1)
    return {'songs': len(unique), 'observations': n, 'pairs': len(endpoints),
            'song_equal_concordance': dict(zip(METHODS, per_song.mean(axis=0).tolist())),
            'B_minus_A': float(difference.mean()),
            'B_minus_A_bootstrap_95_percentile': np.quantile(boot, [.025, .975]).tolist(),
            'B_vs_A_song_wins_ties_losses': [int((difference > 0).sum()),
                                            int((difference == 0).sum()),
                                            int((difference < 0).sum())],
            'bootstrap_replicates': 10_000, 'bootstrap_rng': 'numpy default_rng(2026)'}


def provenance(baseline, outputs):
    """Check existing local aggregate report, never print its per-song records.

    Numeric baseline scores link the eligible row sequence to the old report;
    enumeration indices do not establish chronological listening round numbers.
    """
    matches = []
    for path in outputs.glob('*.json'):
        try:
            d = json.loads(path.read_text(encoding='utf-8-sig'))
            if (not isinstance(d, dict) or not isinstance(d.get('metadata'), dict)
                    or d['metadata'].get('schema') != 'retrospective-blind-fixed-diffusion-v1'):
                continue
            eligible, indices, pair_count = [], [], 0
            for r in d['rounds']:
                if r.get('status') == 'excluded_retake_pending_manual_review':
                    continue
                for song in r['songs']:
                    if song.get('pair_count', 0) > 0 and song.get('score_vector') is not None:
                        eligible.append(song['score_vector'])
                        indices.append(r['round_index'])
                        pair_count += song['pair_count']
            if (pair_count == 132 and d['coverage']['observations_evaluated'] == 60
                    and np.array_equal(np.asarray(eligible, dtype=np.float64), baseline)):
                matches.append({'considered_rounds': d['coverage']['rounds_considered'],
                                'eligible_rounds': len(set(indices)),
                                'eligible_report_index_min_max': [min(indices), max(indices)],
                                'first_enumerated_report_round_eligible':
                                    min(r['round_index'] for r in d['rounds']) in indices})
        except Exception:
            continue
    return {'matching_existing_reports': len(matches), 'coverage': matches,
            'chronological_feedback_rounds_confirmed': False,
            'first_listening_round_inclusion': 'unconfirmed: numeric archive has no round mapping; '
             'report indices enumerate sorted paths, not chronological listening rounds'}


def evaluate(raws, model_raws, numeric_raw, outputs=NUMERIC.parent):
    validated = frozen.evaluate(raws, model_raws)
    _, ids, _ = frozen.prior.audit.forecast_audit._forecast(frozen.prior.audit._json(raws[0]))
    ids = sorted(ids)
    counts = [frozen.prior.audit._counts(frozen.prior.audit._json(r), set(ids), label)[0]
              for r, label in zip(raws[1:], ('baseline', 'checkpoint', 'endpoint'), strict=True)]
    seeds = np.array([counts[1][s] > counts[0][s] for s in ids])
    with np.load(BytesIO(model_raws['model.npz']), allow_pickle=False) as z:
        vectors, groups = frozen.map_audio(ids, frozen.prior.audit._json(model_raws['songs.json']),
                                          z['vectors'], z['recording_groups'])
    candidates = ~seeds
    scores = score(vectors[candidates], vectors, seeds,
                   groups[candidates, None] != groups[None, :])
    growth = np.array([counts[2][s] > counts[1][s] for s, c in zip(ids, candidates) if c])
    with np.load(BytesIO(numeric_raw), allow_pickle=False) as z:
        clips = np.asarray(z['clip_unit_vectors'], dtype=np.float64)
        song_groups, pairs = z['song_group'], z['pair_endpoints']
        baseline = z['frozen_relative_diffusion_scores']
    if clips.shape != (60, 3, vectors.shape[1]) or pairs.shape != (132, 3):
        raise Error('unexpected frozen clip coverage')
    clip_scores = score(unit_rows(clips.reshape(-1, clips.shape[-1])), vectors, seeds).reshape(60, 3, 3)
    transfer = clip_summary(song_groups, pairs, clip_scores)
    if transfer['songs'] != 60:
        raise Error('unexpected source song coverage')
    return {'schema': 'background-transfer-20261214-v1',
            'sha256': {'frozen_six_inputs': validated['sha256'] +
                       [validated['model_sha256'][n] for n in frozen.MODEL_DIGESTS],
                       'numeric_npz': hashlib.sha256(numeric_raw).hexdigest()},
            'coverage': validated['coverage'], 'mechanism': mechanism(scores, growth),
            'retrospective_same_song_clips': transfer,
            'feedback_round_provenance': provenance(baseline, Path(outputs))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        with open(os.devnull, 'w') as silent, redirect_stdout(silent), redirect_stderr(silent):
            result = evaluate([frozen.prior.audit._read(p) for p in frozen.prior.DEFAULT_PATHS],
                              {n: frozen.prior.audit._read(frozen.MODEL_DIR / n)
                               for n in frozen.MODEL_DIGESTS}, NUMERIC.read_bytes())
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    except Exception:
        parser.exit(2, 'Aggregate evaluation failed; private details suppressed.\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
