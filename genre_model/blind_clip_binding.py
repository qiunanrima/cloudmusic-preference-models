"""Bind received blind clips to both archives. Read-only, aggregate-only CLI."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

import benchmark_blind_pairwise_loso as loso
import blind_provenance as provenance
from blind_provenance import require
import retrospective_blind_fixed_diffusion as retro


def unique_index(keys):
    result = {}
    for i, key in enumerate(keys):
        require(key not in result)
        result[key] = i
    return result


def received(root, records, clarification):
    """Same single-entry, private-key fallback as the original two loaders."""
    _, confirmed, totals = provenance.feedback_counts(records, clarification)
    require(not totals['confirmed_has_raw'])
    first = clarification['first_presented_audio_directory']
    rows = []
    for name, (mapping, response) in sorted(records.items()):
        if response is None:
            continue
        directory = root / name
        require((directory / 'feedback.json').is_file() and (directory / 'private_key.json').is_file()
                and not (directory / 'manifest.json').exists())
        require(retro.song_entries(response) == {'.': response})
        manifest = {'source': mapping['source']}
        folder, paths = retro.song_inputs(directory, '.', response, manifest)
        require(retro.source_identity(folder, response, manifest) == mapping['source'])
        files = tuple(paths[k] for k in retro.LABELS)
        require(all(p.is_file() and p.is_relative_to(directory) for p in files))
        overrides = response.get('clip_overrides', {})
        retake = (directory / 'retake.json').is_file()
        require(retake == bool(overrides) and set(overrides) <= set(retro.LABELS))
        pairs = tuple(sorted((retro.LABELS.index(a), retro.LABELS.index(b))
                             for a, b in retro.preference_pairs(response)))
        require(pairs == provenance.strict_pairs(response))
        if name == first:
            require(pairs == confirmed and len(pairs) == 2)
        rows.append((files, pairs, name == first, len(overrides)))
    require(len(rows) == totals['mapped_responses'])
    unique_index(p for files, *_ in rows for p in files)
    return rows


def frozen(review, data):
    meta = review['metadata']
    require(meta['schema'] == 'retrospective-blind-fixed-diffusion-v1'
            and meta['clip_order'] == list(retro.LABELS) and meta['model'] == 'RelativeDiff'
            and meta['scoring'] == loso.BASELINE_SCORING_JSON and meta['larger_is_better'] is True
            and meta['frozen_predictions'] is False and meta['retakes_included_after_manual_review'] is True)
    songs = {}
    scores = []
    for item in review['rounds']:
        song, = item['songs']
        retake = item['retake_flag']
        require(item['status'] == ('included_after_manual_review' if retake else 'considered'))
        digest = song['features_sha256']
        require(digest not in songs)
        score = np.asarray(song['score_vector'], dtype=np.float64)
        require(score.shape == (3,) and np.isfinite(score).all())
        scores.append(score.tobytes())
        songs[digest] = (song, retake, scores[-1])
    unique_index(scores)  # Include the observations without strict comparisons.

    groups, vectors, endpoints, baseline = (data[k] for k in (
        'song_group', 'clip_unit_vectors', 'pair_endpoints', 'frozen_relative_diffusion_scores'))
    n = len(groups)
    require(groups.shape == (n,) and groups.dtype.kind in 'iu' and len(set(groups)) == n)
    require(vectors.shape == (n, 3, 1024) and vectors.dtype == np.float32 and np.isfinite(vectors).all())
    require(baseline.shape == (n, 3) and baseline.dtype == np.float64 and np.isfinite(baseline).all())
    by_unit = unique_index(v.tobytes() for v in vectors)
    by_score = unique_index(s.tobytes() for s in baseline)
    require(endpoints.shape == (len(endpoints), 3) and endpoints.dtype.kind in 'iu')
    edges = [[] for _ in range(n)]
    for row, a, b in endpoints.tolist():
        require(0 <= row < n and a in range(3) and b in range(3) and a != b)
        require((a, b) not in edges[row] and (b, a) not in edges[row])
        edges[row].append((a, b))
    coverage = review['coverage']
    require(all(edges) and coverage['pairs_evaluated'] == len(endpoints))
    require(coverage['unique_source_songs'] == coverage['observations_evaluated'] == n)
    require(coverage['songs_with_scores'] == len(songs))
    return songs, by_score, by_unit, [tuple(sorted(e)) for e in edges]


def audit(rows, review, data, encoder):
    songs, by_score, by_unit, edges = frozen(review, data)
    require(len(rows) == len(songs))
    keys = []
    changed = 0
    for files, *_ in rows:
        vectors = np.stack([encoder.embed_file(p) for p in files])
        require(vectors.shape == (3, 1024) and vectors.dtype == np.float32 and np.isfinite(vectors).all())
        digest = retro.features_sha256(vectors)
        unit = loso.unit_rows(vectors).tobytes()
        changed += int(unit != vectors.tobytes())
        keys.append((digest, unit))
    raw_counts = Counter(d for d, _ in keys)
    unit_counts = Counter(u for _, u in keys)
    result = dict(groups=len(rows), clips=3 * len(rows), changed_after_unit=changed,
                  hash_matches=0, vector_matches=0,
                  score_matches=0, dual_matches=0, directed_groups=0, directed_pairs=0,
                  no_comparisons=0, confirmed_groups=0, confirmed_pairs=0, replacements=0)
    for (_, pairs, first, overrides), (digest, unit) in zip(rows, keys, strict=True):
        # Both joins use only features and scores. No label, index or position breaks a tie.
        direct = by_unit.get(unit) if unit_counts[unit] == 1 else None
        result['vector_matches'] += int(direct is not None)
        if raw_counts[digest] != 1 or digest not in songs:
            continue
        result['hash_matches'] += 1
        song, retake, score = songs[digest]
        via_review = by_score.get(score)
        result['score_matches'] += int(via_review is not None)
        if unit_counts[unit] != 1 or retake != bool(overrides) or song['pair_count'] != len(pairs):
            continue
        if not pairs:
            if direct is None and via_review is None and song['pair_correctness'] is None:
                result['no_comparisons'] += 1
                result['replacements'] += overrides
            continue
        if direct is None or direct != via_review:
            continue
        result['dual_matches'] += 1
        if edges[direct] != pairs:
            continue
        labels = [(retro.LABELS[a], retro.LABELS[b]) for a, b in pairs]
        if retro.pair_correctness(song['score_vector'], labels) != song['pair_correctness']:
            continue
        result['directed_groups'] += 1
        result['directed_pairs'] += len(pairs)
        result['confirmed_groups'] += int(first)
        result['confirmed_pairs'] += len(pairs) if first else 0
        result['replacements'] += overrides
    result['verified'] = (result['hash_matches'] == len(rows)
                          and result['directed_groups'] == result['dual_matches'] == len(edges)
                          and result['score_matches'] == result['vector_matches'] == len(edges)
                          and result['no_comparisons'] + len(edges) == len(rows)
                          and result['confirmed_groups'] == 1 and result['confirmed_pairs'] == 2)
    return result


def run(root):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      MSCLAP_TRANSCODE_BITRATE='128')
    from msclap_audio import AudioEmbedder

    root = root.resolve(strict=True)
    clarification = provenance.read_json(root / 'blind_identity_clarification_20261203.private.json')
    rows = received(root, provenance.collect(root), clarification)
    report = root / 'blind_fixed_diffusion_20261203.private.json'
    archive = root / 'blind_loso_numeric_private.npz'
    require(not report.is_symlink() and not archive.is_symlink())
    before = (retro.file_sha256(report), retro.file_sha256(archive))
    review = provenance.read_json(report)
    with np.load(archive, allow_pickle=False) as data:
        require(len(rows) == 73 and data['song_group'].shape == (60,)
                and data['pair_endpoints'].shape == (132, 3) and sum(r[3] for r in rows) == 1)
        result = audit(rows, review, data, AudioEmbedder())
    require(before == (retro.file_sha256(report), retro.file_sha256(archive)))
    return result


if __name__ == '__main__':
    # Suppress native diagnostics as well as Python tracebacks and decoder warnings.
    with os.fdopen(os.dup(1), 'w', encoding='ascii') as out, open(os.devnull, 'w') as silent:
        os.dup2(silent.fileno(), 1)
        os.dup2(silent.fileno(), 2)
        try:
            require(len(sys.argv) == 2)
            summary = run(Path(sys.argv[1]))
        except Exception:
            summary = {'verified': False}
        print(json.dumps(summary, sort_keys=True), file=out)
        sys.exit(0 if summary['verified'] else 1)
