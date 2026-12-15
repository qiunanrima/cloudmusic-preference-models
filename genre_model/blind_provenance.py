"""Read-only aggregate audit of the frozen three-option blind snapshot."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import warnings

import numpy as np


ORDER = list('ABC')


def require(condition):
    if not condition:
        raise ValueError('inconsistent snapshot')


def strict_pairs(feedback):
    selected = feedback['selected']
    require(type(feedback['ranked']) is bool and isinstance(selected, list))
    require(set(selected) <= set(ORDER) and len(selected) == len(set(selected)))
    tiers = feedback.get('tiers')
    if tiers is None:
        tiers = [[x] for x in selected] if feedback['ranked'] else [selected]
    else:
        require(all(isinstance(t, list) and t for t in tiers))
        require(Counter(x for t in tiers for x in t) == Counter(selected))
        require(feedback['ranked'] == (len(tiers) > 1))
    levels = {x: i for i, tier in enumerate(tiers) for x in tier}
    ranks = [levels.get(x, len(tiers)) for x in ORDER]
    return tuple((i, j) for i in range(3) for j in range(3) if ranks[i] < ranks[j])


def read_json(path):
    require(not path.is_symlink() and path.is_file())
    return json.loads(path.read_text(encoding='utf-8-sig'))


def collect(root):
    records = {}
    for directory in root.glob('listening_round*'):
        if not directory.is_dir():
            continue
        require(not directory.is_symlink() and directory.resolve().parent == root.resolve())
        files = []
        for mask in ('*private*key*.json', '*feedback*.json'):
            matches = list(directory.glob(mask))
            require(len(matches) <= 1)
            files.append(read_json(matches[0]) if matches else None)
        records[directory.name] = tuple(files)
    return records


def feedback_counts(records, clarification):
    target = clarification['first_presented_audio_directory']
    confirmed = clarification['user_confirmation']
    require(target in records and confirmed['ranked'] is False)
    signature = strict_pairs(confirmed)
    require(len(confirmed['selected']) == 2)
    counts, sources, numbers = Counter(), Counter(), Counter()
    raw = raw_pairs = empty = mapped = 0
    number_one_mapped = False
    for name, (mapping, response) in records.items():
        match = re.match(r'listening_round_?(\d+)(?:_|$)', name)
        require(match)
        number = int(match[1])
        if mapping is None:
            require(response is None)
            empty += 1
            continue
        require(set(mapping) <= {'clips', 'source', 'rank', 'ranking_file', 'liked', 'similarities'})
        require(set(mapping['clips']) == set(ORDER) and mapping['source'])
        number_one_mapped |= number == 1
        sources[mapping['source']] += 1
        if response is None:
            continue
        require(set(response) <= {'round', 'raw', 'selected', 'ranked', 'tiers', 'clip_overrides',
                                  'previous_feedback', 'provisional'})
        mapped += 1
        require(number == response['round'] and not response.get('provisional'))
        numbers[number] += 1
        pairs = strict_pairs(response)
        if response.get('raw'):
            require(set(re.findall('[ABC]', response['raw'].upper())) == set(response['selected']))
            raw += 1
            raw_pairs += len(pairs)
        if pairs:
            counts[pairs] += 1
    mapping, response = records[target]
    require(mapping and response and not response['ranked'] and strict_pairs(response) == signature)
    require(max(numbers.values()) == max(sources.values()) == 1)
    return counts, signature, {
        'directories': len(records), 'without_mapping': empty, 'maps': len(sources),
        'mapped_responses': mapped, 'raw_responses': raw, 'raw_pairs': raw_pairs,
        'confirmed_unique_local_record': True, 'confirmed_has_raw': bool(response.get('raw')),
        'first_presented_differs_from_number_one': response['round'] != 1,
        'number_one_has_mapping': number_one_mapped,
        'number_one_has_response': 1 in numbers,
    }


def review_counts(review, data):
    require(review['metadata']['clip_order'] == ORDER and review['metadata']['larger_is_better'])
    scores = data['frozen_relative_diffusion_scores']
    groups, endpoints = data['song_group'], data['pair_endpoints']
    require(scores.shape == (len(groups), 3) and np.isfinite(scores).all())
    require(groups.ndim == 1 and len(set(groups)) == len(groups))
    require(endpoints.ndim == 2 and endpoints.shape[1] == 3 and endpoints.dtype.kind in 'iu')
    edges = defaultdict(list)
    for row, high, low in endpoints.tolist():
        require(0 <= row < len(scores) and high in range(3) and low in range(3) and high != low)
        edges[row].append((high, low))
    # A future schema may supply a real join key. Require reinspection then.
    require(set(data) == {'song_group', 'pair_endpoints', 'clip_unit_vectors',
                          'frozen_relative_diffusion_scores'})
    for item in review['rounds']:
        require(set(item) == {'round_index', 'retake_flag', 'manual_review_required', 'songs', 'status'})
        require(len(item['songs']) == 1)
        require(set(item['songs'][0]) == {'song_index', 'score_vector', 'pair_count',
                                         'pair_correctness', 'issues', 'score_seconds', 'features_sha256'})
    observations = [song for item in review['rounds'] for song in item['songs']]
    # Include zero-comparison observations when detecting score collisions.
    vectors = Counter(tuple(song['score_vector']) for song in observations)
    by_vector = {tuple(song['score_vector']): song for song in observations}
    require(len(set(map(tuple, scores))) == len(scores))
    counts = Counter()
    for row, score in enumerate(scores):
        key = tuple(score)
        require(vectors[key] == 1)
        song = by_vector[key]
        pairs = tuple(sorted(edges[row]))
        require(pairs and len(pairs) == len(set(pairs)) == song['pair_count'])
        require(all((b, a) not in pairs and score[a] != score[b] for a, b in pairs))
        correct = sum(int(score[a] > score[b]) for a, b in pairs)
        require(math.isclose(correct / len(pairs), song['pair_correctness'], rel_tol=0, abs_tol=1e-12))
        counts[pairs] += 1
    require(sum(song['pair_count'] > 0 for song in observations) == len(scores))
    require(sum(song['pair_count'] for song in observations) == len(endpoints))
    coverage = review['coverage']
    require(coverage['pairs_evaluated'] == len(endpoints))
    require(coverage['observations_evaluated'] == coverage['unique_source_songs'] == len(scores))
    return counts, {'review_observations': len(observations), 'unique_score_links': len(scores),
                    'checked_pairs': len(endpoints)}


def audit(records, clarification, review, data):
    local, signature, result = feedback_counts(records, clarification)
    frozen, totals = review_counts(review, data)
    require(local == frozen and result['mapped_responses'] == totals['review_observations'])
    result.update(totals)
    result.update(pairs_without_confirmation=totals['checked_pairs'] - len(signature),
                  pairs_if_counted_twice=totals['checked_pairs'] + len(signature))
    result.update(pattern_counts_equal=True, patterns=len(local),
                  confirmed_pattern_repeated=frozen[signature] > 1,
                  singleton_patterns=sum(n == 1 for n in frozen.values()),
                  two_pair_observations=sum(n for p, n in frozen.items() if len(p) == 2),
                  three_pair_observations=sum(n for p, n in frozen.items() if len(p) == 3))
    return result


def main():
    try:
        warnings.simplefilter('error')
        require(len(sys.argv) == 2)
        root = Path(sys.argv[1])
        clarification = read_json(root / 'blind_identity_clarification_20261203.private.json')
        review = read_json(root / 'blind_fixed_diffusion_20261203.private.json')
        archive = root / 'blind_loso_numeric_private.npz'
        require(not archive.is_symlink())
        with np.load(archive, allow_pickle=False) as data:
            result = audit(collect(root), clarification, review, data)
        print(json.dumps(result, sort_keys=True))
    except Exception:
        print('{"verified": false}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
