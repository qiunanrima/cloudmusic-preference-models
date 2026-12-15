"""Offline aggregate evaluation of the frozen auxiliary replay cohort."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import math
import re
import sys

import audit_multi_interest_20261214 as freeze
import audit_replay_audio_rank_20261214 as prior
from audit_interim_replay_20261214 import AuditError, _read, _timestamp, _verify_digest, _json, _counts
from audit_interim_replay_matched_auc import _auc, _bands

METHODS = freeze.METHODS
FREEZE_SHA = 'ed0390760179d53ccc71829645879e9e4e1784af27d63557aa640955b3c09bf3'
RANK_SHA = '55c410d8e474c363887af37fc2a0f7f92c56dd71b25a214b3998bf0b85ecea70'
LIMIT = _timestamp('2026-12-31T00:00:00+08:00')
COMMIT = _timestamp('2026-12-14T01:38:04+08:00')
REASONS = ('missing_baseline', 'missing_count', 'missing_time', 'not_later',
           'before_limit', 'after_update', 'decreased')


def require(ok):
    if not ok:
        raise AuditError('validation failed')


@dataclass
class Cohort:
    counts: dict
    observed: dict
    updated: datetime
    scores: dict
    bands: dict


def load():
    paths = (prior.DEFAULT_PATHS[0], prior.DEFAULT_PATHS[3], freeze.PRIVATE_PATH)
    raws = [_read(p) for p in paths]
    for raw, digest in zip(raws, (prior.DIGESTS[0], prior.DIGESTS[3], FREEZE_SHA), strict=True):
        _verify_digest(raw, digest, 'freeze')
    forecast, baseline, doc = map(_json, raws)
    _, ids, original = prior.audit.forecast_audit._forecast(forecast)
    counts, observed, updated = _counts(baseline, ids, 'baseline', allow_missing=True)
    _, bands, sizes = _bands(ids, original)
    require(len(ids) == 360 and sizes == [90]*4 and updated < COMMIT)
    require(doc['schema'] == 'multi-interest-20261214-v1' and doc['methods'] == list(METHODS)
            and doc['input_sha256'] == list(prior.DIGESTS)
            and doc['model_sha256'] == freeze.base.MODEL_DIGESTS
            and _timestamp(doc['endpoint_not_before']) == LIMIT)
    rows = doc['candidates']
    candidates = {r['id'] for r in rows}
    require(len(candidates) == len(rows) == 158 and candidates < ids)
    require([sum(bands[s] == i for s in candidates) for i in range(4)] == [46, 36, 46, 30])
    require(all(set(r['scores']) == set(METHODS) and r['scores']['C'] == original['count_per_day'][r['id']]
                and all(type(v) in (int, float) and math.isfinite(v) for v in r['scores'].values())
                for r in rows))
    scores = {m: {r['id']: r['scores'][m] for r in rows} for m in METHODS}
    require(freeze.fingerprint(candidates, scores) == doc['ranking_sha256'] == RANK_SHA)
    return Cohort(counts, observed, updated, scores, bands)


def synthetic(c, damaged):
    order = freeze.ranked(c.scores['F'], c.scores, 'F')
    rows = {s: {'playCount': n, 'observedAt': LIMIT.isoformat()} for s, n in c.counts.items()}
    for s in order[2::3]:
        rows[s]['playCount'] += 1
    updated = LIMIT + timedelta(minutes=1)
    if damaged:
        del rows[order[0]]['playCount']
        del rows[order[1]]['observedAt']
        rows[order[2]]['observedAt'] = (LIMIT - timedelta(seconds=1)).isoformat()
        down = next(s for s in [order[3], *order[5:]] if c.counts[s] > 0)
        rows[down]['playCount'] = c.counts[down] - 1
        rows[order[4]]['observedAt'] = (updated + timedelta(seconds=1)).isoformat()
    return {'synthetic': True, 'updatedAt': updated.isoformat(), 'counts': rows}


def classify(c, s, row, updated, interim):
    if c.counts.get(s) is None or s not in c.observed:
        return 'missing_baseline'
    if row is None:
        return 'missing_count'
    require(isinstance(row, dict))
    n = row.get('playCount')
    if n is None:
        return 'missing_count'
    require(type(n) is int and n >= 0)
    try:
        stamp = _timestamp(row.get('observedAt'))
    except AuditError:
        return 'missing_time'
    if stamp <= c.observed[s]:
        return 'not_later'
    if not interim and stamp < LIMIT:
        return 'before_limit'
    if stamp > updated:
        return 'after_update'
    if n < c.counts[s]:
        return 'decreased'
    return n - c.counts[s]


def evaluate(c, snapshot, *, interim=False):
    updated = _timestamp(snapshot['updatedAt'])
    rows = snapshot['counts']
    require(isinstance(rows, dict) and c.updated < updated and (updated < LIMIT) == interim)
    candidates = c.scores['F']
    excluded = dict.fromkeys(REASONS, 0)
    delta = {}
    for s in candidates:
        result = classify(c, s, rows.get(s), updated, interim)
        if isinstance(result, str):
            excluded[result] += 1
        else:
            delta[s] = result

    def cell(subset):
        pos = [s for s in subset if delta[s]]
        flat = [s for s in subset if not delta[s]]
        auc = {m: _auc([c.scores[m][s] for s in pos], [c.scores[m][s] for s in flat]) for m in METHODS}
        return {'growth': len(pos), 'flat': len(flat), 'pairs': len(pos)*len(flat), **comparison(auc)}

    bands = [cell([s for s in delta if c.bands[s] == i]) for i in range(4)]
    pairs = sum(b['pairs'] for b in bands)
    weighted = {m: sum(b['auc'][m]*b['pairs'] for b in bands if b['pairs']) / pairs if pairs else None
                for m in METHODS}
    top = {}
    for m in METHODS:
        selected = freeze.ranked(candidates, c.scores, m)[:50]
        valid = [delta[s] for s in selected if s in delta]
        top[m] = {'coverage': len(delta), 'valid50': len(valid), 'excluded50': len(selected)-len(valid),
                  'hits': sum(n > 0 for n in valid), 'increment': sum(valid)}
    return {'valid': len(delta), 'excluded': excluded, 'increment': sum(delta.values()),
            'global': cell(delta), 'bands': bands, 'within': {'pairs': pairs, **comparison(weighted)},
            'top50': top}


def comparison(auc):
    return {'auc': auc, 'F_minus_D': None if auc['F'] is None else auc['F'] - auc['D']}


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def run(argv, stream):
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument('mode', choices=['synthetic', 'interim', 'formal'])
    parser.add_argument('--sha256')
    parser.add_argument('--confirm-trusted-same-account', action='store_true')
    parser.add_argument('--confirm-first-eligible', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'synthetic':
        require(not (args.sha256 or args.confirm_trusted_same_account or args.confirm_first_eligible))
        c = load()
        gaps = [(COMMIT-t).total_seconds()/60 for t in c.observed.values()]
        return {'synthetic': True, 'rank_dependent': True, 'sha_and_rank_verified': True,
                'baseline_gap_minutes': [round(min(gaps), 2), round(max(gaps), 2)],
                'complete': evaluate(c, synthetic(c, False)), 'damaged': evaluate(c, synthetic(c, True))}
    require(args.confirm_trusted_same_account and args.confirm_first_eligible == (args.mode == 'formal'))
    require(re.fullmatch('[0-9a-f]{64}', args.sha256 or ''))
    require(not stream.isatty())
    raw = stream.read()
    _verify_digest(raw, args.sha256, 'snapshot')
    snapshot = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique,
                          parse_constant=prior.audit._reject_constant)
    require(snapshot.get('synthetic', False) is False)
    interim = args.mode == 'interim'
    result = evaluate(load(), snapshot, interim=interim)
    return {'synthetic': False, 'interim': interim, 'formal': not interim, 'sha_verified': True,
            'snapshot_sha256_u32': [int(args.sha256[i:i+8], 16) for i in range(0, 64, 8)],
            'updated_unix_seconds': _timestamp(snapshot['updatedAt']).timestamp(), 'evaluation': result}


def main(argv=None):
    from contextlib import redirect_stderr
    from io import StringIO
    try:
        with redirect_stderr(StringIO()):
            report = run(argv, sys.stdin.buffer)
            print(json.dumps(report, allow_nan=False))
        return 0
    except BaseException:
        print('{"ok":false}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
