"""In-memory tests only. Never open a local snapshot."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import timedelta
import hashlib
import io
import json
import unittest
from unittest.mock import patch

import evaluate_multi_endpoint_20261215 as ep


class EndpointTest(unittest.TestCase):
    def setUp(self):
        ids = [str(i) for i in range(360)]
        self.ids = sorted(ids[:158])
        start = ep.LIMIT - timedelta(days=16)
        scores = {m: dict.fromkeys(reversed(self.ids), 1) for m in ep.METHODS}
        self.c = ep.Cohort(dict.fromkeys(ids, 2), dict.fromkeys(ids, start), start,
                           scores, {s: i % 4 for i, s in enumerate(ids)})
        self.snap = ep.synthetic(self.c, False)
        self.rows = self.snap['counts']
        self.loader = patch.object(ep, 'load', return_value=self.c)
        self.loader.start()
        self.addCleanup(self.loader.stop)

    def test_stress_and_ties(self):
        self.assertEqual(len(self.rows), 360)
        self.assertEqual(sum(r['playCount']-2 for r in self.rows.values()), 52)
        # Even if redirected, endpoint bytes must never enter the synthetic run.
        stream = io.BytesIO(json.dumps(self.snap['counts']).encode())
        out = ep.run(['synthetic'], stream)
        self.assertEqual(stream.tell(), 0)
        self.assertTrue(out['synthetic'])
        self.assertNotIn('evaluation', out)
        for key, hits, growth, valid, pairs in [('complete', 16, 52, 50, 5512), ('damaged', 15, 51, 45, 5202)]:
            r = out[key]
            self.assertEqual(r['global']['pairs'], pairs)
            self.assertEqual(r['global']['growth'], growth)
            self.assertEqual(r['global']['F_minus_D'], 0)
            for m in ep.METHODS:
                self.assertEqual(r['global']['auc'][m], .5)
                self.assertEqual(r['top50'][m]['valid50'], valid)
                self.assertEqual(r['top50'][m]['hits'], hits)
                self.assertEqual(r['top50'][m]['increment'], hits)
        self.assertEqual(list(out['damaged']['excluded'].values()), [0, 1, 1, 0, 1, 1, 1])

    def test_fallback_and_unchanged_baseline(self):
        self.c.counts[self.ids[3]] = 0
        r = ep.evaluate(self.c, ep.synthetic(self.c, True))
        self.assertEqual((r['valid'], r['increment']), (153, 50))
        self.assertEqual(self.c.counts[self.ids[5]], 2)

    def test_missing_and_empty(self):
        del self.rows[self.ids[0]]
        self.c.counts[self.ids[1]] = None
        del self.c.observed[self.ids[2]]
        self.rows[self.ids[3]]['observedAt'] = '2026-12-31T00:00:00'
        self.rows[self.ids[4]]['observedAt'] = self.c.updated.isoformat()
        self.assertEqual(list(ep.evaluate(self.c, self.snap)['excluded'].values()), [2, 1, 1, 1, 0, 0, 0])
        self.rows.clear()
        r = ep.evaluate(self.c, self.snap)
        self.assertEqual(r['valid'], 0)
        self.assertIsNone(r['within']['F_minus_D'])
        self.assertIsNone(r['global']['auc']['D'])

    def test_exact_boundary_and_classes(self):
        self.snap['updatedAt'] = '2026-12-30T16:00:00Z'
        for row in self.rows.values():
            row['playCount'] = 2
        r = ep.evaluate(self.c, self.snap)
        self.assertEqual(r['valid'], 158)
        self.assertIsNone(r['global']['F_minus_D'])
        self.assertRaises(ep.AuditError, ep.evaluate, self.c, self.snap, interim=True)
        self.snap['updatedAt'] = self.c.updated.isoformat()
        self.assertRaises(ep.AuditError, ep.evaluate, self.c, self.snap, interim=True)

    def test_weighting_and_original_scores(self):
        for i, s in enumerate(self.ids):
            self.c.bands[s] = int(i >= 3)
            self.c.scores['F'][s] = int(i % 3 == 2)
            self.c.scores['D'][s] = int(i == 2)
        r = ep.evaluate(self.c, self.snap)
        self.assertEqual(r['global']['auc']['F'], 1)
        self.assertAlmostEqual(r['within']['F_minus_D'], .5 - 1/(2 + 51*104))
        self.assertIsNone(r['bands'][2]['F_minus_D'])

    def test_invalid_count(self):
        for value in [-1, True, 1.5, '1']:
            self.rows[self.ids[0]]['playCount'] = value
            self.assertRaises(ep.AuditError, ep.evaluate, self.c, self.snap)

    def test_confirmations_digest_and_separation(self):
        def invoke(mode, trust=True, first=True, corrupt=False):
            raw = json.dumps(self.snap).encode()
            args = [mode, '--sha256', hashlib.sha256(raw).hexdigest()]
            if trust:
                args.append('--confirm-trusted-same-account')
            if first:
                args.append('--confirm-first-eligible')
            return ep.run(args, io.BytesIO(raw + b' '*corrupt))
        self.assertRaises(ep.AuditError, invoke, 'synthetic')
        self.assertRaises(ep.AuditError, invoke, 'formal')
        del self.snap['synthetic']
        self.assertRaises(ep.AuditError, invoke, 'formal', trust=False)
        self.assertRaises(ep.AuditError, invoke, 'formal', first=False)
        self.assertRaises(ep.AuditError, invoke, 'formal', corrupt=True)
        formal = invoke('formal')
        self.assertTrue(formal['formal'])
        self.assertFalse(formal['interim'])
        self.assertFalse(formal['synthetic'])
        early = (ep.LIMIT - timedelta(days=1)).isoformat()
        self.snap['updatedAt'] = early
        for row in self.rows.values():
            row['observedAt'] = early
        self.assertRaises(ep.AuditError, invoke, 'formal')
        self.assertRaises(ep.AuditError, invoke, 'interim')
        self.snap['synthetic'] = True
        self.assertRaises(ep.AuditError, invoke, 'interim', first=False)
        del self.snap['synthetic']
        interim = invoke('interim', first=False)
        self.assertTrue(interim['interim'])
        self.assertFalse(interim['formal'])
        self.assertFalse(interim['synthetic'])
        self.assertEqual(interim['evaluation']['valid'], 158)

    def test_duplicate_keys_and_error_suppression(self):
        self.assertRaises(ep.AuditError, ep.unique, [('k', 1), ('k', 2)])
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(ep.main(['unknown']), 2)
        self.assertEqual(err.getvalue(), '')
        self.assertEqual(json.loads(out.getvalue()), {'ok': False})
