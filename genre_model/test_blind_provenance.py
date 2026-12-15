"""Synthetic fixtures only. Run from the module directory."""
import unittest

import numpy as np

if __package__:
    from .blind_provenance import audit, strict_pairs
else:
    from blind_provenance import audit, strict_pairs


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.records = {}
        self.review = dict(metadata=dict(clip_order=list('ABC'), larger_is_better=True),
                           coverage=dict(pairs_evaluated=4, observations_evaluated=2,
                                         unique_source_songs=2), rounds=[])
        self.confirm = dict(first_presented_audio_directory='listening_round_7',
                            user_confirmation=dict(selected=['A', 'C'], ranked=False))
        scores = [[4., 1., 3.], [5., 0., 2.]]
        for i, number in enumerate([7, 9]):
            mapping = dict(source=str(number), clips=dict.fromkeys('ABC'))
            feedback = dict(round=number, ranked=False, selected=['C', 'A'])
            if i:
                feedback['raw'] = 'AC'
            self.records[f'listening_round_{number}'] = mapping, feedback
            song = dict(song_index=0, pair_count=2, score_vector=scores[i], pair_correctness=1.,
                        features_sha256=str(i), score_seconds=0, issues=[])
            self.review['rounds'].append(dict(round_index=i, songs=[song], status='',
                                               retake_flag=False, manual_review_required=False))
        self.data = dict(frozen_relative_diffusion_scores=np.array(scores), song_group=np.arange(2),
                         clip_unit_vectors=None,
                         pair_endpoints=np.array([[i, a, 1] for i in range(2) for a in (0, 2)]))

    def check(self):
        return audit(self.records, self.confirm, self.review, self.data)

    def test_shuffle_keeps_ambiguity(self):
        baseline = self.check()
        self.review['rounds'].reverse()
        self.records = dict(reversed(self.records.items()))
        self.data['pair_endpoints'] = self.data['pair_endpoints'][::-1]
        self.assertEqual(self.check(), baseline)
        self.assertTrue(baseline['confirmed_pattern_repeated'])
        self.assertEqual(baseline['pairs_without_confirmation'], 2)
        self.assertEqual(baseline['pairs_if_counted_twice'], 6)

    def test_no_fallback_by_answer(self):
        self.confirm['first_presented_audio_directory'] = 'missing'
        self.assertRaises(ValueError, self.check)

    def test_duplicate_source(self):
        self.records['listening_round_9'][0]['source'] = '7'
        self.assertRaises(ValueError, self.check)

    def test_collision(self):
        self.review['rounds'][1]['songs'][0]['score_vector'] = [4., 1., 3.]
        self.assertRaises(ValueError, self.check)

    def test_duplicate_pair(self):
        self.data['pair_endpoints'][1] = self.data['pair_endpoints'][0]
        self.assertRaises(ValueError, self.check)

    def test_same_total_different_pattern(self):
        self.records['listening_round_9'][1].update(selected=['A'], raw='A')
        self.assertRaises(ValueError, self.check)

    def test_wrong_correctness(self):
        self.review['rounds'][0]['songs'][0]['pair_correctness'] = 0.
        self.assertRaises(ValueError, self.check)

    def test_ties(self):
        self.assertEqual(strict_pairs(dict(selected=list('ABC'), ranked=True,
                                           tiers=[['A'], ['B', 'C']])), ((0, 1), (0, 2)))
        for choices in ([], list('ABC')):
            self.assertFalse(strict_pairs(dict(selected=choices, ranked=False)))
        self.assertEqual(len(strict_pairs(dict(selected=['A', 'C'], ranked=True))), 3)


if __name__ == '__main__':
    unittest.main()
