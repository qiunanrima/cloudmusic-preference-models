"""Synthetic three-clip fixtures only. No media, checkpoints or private inputs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

import blind_clip_binding as binding


class ClipBindingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.confirm = dict(first_presented_audio_directory='listening_round_8',
                            user_confirmation=dict(selected=['A', 'C'], ranked=False))
        self.records, self.files, self.features = {}, [], {}
        self.encoder = Mock()
        self.encoder.embed_file.side_effect = self.features.__getitem__
        self.review = dict(metadata=dict(schema='retrospective-blind-fixed-diffusion-v1',
                                         clip_order=list('ABC'), model='RelativeDiff',
                                         scoring=binding.loso.BASELINE_SCORING_JSON,
                                         larger_is_better=True, frozen_predictions=False,
                                         retakes_included_after_manual_review=True),
                           coverage=dict(pairs_evaluated=4, observations_evaluated=2,
                                         unique_source_songs=2, songs_with_scores=3), rounds=[])
        triples = []
        for i, (number, selected) in enumerate([(4, 'A'), (8, 'CA'), (9, '')]):
            directory = self.root / f'listening_round_{number}'
            directory.mkdir()
            (directory / 'feedback.json').touch()
            (directory / 'private_key.json').touch()
            response = dict(round=number, ranked=False, selected=list(selected))
            if i != 1:
                response['raw'] = selected or 'none'
            source = dict(source=str(number), clips=dict.fromkeys('ABC'))
            self.records[directory.name] = source, response
            paths = [directory / f'{k}.mp3' for k in 'ABC']
            if i == 2:
                (directory / 'retake.json').touch()
                paths[1].touch()  # Original still exists; the final mapping must win.
                paths[1] = directory / 'replacement.mp3'
                response['clip_overrides'] = {'B': paths[1].name}
            x = np.zeros((3, 1024), np.float32)
            x[:, 3*i:3*i+3] = np.eye(3, dtype=np.float32) * 2
            triples.append(x / 2)
            for path, vector in zip(paths, x):
                path.touch()
                self.files.append(path)
                self.features[path] = vector
            song = dict(features_sha256=binding.retro.features_sha256(x), score_vector=[4.+i, 1., 2.],
                        pair_count=0 if i == 2 else 2, pair_correctness=None if i == 2 else 1.)
            self.review['rounds'].insert(0, dict(retake_flag=i == 2, songs=[song],
                status='included_after_manual_review' if i == 2 else 'considered'))
        self.data = dict(song_group=np.array([26, 17]), clip_unit_vectors=np.stack(triples[1::-1]),
                         frozen_relative_diffusion_scores=np.array([[5., 1., 2.], [4., 1., 2.]]),
                         pair_endpoints=np.array([[1, 0, 2], [0, 2, 1], [0, 0, 1], [1, 0, 1]]))

    def check(self):
        rows = binding.received(self.root, self.records, self.confirm)
        return binding.audit(rows, self.review, self.data, self.encoder)

    def test_shuffled_one_pass_and_replacement(self):
        result = self.check()
        self.assertEqual([call.args[0] for call in self.encoder.embed_file.call_args_list], self.files)
        self.assertEqual(result, dict(verified=True, groups=3, clips=9, changed_after_unit=3, hash_matches=3,
            vector_matches=2, score_matches=2, dual_matches=2, directed_groups=2,
            directed_pairs=4, no_comparisons=1, confirmed_groups=1, confirmed_pairs=2, replacements=1))

    def test_raw_hash_before_normalization(self):
        self.features[self.files[3]] *= 2
        result = self.check()
        self.assertEqual(result['vector_matches'], 2)
        self.assertFalse(result['verified'])
        self.assertEqual(result['confirmed_groups'], 0)

    def test_one_ulp_is_a_mismatch(self):
        x = self.data['clip_unit_vectors']
        x[0, 0, 3] = np.nextafter(np.float32(1), np.float32(0))
        result = self.check()
        self.assertEqual(result['hash_matches'], 3)
        self.assertFalse(result['verified'])

    def test_score_and_unit_paths_disagree(self):
        self.data['clip_unit_vectors'] = self.data['clip_unit_vectors'][::-1]
        result = self.check()
        self.assertEqual(result['vector_matches'], result['score_matches'])
        self.assertEqual(result['dual_matches'], 0)
        self.assertFalse(result['verified'])

    def test_direction_swap_preserves_totals_patterns_and_accuracy(self):
        edges = self.data['pair_endpoints']
        edges[:, 0] = 1 - edges[:, 0]
        result = self.check()
        self.assertEqual(result['dual_matches'], 2)
        self.assertEqual(result['directed_pairs'], 0)
        self.assertFalse(result['verified'])

    def test_all_three_slots_in_order(self):
        self.data['clip_unit_vectors'][0, [0, 2]] = self.data['clip_unit_vectors'][0, [2, 0]]
        self.assertFalse(self.check()['verified'])

    def test_zero_pair_hash_collision(self):
        zero, other, _ = self.review['rounds']
        zero['songs'][0]['features_sha256'] = other['songs'][0]['features_sha256']
        self.assertRaises(ValueError, self.check)

    def test_zero_pair_score_collision(self):
        zero, other, _ = self.review['rounds']
        zero['songs'][0]['score_vector'] = other['songs'][0]['score_vector']
        self.assertRaises(ValueError, self.check)

    def test_collision_after_normalization_includes_zero_pair_group(self):
        for target, source in zip(self.files[6:], self.files[:3]):
            self.features[target] = self.features[source] * 2
        zero = self.review['rounds'][0]['songs'][0]
        zero['features_sha256'] = binding.retro.features_sha256(
            np.stack([self.features[p] for p in self.files[6:]]))
        result = self.check()
        self.assertEqual(result['hash_matches'], 3)
        self.assertFalse(result['verified'])

    def test_inexact_correctness_rejected(self):
        self.review['rounds'][1]['songs'][0]['pair_correctness'] = np.nextafter(1., 0.)
        self.assertFalse(self.check()['verified'])

    def test_duplicate_unit_triple(self):
        self.data['clip_unit_vectors'][0] = self.data['clip_unit_vectors'][1]
        self.assertRaises(ValueError, self.check)

    def test_duplicate_or_reversed_endpoint(self):
        for edge in ([0, 0, 1], [0, 1, 0], [0, 2, 2], [2, 0, 1]):
            with self.subTest(edge=edge):
                self.data['pair_endpoints'][1] = edge
                self.assertRaises(ValueError, self.check)

    def test_bad_first_reference(self):
        self.confirm['first_presented_audio_directory'] = 'listening_round_4'
        self.assertRaises(ValueError, self.check)

    def test_overridden_path_collision(self):
        self.records['listening_round_9'][1]['clip_overrides']['B'] = 'A.mp3'
        self.assertRaises(ValueError, self.check)


if __name__ == '__main__':
    unittest.main()
