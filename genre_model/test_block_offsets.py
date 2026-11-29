import unittest

import numpy as np

from msclap_audio import adaptive_pool, block_offsets


class BlockOffsetsTest(unittest.TestCase):
    def test_center_matches_archived_window(self):
        for length in (308700, 308701, 625149, 10102499):
            offsets = block_offsets(length, 308700, 5)
            self.assertEqual(offsets[2], (length - 308700) // 2)
            self.assertTrue(np.all(np.diff(offsets) >= 0))
            self.assertTrue(np.all(offsets + 308700 <= length))

    def test_position_and_overlap(self):
        np.testing.assert_array_equal(block_offsets(100, 10, 5), [5, 25, 45, 65, 85])
        np.testing.assert_array_equal(block_offsets(12, 10, 5), [0, 0, 1, 2, 2])

    def test_adaptive_pool_merges_repeated_bins(self):
        chunks = np.array([[1., 0.]] * 4 + [[0., 1.]])
        score, sections = adaptive_pool(chunks, [1., 1., 1., 1., 4.])
        np.testing.assert_allclose([s["weight"] for s in sections], [2/3, 1/3])
        self.assertEqual(sections[1]["start_fraction"], .8)
        self.assertAlmostEqual(score, 2.)
