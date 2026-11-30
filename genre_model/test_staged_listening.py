import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

import show_diffusion_segments as cli


class StagedListeningTest(unittest.TestCase):
    def test_refinement_preserves_original_positions_and_tie_order(self):
        vectors = np.arange(15)[:, None]
        starts = np.arange(15) * 44100
        coarse = np.zeros(15)
        coarse[[4, 10, 13]] = [1., 3., 2.]

        def compute(batch, *, repeats, antithetic, repeat_offset=0):
            self.assertTrue(antithetic)
            self.assertEqual(repeats, 4)
            if repeat_offset == 0:
                np.testing.assert_array_equal(batch, vectors)
                return coarse
            self.assertEqual(repeat_offset, 4)
            np.testing.assert_array_equal(batch[:, 0], [4, 10, 13])
            return np.array([5., 0., 4.])

        with patch.object(cli, "AudioEmbedder") as embedder, patch.object(cli, "scorer", return_value=compute):
            embedder.return_value.device = "cpu"
            embedder.return_value.embed_file.return_value = (vectors, starts, 21 * 44100)
            with patch("sys.argv", ["show_diffusion_segments.py", "--staged-shortlist", "sample.mp3"]):
                with redirect_stdout(io.StringIO()) as output:
                    cli.main()
        lines = [line for line in output.getvalue().splitlines() if line.startswith("window ")]
        self.assertEqual(lines, ["window 5 seconds 4.0 11.0 score 3.0",
                                 "window 14 seconds 13.0 20.0 score 3.0"])
