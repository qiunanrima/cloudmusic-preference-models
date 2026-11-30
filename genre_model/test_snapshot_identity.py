"""Dependency-free tests using synthetic filename snapshots only."""

import unittest
from pathlib import Path

from snapshot_identity import verified_basenames


class VerifiedBasenamesTests(unittest.TestCase):
    def test_empty_and_blank_snapshots(self):
        self.assertEqual(verified_basenames([]), set())
        self.assertEqual(verified_basenames(["", " ", "\t\r\n"]), set())

    def test_trims_whitespace_and_skips_blanks(self):
        self.assertEqual(
            verified_basenames(["  library/Track One.mp3\n", "\t", " Other.flac\r\n"]),
            {"Track One.mp3", "Other.flac"},
        )

    def test_deduplicates_exact_repeats_after_trimming(self):
        self.assertEqual(
            verified_basenames(["library/Track.mp3", "library/Track.mp3", " library/Track.mp3 "]),
            {"Track.mp3"},
        )

    def test_normalizes_dot_parent_and_repeated_separator_aliases(self):
        self.assertEqual(
            verified_basenames([
                "library/Track.mp3",
                "./library/Track.mp3",
                "library//./Track.mp3",
                "library/staging/../Track.mp3",
                "unused/../library/Track.mp3",
            ]),
            {"Track.mp3"},
        )

    def test_relative_and_absolute_aliases(self):
        absolute = str(Path.cwd() / "library" / "Track.mp3")
        self.assertEqual(
            verified_basenames(["library/Track.mp3", absolute]),
            {"Track.mp3"},
        )

    def test_preserves_basename_case(self):
        self.assertEqual(
            verified_basenames(["library/Track.mp3", "library/track.mp3", "library/TRACK.MP3"]),
            {"Track.mp3", "track.mp3", "TRACK.MP3"},
        )

    def test_similar_names_are_not_fuzzy_matched(self):
        names = {"Song.mp3", "Song.flac", "Song (live).mp3", "Song .mp3", "Song-1.mp3"}
        self.assertEqual(verified_basenames(names), names)

    def test_unicode_spellings_are_not_normalized(self):
        names = {"caf\u00e9.mp3", "cafe\u0301.mp3"}
        self.assertEqual(verified_basenames(names), names)

    def test_native_separator_rules(self):
        paths = [r"library\Track.mp3", "library/Track.mp3"]
        self.assertEqual(verified_basenames(paths), {Path(path).name for path in paths})

    def test_parent_directory_case_follows_native_path_equality(self):
        paths = ["Library/Track.mp3", "library/Track.mp3"]
        if Path("Library") == Path("library"):
            self.assertEqual(verified_basenames(paths), {"Track.mp3"})
        else:
            with self.assertRaisesRegex(ValueError, r"^1 colliding basename\(s\)$"):
                verified_basenames(paths)

    def test_same_basename_in_distinct_paths_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            verified_basenames(["private-one/secret.mp3", "private-two/secret.mp3"])
        self.assertEqual(str(caught.exception), "1 colliding basename(s)")

    def test_error_counts_ambiguous_basenames_without_disclosing_names(self):
        with self.assertRaises(ValueError) as caught:
            verified_basenames([
                "private-one/secret.mp3",
                "private-two/secret.mp3",
                "private-three/secret.mp3",
                "private-one/secret.mp3",
                "private-one/./secret.mp3",
                "private-one/hidden.flac",
                "private-two/hidden.flac",
                "private-one/unique.wav",
            ])
        self.assertEqual(str(caught.exception), "2 colliding basename(s)")

    def test_accepts_single_pass_line_iterables(self):
        lines = (line for line in [" library/Track.mp3\n", "", "library/Track.mp3"])
        self.assertEqual(verified_basenames(lines), {"Track.mp3"})


if __name__ == "__main__":
    unittest.main()
