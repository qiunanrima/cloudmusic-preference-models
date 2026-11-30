"""Synthetic local files and scorer doubles only; no private assets or data."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np
from scipy.sparse import issparse

import prospective_fixed3_weights as bench


def synthetic_scores(selected, weights):
    selected = np.asarray(selected, dtype=np.float64)
    rest = (15 * (selected @ weights) - selected.sum(axis=1)) / 12
    scores = np.repeat(rest[:, None], 15, axis=1)
    scores[:, bench.FIXED] = selected
    return scores


class Fixed3ReplayTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="fixed3_synthetic_", dir=bench.HERE)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.lock, self.manifest = self.folder / "freeze.json", self.folder / "audio.jsonl"
        self.frozen = datetime.fromisoformat("2026-12-01T12:00:00+08:00")
        self.later = datetime.fromisoformat("2026-12-03T12:00:00+08:00")
        self.clock = self.enterContext(patch.object(bench, "now", return_value=self.frozen))
        self.enterContext(patch.object(bench, "TRAIN_ROWS", 6))
        rng = np.random.default_rng(20261201)
        self.windows = rng.normal(size=(8, 15, 1024)).astype(np.float32)
        self.windows /= np.linalg.norm(self.windows, axis=2, keepdims=True)
        self.keys = [f"private-synthetic-{i}.wav" for i in range(6)]
        self.weights = np.array([.6, .3, .1])
        self.scores = synthetic_scores(np.r_[np.eye(3), -np.eye(3)], self.weights)
        self.hashes = [bench.input_sha(x) for x in self.windows[:6]]
        self.loader = self.enterContext(patch.object(bench, "load_training", return_value=(
            self.keys, self.scores, self.hashes, bench.digest(b"synthetic archive"))))
        self.assets = {}
        for name in ("features", "personal_model", "background_model"):
            self.assets[name] = self.folder / name
            self.assets[name].write_bytes(name.encode())
        self.identity = self.enterContext(patch.object(bench, "scorer_identity", side_effect=lambda _: {
            "asset_sha256": {k: bench.file_sha(p) for k, p in self.assets.items()},
            "config": {"repeats": 8, "seed": 2026, "timesteps": [5, 15, 30, 50],
                       "absolute": False, "antithetic": False, "repeat_offset": 0}}))
        self.frozen_report = bench.freeze(self.lock, "cpu")
        self.sha = self.frozen_report["freeze_sha256"]
        self.clock.return_value = self.later
        self.future_scores = synthetic_scores([[2, -1, .5], [-2, 3, 1]], [.1, .3, .6])
        self.audio = []
        self.by_sha = {}
        for i in range(2):
            path = self.folder / f"future-{i}.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                stream.writeframes(np.array([0, 100 + i, -100 - i] * 50, dtype="<i2").tobytes())
            self.audio.append(path)
            self.by_sha[bench.file_sha(path)] = i
            bench.record(path, f"new-private-{i}", self.manifest, self.sha, self.lock)
        self.encoder = SimpleNamespace(embed_file=Mock(side_effect=self.embed))
        self.compute = Mock(side_effect=self.score)
        self.live = self.enterContext(patch.object(bench, "live_scorer",
                                                  return_value=(self.encoder, self.compute)))

    def embed(self, path, *, blocks):
        self.assertEqual(blocks, 15)
        self.assertEqual(path.name, "audio.wav")
        return self.windows[6 + self.by_sha[bench.file_sha(path)]].copy()

    def score(self, x, **config):
        self.assertEqual(x.shape, (15, 1024))
        self.assertEqual(config, {"repeats": 8, "seed": 2026, "timesteps": (5, 15, 30, 50),
                                  "absolute": False, "antithetic": False, "repeat_offset": 0})
        index = next(i for i in range(2) if np.array_equal(x, self.windows[6 + i]))
        return self.future_scores[index].copy()

    def entries(self):
        return bench.manifest_entries(self.manifest.read_bytes())

    def write_entries(self, entries):
        self.manifest.write_bytes(b"".join(bench.json_bytes(e) + b"\n" for e in entries))

    def test_fit_is_sparse_finite_unequal_and_create_only(self):
        actual = bench.linprog
        with patch.object(bench, "linprog", wraps=actual) as solve:
            weights = bench.fit_weights(self.scores)
        self.assertTrue(issparse(solve.call_args.kwargs["A_ub"]))
        self.assertTrue(issparse(solve.call_args.kwargs["A_eq"]))
        np.testing.assert_allclose(weights, self.weights, atol=1e-10, rtol=0)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights >= 0).all())
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertGreater(np.ptp(weights), .4)
        self.assertLess(self.frozen_report["training_mae"]["fitted_mae"], 1e-12)
        payload = self.lock.read_bytes()
        with patch.object(bench, "fit_weights", side_effect=AssertionError("refit")), \
                self.assertRaisesRegex(bench.Invalid, "create-only"):
            bench.freeze(self.lock, "cpu")
        self.assertEqual(payload, self.lock.read_bytes())
        for key in self.keys:
            self.assertNotIn(key, json.dumps(self.frozen_report))
        self.assertEqual(json.loads(payload)["training"]["keys"], self.keys)

    def test_future_replay_uses_frozen_weights_without_refitting(self):
        with patch.object(bench, "fit_weights", side_effect=AssertionError("refit")), \
                patch.object(bench, "linprog", side_effect=AssertionError("solver")), \
                patch.object(bench, "load_training", side_effect=AssertionError("old data")):
            first = bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
            second = bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.assertEqual(first, second)
        np.testing.assert_allclose(first["weights"], self.weights, atol=1e-10, rtol=0)
        errors = [[], []]
        for row in self.future_scores.tolist():
            target = sum(row) / 15
            chosen = [row[i] for i in bench.FIXED]
            errors[0].append(abs(sum(chosen) / 3 - target))
            errors[1].append(abs(sum(w * v for w, v in zip(first["weights"], chosen)) - target))
        self.assertAlmostEqual(first["evaluation_mae"]["equal_mae"], sum(errors[0]) / 2)
        self.assertAlmostEqual(first["evaluation_mae"]["fitted_mae"], sum(errors[1]) / 2)
        self.assertEqual(first["rows"], 2)
        self.assertEqual(self.compute.call_count, 4)
        for token in [*self.keys, "new-private", str(self.folder)]:
            self.assertNotIn(token, json.dumps(first))

    def test_training_duplicate_inputs_are_excluded_but_all_keys_are_frozen(self):
        hashes = [self.hashes[0], self.hashes[0], *self.hashes[2:]]
        self.loader.return_value = self.keys, self.scores, hashes, bench.digest(b"synthetic archive")
        self.clock.return_value = self.frozen
        lock = self.folder / "deduplicated-freeze.json"
        report = bench.freeze(lock, "cpu")
        self.assertEqual(report["source_rows"], 6)
        self.assertEqual(report["fit_rows"], 5)
        self.assertEqual(report["duplicate_inputs_excluded"], 1)
        data = bench.read_freeze(lock, report["freeze_sha256"])
        self.assertEqual(data["training"]["keys"], self.keys)
        self.assertEqual(data["training"]["input_sha256"], hashes)

    def test_changed_public_freeze_hash_and_each_asset_rejected_before_scoring(self):
        with self.assertRaisesRegex(bench.Invalid, "public SHA256"):
            bench.evaluate(self.manifest, "0" * 64, self.lock, "cpu")
        original = self.lock.read_bytes()
        self.lock.write_bytes(original + b" ")
        with self.assertRaisesRegex(bench.Invalid, "public SHA256"):
            bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.lock.write_bytes(original)
        for path in self.assets.values():
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(bench.Invalid, "assets or configuration differ"):
                bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
            path.write_bytes(original)
        changed = self.identity("cpu")
        changed["config"]["seed"] = 7
        with patch.object(bench, "scorer_identity", return_value=changed), \
                self.assertRaisesRegex(bench.Invalid, "assets or configuration differ"):
            bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.live.assert_not_called()

    def test_repeated_and_training_keys_changed_bytes_and_duplicate_audio_rejected(self):
        original = self.entries()
        cases = []
        for key in (original[0]["key"], self.keys[0]):
            entries = [dict(e) for e in original]
            entries[1]["key"] = key
            cases.append((entries, "repeated key"))
        entries = [dict(e) for e in original]
        entries[1]["audio_sha256"] = entries[0]["audio_sha256"]
        cases.append((entries, "repeated audio"))
        for entries, error in cases:
            self.write_entries(entries)
            with self.assertRaisesRegex(bench.Invalid, error):
                bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.write_entries(original)
        self.audio[0].write_bytes(b"changed bytes")
        with self.assertRaisesRegex(bench.Invalid, "audio bytes disagree"):
            bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.live.assert_not_called()

    def test_record_repeated_key_cannot_append_and_timestamps_fail_closed(self):
        payload = self.manifest.read_bytes()
        with self.assertRaisesRegex(bench.Invalid, "repeated key"):
            bench.record(self.audio[1], "new-private-0", self.manifest, self.sha, self.lock)
        self.assertEqual(payload, self.manifest.read_bytes())
        for stamp in (self.frozen.isoformat(), bench.CUTOFF.isoformat(),
                      "2027-01-01T00:00:00+08:00", "2026-12-03T00:00:00"):
            entries = self.entries()
            entries[0]["observed_at"] = stamp
            self.write_entries(entries)
            with self.assertRaises(ValueError):
                bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
            self.manifest.write_bytes(payload)
        self.clock.return_value = bench.CUTOFF
        with self.assertRaises(bench.Invalid):
            bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        with self.assertRaisesRegex(bench.Invalid, "before the December 2 cutoff"):
            bench.freeze(self.folder / "late.json", "cpu")
        self.live.assert_not_called()

    def test_duplicate_inputs_nonfinite_inputs_scores_and_weights_rejected(self):
        for x in (self.windows[0], np.full((15, 1024), np.nan)):
            self.encoder.embed_file.side_effect = None
            self.encoder.embed_file.return_value = x
            with self.assertRaises(bench.Invalid):
                bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.encoder.embed_file.return_value = self.windows[6]
        with self.assertRaisesRegex(bench.Invalid, "inputs repeat"):
            bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        self.encoder.embed_file.side_effect = self.embed
        self.compute.side_effect = None
        for value in (np.nan, np.inf):
            self.compute.return_value = np.full(15, value)
            with self.assertRaises(bench.Invalid):
                bench.evaluate(self.manifest, self.sha, self.lock, "cpu")
        for weights in ([float("nan"), 0, 1], [-.1, .5, .6], [0, 0, 0]):
            with self.assertRaises(bench.Invalid):
                bench.metrics(self.scores, weights)
        with self.assertRaises(bench.Invalid):
            bench.fit_weights(np.full((3, 15), np.nan))

    def test_loader_uses_sorted_exact_keys_and_actual_routed_arrays(self):
        module = ModuleType("check_discovery_window_cohesion")
        module.OUT = self.folder
        labels = np.array([True, False, True, False, False, True])

        def routed(keys, supplied):
            np.testing.assert_array_equal(keys, self.keys)
            np.testing.assert_array_equal(supplied, labels)
            return iter(self.windows[:6])

        module.outside_windows = Mock(side_effect=routed)
        archive = self.folder / "outside_ar_diffusion_full_20261130.npz"
        np.savez(archive, files=np.array(self.keys)[::-1], new_like=labels[::-1],
                 diffusion=self.scores[::-1])
        # Bypass setUp's loader double, but keep all paths inside this synthetic fixture.
        real_loader = REAL_LOADER
        with patch.dict("sys.modules", {module.__name__: module}):
            keys, scores, hashes, sha = real_loader()
            self.assertEqual(keys, self.keys)
            np.testing.assert_array_equal(scores, self.scores)
            self.assertEqual(hashes, self.hashes)
            self.assertEqual(sha, bench.file_sha(archive))
            np.savez(archive, files=np.array([self.keys[0]] * 6), new_like=labels,
                     diffusion=self.scores)
            with self.assertRaisesRegex(bench.Invalid, "repeated training keys"):
                real_loader()
        module.outside_windows.assert_called_once()

    def test_cli_outputs_only_aggregates_and_sanitizes_upstream_diagnostics(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = bench.main(["evaluate", "--manifest", str(self.manifest), "--freeze-file",
                               str(self.lock), "--expected-freeze-sha256", self.sha, "--device", "cpu"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["rows"], 2)
        self.assertNotIn("private", output.getvalue())

        def fail(*args):
            print("private model diagnostic")
            print("private decoder diagnostic", file=bench.sys.stderr)
            raise OSError("private path")

        output, error = io.StringIO(), io.StringIO()
        with patch.object(bench, "evaluate", side_effect=fail), \
                redirect_stdout(output), redirect_stderr(error):
            code = bench.main(["evaluate", "--manifest", "unused", "--expected-freeze-sha256", self.sha])
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("private", error.getvalue())
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
            bench.main(["evaluate", "private-unknown-argument"])
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("private", error.getvalue())


REAL_LOADER = bench.load_training


class ScorerIdentityTest(unittest.TestCase):
    def test_actual_asset_selection_and_legacy_background_metadata(self):
        with tempfile.TemporaryDirectory(prefix="fixed3_assets_", dir=bench.HERE) as folder:
            root = Path(folder)
            dirs = {k: root / k for k in ("conditional_diffusion", "diffusion_background")}
            for path in dirs.values():
                path.mkdir()
                (path / "model.pt").write_bytes(b"synthetic model")
                (path / "metrics.json").write_bytes(bench.json_bytes({"preprocess_id": "synthetic"}))
            (dirs["conditional_diffusion"] / "features.joblib").write_bytes(b"actual synthetic features")
            (root / "audio.pth").write_bytes(b"synthetic audio tower")
            (root / "configs").mkdir()
            (root / "configs/config_2023.yml").write_bytes(b"synthetic config")
            audio = ModuleType("msclap_audio")
            audio.DIM, audio.PREPROCESS_ID = 1024, "synthetic"
            audio._audio_import_compat = Mock()
            audio._current_cache_settings = lambda: {}
            torch = ModuleType("torch")
            torch.load = Mock(return_value={"steps": 100})  # Legacy background has no preprocess_id.
            torch.version = SimpleNamespace(cuda=None)
            msclap = ModuleType("msclap")
            msclap.__file__ = str(root / "__init__.py")
            hub = ModuleType("huggingface_hub")
            hub.hf_hub_download = Mock(return_value=str(root / "audio.pth"))
            export = ModuleType("export_128k_comparison")
            export.DIRS = dirs
            modules = {m.__name__: m for m in (audio, torch, msclap, hub, export)}
            with patch.dict("sys.modules", modules), patch.object(bench, "version", return_value="synthetic"), \
                    patch.dict(bench.os.environ, {"MSCLAP_TRANSCODE_BITRATE": ""}):
                identity = bench.scorer_identity("cpu")
                for name, path in (("features", dirs["conditional_diffusion"] / "features.joblib"),
                                   ("personal_model", dirs["conditional_diffusion"] / "model.pt"),
                                   ("background_model", dirs["diffusion_background"] / "model.pt")):
                    self.assertEqual(identity["asset_sha256"][name], bench.file_sha(path))
                    original = path.read_bytes()
                    path.write_bytes(original + b"changed")
                    self.assertNotEqual(identity, bench.scorer_identity("cpu"))
                    path.write_bytes(original)
            audio._audio_import_compat.assert_called()
            self.assertTrue(hub.hf_hub_download.call_args.kwargs["local_files_only"])
            self.assertEqual(identity["config"]["noise_schedule_steps"], 100)
            self.assertEqual(identity["config"]["fixed_indices"], [2, 7, 12])


if __name__ == "__main__":
    unittest.main()
