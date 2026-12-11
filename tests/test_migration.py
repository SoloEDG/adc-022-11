"""Acceptance tests for the v2 checkpoint and the v1 migration path."""
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import unittest

import numpy as np

from dptrain import grads as grads_mod
from dptrain.account import Accountant
from dptrain.data import synthetic
from dptrain.engine import Engine, EngineConfig
from dptrain.state import (CheckpointError, STATE_VERSION, load, load_executable,
                           migrate_file, migrate_legacy, save, save_state)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEGACY = os.path.join(ROOT, "legacy")
FIXTURE = os.path.join(LEGACY, "run-a-v1.npz")
VARIANTS = os.path.join(LEGACY, "variants")

RUN = dict(batch=64, sigma=0.1, clip=1.0, lr=0.5, seed=7, delta=1e-5)
N, DIM, CLASSES = 512, 8, 16


def _data():
    return synthetic(n=N, dim=DIM, classes=CLASSES, seed=8)


def _params():
    return grads_mod.init_params(CLASSES, DIM, seed=7).flat()


class LegacyFixtureMixin:
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(FIXTURE):
            raise unittest.SkipTest("legacy fixture missing")
        cls.data = _data()
        cls.params = _params()


class TestMigrationContinuesExactly(LegacyFixtureMixin, unittest.TestCase):
    def test_three_steps_match_continuous_run(self):
        reference = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        for _ in range(15):
            reference.run_step(reference.next_plan())

        resumed = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        state = resumed.load(FIXTURE)
        self.assertEqual(state["version"], STATE_VERSION)
        self.assertEqual(resumed.optimizer.step, 12)
        for _ in range(3):
            resumed.run_step(resumed.next_plan())

        diff = float(np.max(np.abs(resumed.optimizer.params - reference.optimizer.params)))
        self.assertLessEqual(diff, 1e-12)
        self.assertEqual(resumed.optimizer.step, 15)

    def test_parameters_and_step_restored(self):
        with np.load(FIXTURE, allow_pickle=False) as z:
            expected = np.asarray(z["params"], dtype=np.float64)
        state = migrate_legacy(FIXTURE, dataset_n=N)
        np.testing.assert_array_equal(state["params"], expected)
        self.assertEqual(state["step"], 12)
        self.assertEqual(state["optimizer"]["momentum_available"], False)
        self.assertEqual(state["momentum"].shape, expected.shape)
        self.assertFalse(np.any(state["momentum"]))

    def test_epsilon_never_below_legacy_record(self):
        state = migrate_legacy(FIXTURE, dataset_n=N)
        with np.load(FIXTURE, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        self.assertGreaterEqual(state["spent_epsilon"], float(meta["spent_epsilon"]))
        self.assertGreaterEqual(state["spent_epsilon"], 2.5)
        self.assertEqual(state["ledger"]["epsilon_floor"], float(meta["spent_epsilon"]))
        for key in ("epsilon_nominal", "epsilon_replayed"):
            self.assertGreaterEqual(state["spent_epsilon"] + 1e-12, state["ledger"][key])

    def test_ledger_keeps_floor_across_resume(self):
        resumed = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        resumed.load(FIXTURE)
        before = resumed.accountant.epsilon()
        self.assertGreaterEqual(before, 2.5)
        for _ in range(3):
            resumed.run_step(resumed.next_plan())
        self.assertGreaterEqual(resumed.accountant.epsilon(), before)

    def test_stricter_legacy_record_wins_over_relaxed_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            save(path, self.params, 12, 2.5)
            companion = {"q": 0.125, "sigma": 1.5, "delta": 1e-5,
                         "batch": 64, "seed": 7, "steps": 12,
                         "checkpoint": "run-v1.npz"}
            with open(os.path.join(d, "run-v1.json"), "w") as fh:
                json.dump(companion, fh)
            state = migrate_legacy(path, dataset_n=N)
            # The relaxed sigma re-computes 2.47, below the spent 2.5.
            self.assertGreaterEqual(state["ledger"]["epsilon_nominal"], 0.0)
            self.assertGreaterEqual(state["spent_epsilon"], 2.5)
            self.assertEqual(state["spent_epsilon"], 2.5)
            self.assertGreaterEqual(state["spent_epsilon"], state["ledger"]["epsilon_nominal"])

    def test_zero_spent_epsilon_is_not_under_reported(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            save(path, self.params, 12, 0.0)
            with open(os.path.join(d, "run-v1.json"), "w") as fh:
                json.dump({"q": 0.125, "sigma": 0.1, "delta": 1e-5,
                           "batch": 64, "seed": 7, "steps": 12,
                           "checkpoint": "run-v1.npz"}, fh)
            state = migrate_legacy(path, dataset_n=N)
            # Replayed composition for the 12 recorded steps is what the engine
            # actually charged, so a zero legacy number cannot hide it.
            self.assertGreater(state["spent_epsilon"], 0.0)
            self.assertGreaterEqual(
                state["spent_epsilon"] + 1e-12, state["ledger"]["epsilon_replayed"])


class TestV2RoundTrip(LegacyFixtureMixin, unittest.TestCase):
    def test_roundtrip_restores_everything(self):
        eng = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        for _ in range(12):
            eng.run_step(eng.next_plan())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v2.npz")
            eng.save(path)
            other = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
            state = other.load(path)
            self.assertEqual(state["version"], STATE_VERSION)
            np.testing.assert_array_equal(other.optimizer.params, eng.optimizer.params)
            np.testing.assert_array_equal(other.optimizer.momentum, eng.optimizer.momentum)
            self.assertEqual(other.optimizer.step, eng.optimizer.step)
            self.assertEqual(other.accountant.attempted, eng.accountant.attempted)
            self.assertEqual(other.accountant.epsilon(), eng.accountant.epsilon())
            # Sampler state is restored, so the next plan is identical.
            self.assertEqual(other.next_plan().records(), eng.next_plan().records())

    def test_resume_three_steps_is_bit_identical(self):
        reference = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        for _ in range(15):
            reference.run_step(reference.next_plan())
        first = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        for _ in range(12):
            first.run_step(first.next_plan())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v2.npz")
            first.save(path)
            second = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
            second.load(path)
        for _ in range(3):
            second.run_step(second.next_plan())
        self.assertLessEqual(
            float(np.max(np.abs(second.optimizer.params - reference.optimizer.params))), 1e-12)

    def test_checkpoint_size_budget(self):
        eng = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        for _ in range(12):
            eng.run_step(eng.next_plan())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v2.npz")
            eng.save(path)
            self.assertLessEqual(os.path.getsize(path), 256 * 1024)
            out = os.path.join(d, "migrated.npz")
            migrate_file(FIXTURE, out, dataset_n=N)
            self.assertLessEqual(os.path.getsize(out), 256 * 1024)

    def test_write_budget_is_enforced(self):
        eng = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v2.npz")
            eng.save(path)
            with np.load(path, allow_pickle=False) as z:
                params, momentum, meta = z["params"], z["momentum"], json.loads(str(z["meta"]))
            # Pad the ledger with an incompressible blob larger than the budget.
            rng = np.random.default_rng(0)
            meta["ledger"]["blob"] = rng.bytes(300 * 1024).hex()
            with self.assertRaises(CheckpointError):
                save_state(path, {"version": STATE_VERSION, "params": params,
                                  "momentum": momentum, "step": 0,
                                  "optimizer": meta["optimizer"],
                                  "sampler": meta["sampler"],
                                  "accountant": meta["accountant"],
                                  "ledger": meta["ledger"], "config": meta["config"],
                                  "model": meta["model"], "extra": meta["extra"]})

    def test_migration_median_time_budget(self):
        times = []
        for _ in range(15):
            start = time.perf_counter()
            migrate_legacy(FIXTURE, dataset_n=N)
            times.append(time.perf_counter() - start)
        self.assertLessEqual(statistics.median(times) * 1000.0, 10.0)


class TestRejection(LegacyFixtureMixin, unittest.TestCase):
    def _live(self):
        eng = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
        eng.run_step(eng.next_plan())
        return eng

    def _snapshot(self, eng):
        return (eng.optimizer.params.copy(), eng.optimizer.momentum.copy(),
                eng.optimizer.step, eng.accountant.attempted, eng.accountant.floor,
                eng.accountant.epsilon(), eng.sampler._pos, eng.sampler._epoch)

    def _assert_untouched(self, eng, before):
        after = self._snapshot(eng)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:5], after[2:5])
        self.assertEqual(before[5], after[5])
        self.assertEqual(before[6:], after[6:])

    def test_bad_variants_rejected_without_touching_live_state(self):
        cases = {
            "truncated-v1": "trunc",
            "conflict-v1": "conflict",
            "badversion-v1": "version",
        }
        for name, needle in cases.items():
            path = os.path.join(VARIANTS, name + ".npz")
            if not os.path.exists(path):
                self.skipTest("variant %s missing" % name)
            eng = self._live()
            before = self._snapshot(eng)
            with self.assertRaises(CheckpointError) as ctx:
                eng.load(path)
            self.assertIn(needle, str(ctx.exception).lower())
            self._assert_untouched(eng, before)

    def test_rejects_conflicting_field_without_companion(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            meta = {"version": 1, "step": 3, "spent_epsilon": 1.0, "epsilon": 2.0}
            np.savez(path, params=self.params, meta=np.asarray(json.dumps(meta)))
            with self.assertRaises(CheckpointError):
                migrate_legacy(path, config={"q": 0.125, "sigma": 0.1, "delta": 1e-5,
                                             "batch": 64, "seed": 7}, dataset_n=N)

    def test_rejects_step_beyond_recorded_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            save(path, self.params, 13, 1.0)
            with open(os.path.join(d, "run-v1.json"), "w") as fh:
                json.dump({"q": 0.125, "sigma": 0.1, "delta": 1e-5, "batch": 64,
                           "seed": 7, "steps": 12, "checkpoint": "run-v1.npz"}, fh)
            with self.assertRaises(CheckpointError):
                migrate_legacy(path, dataset_n=N)

    def test_rejects_unknown_version_in_either_format(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.npz")
            np.savez(path, params=self.params, momentum=self.params,
                     meta=np.asarray(json.dumps({"version": 99})))
            with self.assertRaises(CheckpointError):
                load_executable(path)
            with self.assertRaises(ValueError):
                load(path)

    def test_legacy_alternate_scalar_layout(self):
        # Older builds wrote step/epsilon as separate scalar arrays.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            np.savez(path, params=self.params, step=np.int64(12),
                     epsilon=np.float64(2.5), version=np.int64(1))
            state = migrate_legacy(path, config={"q": 0.125, "sigma": 1.5,
                                                 "delta": 1e-5, "batch": 64, "seed": 7},
                                   dataset_n=N)
            self.assertEqual(state["step"], 12)
            self.assertGreaterEqual(state["spent_epsilon"], 2.5)

    def test_rejects_alternate_layout_with_conflicting_step(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            meta = {"version": 1, "step": 12, "spent_epsilon": 1.0}
            np.savez(path, params=self.params, step=np.int64(11),
                     meta=np.asarray(json.dumps(meta)))
            with self.assertRaises(CheckpointError):
                migrate_legacy(path, config={"q": 0.125, "sigma": 0.1, "delta": 1e-5,
                                             "batch": 64, "seed": 7}, dataset_n=N)

    def test_explicit_config_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run-v1.npz")
            save(path, self.params, 12, 2.5)
            with open(os.path.join(d, "run-v1.json"), "w") as fh:
                json.dump({"q": 0.125, "sigma": 0.1, "delta": 1e-5, "batch": 64,
                           "seed": 7, "steps": 12, "checkpoint": "run-v1.npz"}, fh)
            with self.assertRaises(CheckpointError):
                migrate_legacy(path, config={"q": 0.125, "sigma": 0.5},
                               dataset_n=N)

    def test_rejects_inconsistent_v2_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v2.npz")
            eng = Engine(self.data, self.params.copy(), EngineConfig(steps=15, **RUN))
            eng.run_step(eng.next_plan())
            eng.save(path)
            with np.load(path, allow_pickle=False) as z:
                params, momentum, meta = z["params"], z["momentum"], json.loads(str(z["meta"]))
            meta["ledger"]["epsilon"] = 1e-9
            meta["spent_epsilon"] = 1e-9
            np.savez(path, params=params, momentum=momentum,
                     meta=np.asarray(json.dumps(meta, sort_keys=True)))
            with self.assertRaises(CheckpointError):
                load_executable(path)


class TestEngineAtomicity(unittest.TestCase):
    def test_late_failure_does_not_commit_partial_state(self):
        from dptrain.account import Accountant

        data = _data()
        params = _params()
        eng = Engine(data, params.copy(), EngineConfig(steps=15, **RUN))
        eng.load(FIXTURE)
        before = (eng.optimizer.params.copy(), eng.optimizer.momentum.copy(),
                  eng.optimizer.step, eng.accountant.epsilon(), eng.sampler._pos)

        original = Accountant.restore

        def boom(self, state):
            raise ValueError("deliberate late failure")

        Accountant.restore = boom
        try:
            with self.assertRaises(ValueError):
                eng.load(FIXTURE)
        finally:
            Accountant.restore = original
        np.testing.assert_array_equal(before[0], eng.optimizer.params)
        np.testing.assert_array_equal(before[1], eng.optimizer.momentum)
        self.assertEqual(before[2], eng.optimizer.step)
        self.assertEqual(before[3], eng.accountant.epsilon())
        self.assertEqual(before[4], eng.sampler._pos)


class TestAccountantLedger(unittest.TestCase):
    def test_restore_never_lowers_epsilon(self):
        acc = Accountant(delta=1e-5, sigma=0.1, q_default=0.125)
        acc.restore({"attempted": 12, "q_default": 0.125, "sigma": 0.1,
                     "delta": 1e-5, "q_counts": [[0.125, 12]], "spent_epsilon": 3.0})
        self.assertGreaterEqual(acc.epsilon(), 3.0)
        acc.restore({"attempted": 12, "q_default": 0.125, "sigma": 1.5,
                     "delta": 1e-5, "q_counts": [[0.125, 12]], "spent_epsilon": 3.0})
        self.assertGreaterEqual(acc.epsilon(), 3.0)

    def test_rejects_q_counts_that_disagree_with_attempted(self):
        acc = Accountant()
        with self.assertRaises(ValueError):
            acc.restore({"attempted": 12, "q_counts": [[0.125, 5]]})


if __name__ == "__main__":
    unittest.main()
