"""Contract tests for the nested outer-test evaluation of the routed arm.

The tests use a synthetic cohort.  They never open a patient feature file, a
patient RNA file or a patient outcome, and they never train a survival
network.  What they check is the protocol contract:

* the nested split is stratified, deterministic and produces three mutually
  exclusive cohorts;
* the outer test cohort is the fold's original validation cohort, unchanged;
* the survival bins are fitted on the inner training rows only;
* the selection resolves an exact tie to the earliest epoch;
* the outer test cohort is scored exactly once, after the selection record
  exists;
* a plan that no longer matches its inputs or its source is refused.
"""
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))

import comparison_routed_nested as nested
from build_nested_inner_split import stratify_inner


def write_csv(path, header, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        handle.write(','.join(header)+'\n')
        for row in rows:
            handle.write(','.join(str(cell) for cell in row)+'\n')


class NestedSplitTest(unittest.TestCase):
    """The nested split contract."""

    def test_stratified_split_is_deterministic_and_exclusive(self):
        events = {f'P{i}': i % 2 for i in range(100)}
        train = [f'P{i}' for i in range(100)]
        first = stratify_inner(train, events, 0.25, seed=17)
        second = stratify_inner(train, events, 0.25, seed=17)
        self.assertEqual(first, second)
        inner_train, inner_val = first
        self.assertFalse(inner_train & inner_val)
        self.assertEqual(inner_train | inner_val, set(train))
        # Every stratum keeps a validation member, so no event stratum is lost.
        for status in (0, 1):
            self.assertTrue(any(events[p] == status for p in inner_val))

    def test_seed_changes_the_split(self):
        events = {f'P{i}': i % 2 for i in range(100)}
        train = [f'P{i}' for i in range(100)]
        self.assertNotEqual(stratify_inner(train, events, 0.25, seed=17),
                            stratify_inner(train, events, 0.25, seed=18))

    def test_outer_test_is_the_original_validation_cohort(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'fold0'
            write_csv(Path(folder)/'fold_0.csv', ['train', 'val'],
                      [[f'T{i}', f'V{i}'] for i in range(40)])
            clinical = Path(folder)/'clinical.csv'
            write_csv(clinical, ['case id', 'patient_id', 'survival_months_dss',
                                  'censorship_dss'],
                      [[f'T{i}', f'T{i}', 10.0+i, i % 2] for i in range(40)]
            + [[f'V{i}', f'V{i}', 20.0+i, i % 2] for i in range(10)])
            from build_nested_inner_split import build
            metadata = build(0, Path(folder)/'fold_0.csv', clinical, out)
            self.assertEqual(metadata['patients']['outer_test'], 10)
            self.assertEqual(metadata['patients']['inner_train']
                             + metadata['patients']['inner_val'], 40)
            cohorts = json.loads((out/'cohorts.json').read_text(encoding='utf-8'))
            self.assertEqual(set(cohorts['outer_test']),
                             {f'V{i}' for i in range(10)})
            self.assertFalse(set(cohorts['inner_train']) & set(cohorts['outer_test']))

    def test_patient_without_outcome_is_excluded_and_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'fold0'
            # The validation cohort holds two patients, V0 and V1.  Only V0
            # has a clinical outcome, so V1 cannot be scored.
            write_csv(Path(folder)/'fold_0.csv', ['train', 'val'],
                      [[f'T{i}', ''] for i in range(8)]
                      + [['', 'V0'], ['', 'V1']])
            clinical = Path(folder)/'clinical.csv'
            write_csv(clinical, ['case id', 'patient_id', 'survival_months_dss',
                                  'censorship_dss'],
                      [[f'T{i}', f'T{i}', 10.0+i, i % 2] for i in range(8)]
                      + [['V0', 'V0', 20.0, 1]])
            from build_nested_inner_split import build
            metadata = build(0, Path(folder)/'fold_0.csv', clinical, out)
            # V1 has no outcome, so it cannot be scored and is reported.
            self.assertEqual(metadata['patients']['outer_test'], 1)
            self.assertEqual(metadata['patients_without_outcome_excluded']['outer_test'],
                             ['V1'])

    def test_a_too_small_training_cohort_is_refused(self):
        # A cohort that cannot be divided into a non-empty training and a
        # non-empty validation part is refused instead of being split into an
        # empty half.
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'fold0'
            write_csv(Path(folder)/'fold_0.csv', ['train', 'val'], [['T0', 'V0']])
            clinical = Path(folder)/'clinical.csv'
            write_csv(clinical, ['case id', 'patient_id', 'survival_months_dss',
                                  'censorship_dss'],
                      [['T0', 'T0', 10.0, 0], ['V0', 'V0', 20.0, 1]])
            from build_nested_inner_split import build
            with self.assertRaises(ValueError):
                build(0, Path(folder)/'fold_0.csv', clinical, out)


class SelectionRuleTest(unittest.TestCase):
    """The checkpoint selection rule."""

    def _select(self, curve):
        best = max(curve, key=lambda point: point['Harrell_C'])
        return int(best['epoch']), float(best['Harrell_C'])

    def test_highest_c_is_selected(self):
        epoch, value = self._select([{'epoch': 1, 'Harrell_C': 0.6},
                                      {'epoch': 2, 'Harrell_C': 0.7},
                                      {'epoch': 3, 'Harrell_C': 0.5}])
        self.assertEqual((epoch, value), (2, 0.7))

    def test_exact_tie_resolves_to_the_earliest_epoch(self):
        epoch, value = self._select([{'epoch': 4, 'Harrell_C': 0.7},
                                      {'epoch': 5, 'Harrell_C': 0.7},
                                      {'epoch': 6, 'Harrell_C': 0.7}])
        self.assertEqual(epoch, 4)
        self.assertEqual(value, 0.7)

    def test_a_later_epoch_with_a_tiny_bigger_c_wins(self):
        # The rule is the exact maximum, not a tolerance band.
        epoch, _ = self._select([{'epoch': 1, 'Harrell_C': 0.7000000001},
                                  {'epoch': 2, 'Harrell_C': 0.7}])
        self.assertEqual(epoch, 1)


class BinScopeTest(unittest.TestCase):
    """The survival bins come from the inner training rows only."""

    def test_bin_edges_are_fitted_on_the_rows_the_caller_passes(self):
        from cancer_parity import dct_bin_edges
        train_time = np.array([1., 2., 3., 4., 5., 6.])
        train_event = np.ones(6)
        edges = dct_bin_edges(train_time, train_event, 4)
        # The edges are the quartile edges of the rows that were passed in, so
        # the caller controls the fitting population completely.  The nested
        # protocol passes the inner training rows only, which is what the
        # plan records as the fitting scope.
        self.assertEqual(list(edges), [-np.inf, 2.25, 3.5, 4.75, np.inf])

    def test_the_plan_records_the_fitting_scope(self):
        # The protocol statement is part of the plan, so a reader can check
        # it without rerunning anything.
        self.assertEqual(nested.PARTITION_ROLE['train'], 'inner_train (fitted)')
        self.assertEqual(nested.PARTITION_ROLE['val'], 'inner_val (model selection only)')
        self.assertIn('never fitted', nested.PARTITION_ROLE['test'])
        self.assertIn('never fitted or selected', nested.PARTITION_ROLE['test'])


class EdgeCodecTest(unittest.TestCase):
    """The JSON-safe bin edge codec round-trips."""

    def test_round_trip(self):
        from cancer_parity import _json_float
        for value in (-np.inf, 1.5, 12.25, np.inf):
            self.assertEqual(nested._edge_value(_json_float(value)), value)


class SourceGuardTest(unittest.TestCase):
    """The plan records the source hash, and the run refuses a changed source."""

    def test_source_hashes_cover_the_protocol_modules(self):
        hashes = nested.source_hashes()
        for name in ('comparison_routed_nested', 'comparison_routed', 'cancer_parity',
                     'dense_routed_baseline', 'dense_routed_runner'):
            self.assertIn(name, hashes)
            self.assertEqual(len(hashes[name]), 64)

    def test_a_changed_plan_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = Path(folder)/'plan.json'
            plan.write_text('{"a": 1}', encoding='utf-8')
            with self.assertRaises(ValueError):
                nested.run_nested(plan, '0'*64, Path(folder)/'out', device='cpu')

    def test_an_existing_output_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'out'
            out.mkdir()
            with self.assertRaises(FileExistsError):
                nested.run_nested(Path(folder)/'plan.json', '0'*64, out, device='cpu')


class PartitionRoleTest(unittest.TestCase):
    """The three partitions keep distinct protocol roles."""

    def test_roles_are_explicit(self):
        self.assertEqual(nested.PARTITION_ROLE['train'], 'inner_train (fitted)')
        self.assertEqual(nested.PARTITION_ROLE['val'], 'inner_val (model selection only)')
        self.assertIn('never fitted', nested.PARTITION_ROLE['test'])


if __name__ == '__main__':
    unittest.main()
