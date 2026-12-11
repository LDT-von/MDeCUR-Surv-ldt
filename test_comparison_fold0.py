"""Synthetic checks for the standalone adaptive dual-scale R/U workflow."""

from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import comparison_fold0 as compare
from cancer_parity import _json_float, dct_bin_edges
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from dense_routed_baseline import DAMISurv, ExplicitAdaptiveDenseDecoupling
from dense_routed_runner import replay_routed


RU_ARM = 'routed_ru_aux'
RUNTIME = Path(compare.__file__).resolve().parent
TERMS = {
    f'{scale}_{term}'
    for scale in ('global', 'dense')
    for term in ('path_within', 'rna_within', 'common', 'unique')
}


class RoutedFold0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        generator = torch.Generator().manual_seed(18)
        rows = []
        train_count = 28  # Leave enough patients for one eligible batch after assigning donors.
        for i in range(train_count + 4):
            # Short bags exercise production-budget zero padding without including it in attention.
            patches = torch.randn(9 + i % 3, 6, generator=generator)
            patches += 3 * torch.randn(1, 6, generator=generator)
            torch.save(patches, self.root / f'p{i}.pt')
            np.save(self.root / f'g{i}.npy', torch.randn(8, generator=generator).numpy())
            if i < train_count:
                split, time, event = 'train', i + 1, int(i % 3 != 0)
            else:
                split = 'val'
                time = [2.5, 7.5, 12.5, 18.5][i - train_count]
                event = [1, 0, 1, 1][i - train_count]
            rows.append([f'p{i}', split, f'p{i}.pt', f'g{i}.npy', time, event])

        self.manifest = self.root / 'manifest.csv'
        self.reference = self.root / 'survival_reference.csv'
        self.write_csv(self.manifest, ['patient_id', 'split', 'wsi_pt', 'rna_npy', 'time', 'event'], rows)
        self.write_csv(self.reference, ['patient_id', 'split', 'time', 'event'],
                       ([r[0], r[1], r[4], r[5]] for r in rows))
        self.genes = self.root / 'genes.txt'
        self.pathways = self.root / 'pathways.gmt'
        genes = [f'GENE{i}' for i in range(8)]
        self.genes.write_text('\n'.join(genes) + '\n', encoding='utf-8')
        self.pathways.write_text('\n'.join(
            '\t'.join([f'pathway{i}', f'id{i}', *(genes[i:i + 5])]) for i in range(4)
        ) + '\n', encoding='utf-8')
        cohort = load_stream_manifest(self.manifest, 'single_view', include_test=False)
        try:
            fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        finally:
            compare.close(cohort)

        self.ref_run = self.root / 'parity_reference'
        self.ref_run.mkdir()
        # The reference establishes input identity. Its checkpoint is hashed, never loaded.
        (self.ref_run / 'checkpoint.pt').write_bytes(b'synthetic-reference-file')
        events = np.array([r[5] for r in rows[:train_count]])
        self.original = {
            'endpoint': 'DSS', 'time_unit': 'months', 'n_bins': 4, 'alpha_surv': .5,
            'num_patches': 4096,
            'config': {'seed': 3, 'epochs': 30, 'rna_scale_policy': 'none'},
            'history': [{}] * 30, 'effective_loss_weights': {'any': 0.},
            'manifest_sha256': compare.digest(self.manifest), 'cohort_input_sha256': fingerprint,
            'patients': {'train': train_count, 'val': 4}, 'events': {'train': int(events.sum()), 'val': 3},
            'bin_edges': [_json_float(x) for x in dct_bin_edges(np.arange(1, train_count + 1), events)],
            'model_kwargs': dict(
                path_dim=6, rna_dim=8, hidden=16, common=8, local_dim=8, local_common=4, bins=4,
                pathway_indices=[[j, (j + 1) % 8, (j + 3) % 8] for j in range(8)],
                interaction_strength=.2, match_temperature=.2,
            ),
        }
        self.save_report()

    @staticmethod
    def write_csv(path, header, rows):
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def save_report(self):
        (self.ref_run / 'report.json').write_text(json.dumps(self.original), encoding='utf-8')

    def plan_data(self, **kwargs):
        return compare.make_plan(self.manifest, self.reference, self.ref_run, **kwargs)

    def plan(self, **kwargs):
        path = self.root / 'plan.json'
        compare.write_new(path, self.plan_data(**kwargs))
        return path, compare.digest(path)

    def cli(self, folder, *args, hash_seed='0', expect_success=True):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed,
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        env.pop('PYTHONPATH', None)
        result = subprocess.run([sys.executable, '-X', 'utf8', str(folder / 'comparison_fold0.py'),
                                 *(str(arg) for arg in args)],
                                capture_output=True, text=True, encoding='utf-8', env=env, cwd=folder,
                                timeout=120)
        if expect_success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def test_plan_uses_completed_reference_and_exact_train_bins(self):
        plan = self.plan_data()
        self.assertEqual(plan['available_models'], [compare.ROUTED_STAGE0, RU_ARM])
        self.assertEqual(plan['routed_models'], [RU_ARM])
        self.assertEqual(plan['settings']['fold'], 0)
        self.assertEqual(plan['routed_settings']['ru_epochs'], 100)
        self.assertEqual(plan['settings']['epochs'], 100)
        self.assertEqual(plan['settings']['patient_batch_size'], 20)
        self.assertEqual(plan['settings']['loss_version'], 'patientwise_clamped_discrete_v1')
        self.assertEqual(plan['inputs']['patients'], self.original['patients'])
        self.assertEqual(plan['inputs']['bin_edges'], self.original['bin_edges'])
        self.assertEqual(set(plan['routed_settings']['ru_auxiliary_weights']), TERMS)
        self.assertTrue(all(x > 0 for x in plan['routed_settings']['ru_auxiliary_weights'].values()))
        self.assertNotIn('miib_settings', plan)
        self.assertFalse(plan['hash_seed_state']['sampler_depends_on_python_hash'])

    def test_rejects_test_rows_before_opening_their_inputs(self):
        with self.manifest.open('a', encoding='utf-8') as handle:
            handle.write('sealed,test,DO_NOT_OPEN.pt,DO_NOT_OPEN.npy,SEALED,SEALED\n')
        with self.assertRaisesRegex(ValueError, 'test rejected BEFORE'):
            self.plan_data()

    def test_rejects_incomplete_reference_and_mismatched_labels(self):
        self.original['config']['seed'] = 4
        self.save_report()
        with self.assertRaisesRegex(ValueError, 'seed3'):
            self.plan_data()
        self.original['config']['seed'] = 3
        self.save_report()

        with self.reference.open(encoding='utf-8', newline='') as handle:
            reader = csv.reader(handle)
            header, *rows = reader
        self.assertEqual(rows[0][2], '1')
        rows[0][2] = '101'
        self.write_csv(self.reference, header, rows)
        with self.assertRaisesRegex(ValueError, 'labels differ'):
            self.plan_data()

    def test_plan_lock_rejects_plan_hash_and_changed_input(self):
        plan, digest = self.plan()
        with self.assertRaisesRegex(ValueError, 'Plan SHA mismatch'):
            compare.run_model(plan, '0' * 64, compare.ROUTED_STAGE0, self.root / 'bad_plan')
        (self.ref_run / 'checkpoint.pt').write_bytes(b'changed after planning')
        with self.assertRaisesRegex(ValueError, 'Plan no longer matches'):
            compare.run_model(plan, digest, compare.ROUTED_STAGE0, self.root / 'changed_input')
        self.assertFalse((self.root / 'bad_plan').exists())
        self.assertFalse((self.root / 'changed_input').exists())

    def test_second_training_load_still_checks_the_locked_inputs(self):
        plan, digest = self.plan()
        original = compare.load_inputs
        calls = 0

        def change_between_reads(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.original['model_kwargs']['interaction_strength'] = .7
                self.save_report()
            return original(*args, **kwargs)

        with patch.object(compare, 'load_inputs', side_effect=change_between_reads):
            with self.assertRaisesRegex(ValueError, 'between plan verification'):
                compare.run_model(plan, digest, compare.ROUTED_STAGE0, self.root / 'raced')
        self.assertFalse((self.root / 'raced').exists())

    def test_stage0_checkpoint_hash_is_checked_before_continuing(self):
        plan, plan_sha = self.plan()
        stage_dir = self.root / 'stage0'
        with redirect_stdout(io.StringIO()):
            compare.run_model(plan, plan_sha, compare.ROUTED_STAGE0, stage_dir, smoke=True)
            with self.assertRaisesRegex(ValueError, 'Stage-0 SHA256 mismatch'):
                compare.run_model(plan, plan_sha, RU_ARM, self.root / 'wrong_checkpoint',
                                  smoke=True, stage0=stage_dir / 'checkpoint.pt',
                                  stage0_sha256='0' * 64)
        self.assertFalse((self.root / 'wrong_checkpoint' / 'checkpoint_last.pt').exists())

    def test_cli_runs_with_only_ru_sources_and_replays_predictions(self):
        # Copy the production source set to a fresh directory. A missing dependency in the
        # source lock fails here, even while historical code still exists elsewhere.
        self.ref_run.rename(self.root / 'unused_reference')
        standalone_plan = compare.make_plan(self.manifest, self.reference,
                                            genes=self.genes, pathways=self.pathways)
        locked_sources = standalone_plan['source_sha256']
        for path in (self.genes, self.pathways):
            self.assertEqual(standalone_plan['inputs']['file_sha256'][str(path.resolve())], compare.digest(path))
        standalone = self.root / 'only_ru_sources'
        standalone.mkdir()
        for module in locked_sources:
            self.assertNotIn('miib', module.lower())
            relative = Path(*module.split('.')).with_suffix('.py')
            target = standalone / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(RUNTIME / relative, target)

        plan, stage_dir, result_dir = (self.root / name for name in ('cli.json', 'stage0', 'ru_aux'))
        plan_args = ('plan', '--routed-ru-only', '--routed-validation-curves', '--manifest', self.manifest,
                     '--survival-reference', self.reference, '--genes', self.genes, '--pathways', self.pathways)
        self.cli(standalone, *plan_args, '--out', plan)
        randomized_plan = self.root / 'cli_randomized.json'
        self.cli(standalone, *plan_args, '--out', randomized_plan, hash_seed='random')
        fixed = json.loads(plan.read_text(encoding='utf-8'))
        randomized = json.loads(randomized_plan.read_text(encoding='utf-8'))
        self.assertNotEqual(fixed.pop('hash_seed_state'), randomized.pop('hash_seed_state'))
        self.assertEqual(fixed, randomized)

        common = ('run', '--plan', plan, '--plan-sha256', compare.digest(plan), '--device', 'cpu', '--smoke')
        self.cli(standalone, *common, '--model', compare.ROUTED_STAGE0, '--out', stage_dir)
        stage = stage_dir / 'checkpoint.pt'
        self.cli(standalone, *common, '--model', 'DAMI-Surv', '--out', result_dir,
                 '--stage0', stage, '--stage0-sha256', compare.digest(stage))
        legacy_dir = self.root / 'legacy_ru_aux'
        self.cli(standalone, *common, '--model', RU_ARM, '--out', legacy_dir,
                 '--stage0', stage, '--stage0-sha256', compare.digest(stage))
        self.assertEqual((result_dir / 'val_predictions_last.csv').read_bytes(),
                         (legacy_dir / 'val_predictions_last.csv').read_bytes())
        warmup = json.loads((stage_dir / 'stage0.json').read_text(encoding='utf-8'))
        result = json.loads((result_dir / 'report.json').read_text(encoding='utf-8'))
        self.assertIs(ExplicitAdaptiveDenseDecoupling, DAMISurv)
        self.assertEqual(warmup['method_name'], 'DAMI-Surv')
        self.assertEqual(result['method_name'], 'DAMI-Surv')
        self.assertEqual(result['model_id'], RU_ARM)
        self.assertEqual(result['last_epoch'], 1)
        self.assertEqual(result['optimizer_steps'], 1)
        self.assertEqual(result['stage0_sha256'], compare.digest(stage))
        self.assertEqual(result['training_sampling_sha256'], warmup['training_sampling_sha256'])
        self.assertEqual(result['training_schedule_sha256'], warmup['training_schedule_sha256'])
        self.assertFalse(result['test_evaluated'])
        self.assertTrue(result['smoke_only'])
        warmup_row, = warmup['ru_warmup_history']
        continuation_row, = result['history']
        self.assertEqual(set(warmup_row['auxiliary_terms']), TERMS)
        self.assertEqual(set(continuation_row['auxiliary_terms']), TERMS)
        self.assertEqual(continuation_row['auxiliary_view_seed'], warmup_row['auxiliary_view_seed'] + 1)
        self.assertTrue(all(np.isfinite(value) and value >= 0
                            for value in continuation_row['auxiliary_terms'].values()))
        validation, = result['validation_curve']
        self.assertEqual(validation['epoch'], 1)
        self.assertEqual(validation['Harrell_C'], result['last_validation']['c_index'])
        self.assertEqual(validation['NLL'], result['last_validation']['validation_nll'])

        checkpoint = torch.load(result_dir / 'checkpoint_last.pt', weights_only=True, map_location='cpu')
        warmup_checkpoint = torch.load(stage, weights_only=True, map_location='cpu')
        self.assertEqual(checkpoint['method_name'], 'DAMI-Surv')
        self.assertEqual(warmup_checkpoint['method_name'], 'DAMI-Surv')
        self.assertEqual(checkpoint['architecture'], 'RoutedDenseSurvival')
        self.assertEqual(checkpoint['arm'], 'ru')
        self.assertTrue(any(not torch.equal(value, warmup_checkpoint['model_state'][name])
                            for name, value in checkpoint['model_state'].items()
                            if torch.is_tensor(value)))
        for name in ('checkpoint_best_c.pt', 'checkpoint_min_nll.pt'):
            selected = torch.load(result_dir / name, weights_only=True, map_location='cpu')
            self.assertEqual(selected['validation_point'], validation)
            self.assertTrue(all(torch.equal(value, selected['model_state'][key])
                                for key, value in checkpoint['model_state'].items()
                                if torch.is_tensor(value)))
        cohort = load_stream_manifest(self.manifest, 'single_view', include_test=False)
        try:
            validation_data = cohort['val']
            bags = [BudgetedPatientBag(bag, checkpoint['num_patches'], 'eval', 3)
                    for bag in validation_data['bags']]
            val_rna = transform_rna(validation_data['rna'], checkpoint)
            replay = replay_routed(checkpoint, bags, val_rna, torch.device('cpu'))
            legacy_checkpoint = {key: value for key, value in checkpoint.items() if key != 'method_name'}
            legacy_replay = replay_routed(legacy_checkpoint, bags, val_rna, torch.device('cpu'))
            torch.testing.assert_close(legacy_replay['logits'], replay['logits'], rtol=0, atol=0)
            with (result_dir / 'val_predictions_last.csv').open(encoding='utf-8', newline='') as handle:
                predictions = list(csv.DictReader(handle))
            self.assertEqual([row['patient_id'] for row in predictions], validation_data['ids'])
            saved = [[float(row[f'survival_bin_{i}']) for i in range(4)] for row in predictions]
            np.testing.assert_allclose(replay['survival'].tolist(), saved, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(replay['risk'].tolist(),
                                       [float(row['risk']) for row in predictions], rtol=1e-6, atol=1e-7)
        finally:
            compare.close(cohort)

        # A syntactically valid code change also invalidates the locked plan.
        with (standalone / 'comparison_fold0.py').open('a', encoding='utf-8') as handle:
            handle.write('\n# Modified after plan creation.\n')
        invalid = self.cli(standalone, *common, '--model', compare.ROUTED_STAGE0,
                           '--out', self.root / 'changed_source', expect_success=False)
        self.assertIn('Plan no longer matches', invalid.stderr)


if __name__ == '__main__':
    unittest.main()
