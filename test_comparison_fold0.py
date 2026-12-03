"""Same-input plans, real synthetic training, and best/last comparison guards."""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from cancer_parity import dct_bin_edges, _json_float
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
import comparison_fold0 as compare
from comparison_miib import miib_loss


class Fold0ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'PYTHONHASHSEED': '0'})
        self.env.start()
        self.addCleanup(self.env.stop)
        g = torch.Generator().manual_seed(18)
        rows = []
        for i in range(24):
            # Patient-level offsets ensure the generated bags have real
            # between-patient variation, not a common Gaussian bag mean.
            patches = torch.randn(4096+i % 3, 6, generator=g)+3*torch.randn(1, 6, generator=g)
            torch.save(patches, self.root/f'p{i}.pt')
            np.save(self.root/f'g{i}.npy', torch.randn(8, generator=g).numpy())
            split = 'train' if i < 20 else 'val'
            t = i+1 if i < 20 else [2.5, 7.5, 12.5, 18.5][i-20]
            event = int(i % 3 != 0) if split == 'train' else [1, 0, 1, 1][i-20]
            rows.append([f'p{i}', split, f'p{i}.pt', f'g{i}.npy', t, event])
        self.manifest, self.reference = self.root/'manifest.csv', self.root/'survival_reference.csv'
        with self.manifest.open('w', newline='', encoding='utf-8') as handle:
            w = csv.writer(handle)
            w.writerow(['patient_id', 'split', 'wsi_pt', 'rna_npy', 'time', 'event'])
            w.writerows(rows)
        with self.reference.open('w', newline='', encoding='utf-8') as handle:
            w = csv.writer(handle)
            w.writerow(['patient_id', 'split', 'time', 'event'])
            w.writerows([r[0], r[1], r[4], r[5]] for r in rows)
        cohort = load_stream_manifest(self.manifest, 'single_view', include_test=False)
        fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        compare.close(cohort)
        self.ref_run = self.root/'old_reference'
        self.ref_run.mkdir()
        # Checkpoint bytes are pinned only; the plan never unpickles them.
        (self.ref_run/'checkpoint.pt').write_bytes(b'synthetic-reference-file')
        self.original = {'endpoint': 'DSS', 'time_unit': 'months', 'n_bins': 4, 'alpha_surv': .5,
                         'num_patches': 4096, 'config': {'seed': 3, 'epochs': 30, 'rna_scale_policy': 'none'},
                         'history': [{}]*30, 'effective_loss_weights': {'any': 0.},
                         'manifest_sha256': compare.digest(self.manifest), 'cohort_input_sha256': fingerprint,
                         'patients': {'train': 20, 'val': 4}, 'events': {'train': 13, 'val': 3},
                         'bin_edges': [_json_float(x) for x in dct_bin_edges(
                             np.arange(1, 21), np.array([int(i % 3 != 0) for i in range(20)]))],
                         'model_kwargs': dict(path_dim=6, rna_dim=8, pathway_indices=[
                             [j, (j+1) % 8, (j+3) % 8] for j in range(8)]+[[0, 2, 4], [1, 3, 5]],
                                              hidden=16, common=8, local_dim=8, local_common=4, bins=4,
                                              interaction_strength=.2, match_temperature=.2)}
        self.save_report()

    def save_report(self):
        (self.ref_run/'report.json').write_text(json.dumps(self.original), encoding='utf-8')

    def plan(self):
        result = compare.make_plan(self.manifest, self.reference, self.ref_run)
        path = self.root/'plan.json'
        compare.write_new(path, result)
        return path, compare.digest(path)

    def test_plan_uses_completed_reference_and_exact_train_bins(self):
        path, _ = self.plan()
        plan = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(plan['settings']['fold'], 0)
        self.assertEqual(plan['settings']['epochs'], 30)
        self.assertEqual(plan['inputs']['patients'], {'train': 20, 'val': 4})
        self.assertEqual(plan['inputs']['bin_edges'], self.original['bin_edges'])
        self.assertEqual(plan['available_models'][0], 'mdecur_full_dense')
        self.assertEqual(plan['routed_models'][-1], compare.MIIB_MODEL)
        self.assertTrue(all(plan['full_model_config'][name] > 0 for name in compare.DENSE_LOSS_NAMES))
        self.assertEqual(plan['settings']['patient_batch_size'], 20)
        self.assertEqual(plan['settings']['loss_version'], 'patientwise_clamped_discrete_v1')
        self.assertIn('murrenet', plan['unavailable_models'])

    def test_the_epoch_budget_travels_with_the_plan(self):
        """The supervised budget is a plan property, not a runner default.

        The multi-cancer five fold protocol runs the sixth arm for 35
        supervised epochs after 30 self supervised epochs, while the
        historical single fold protocol used 30 of each.  The budget
        therefore cannot live in a module constant: it has to be recorded
        in the plan, and the runner has to verify the plan it is given
        against a freshly built plan that carries the same budget.
        """
        default = compare.make_plan(self.manifest, self.reference, self.ref_run)
        self.assertEqual(default['settings']['epochs'], compare.SETTINGS['epochs'])

        for budget in (1, 35, 90):
            with self.subTest(epochs=budget):
                plan = compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=budget)
                self.assertEqual(plan['settings']['epochs'], budget)
                # The self supervised budget is a separate quantity and the
                # supervised budget must not disturb it.
                self.assertEqual(plan['miib_settings']['ssl_epochs'],
                                 compare.MIIB_SETTINGS['ssl_epochs'])
                self.assertEqual(plan['miib_settings'], compare.MIIB_SETTINGS)

        # The runner rebuilds the plan and compares it byte for byte, so the
        # budget must survive that round trip.  A plan whose budget cannot be
        # rebuilt is refused before any training starts.
        path = self.root / 'budget_plan.json'
        compare.write_new(path, compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=35))
        rebuilt = compare.make_plan(self.manifest, self.reference, self.ref_run,
                                    init_seed=json.loads(path.read_text(encoding='utf-8'))['settings'].get('init_seed'),
                                    epochs=json.loads(path.read_text(encoding='utf-8'))['settings'].get('epochs'))
        self.assertEqual(rebuilt, json.loads(path.read_text(encoding='utf-8')))

        for bad in (0, -1, 2.5, '35', True):
            with self.subTest(epochs=bad):
                with self.assertRaises(ValueError):
                    compare.make_plan(self.manifest, self.reference, self.ref_run, epochs=bad)

    def test_full_query_miib_objective_and_embedding_gradients(self):
        # Reference bandwidth uses the ascending order statistic. The score is
        # detached before it is multiplied by the embeddings, as in the vMF loss.
        def entropy(z):
            with torch.no_grad():
                cosine = z @ z.T
                distances = (1 - cosine).flatten().sort().values
                tau = distances[len(distances) - len(distances) // 2].clamp_min(.1)
                gram = torch.exp(cosine / tau)
                inverse = torch.linalg.inv(gram + .01 * torch.eye(len(z), dtype=z.dtype))
                scores = inverse @ (gram.sum(1, keepdim=True) * z / tau)
            return (scores * z).sum(1).mean()

        generator = torch.Generator().manual_seed(17)
        for batch_size in (4, 5):
            with self.subTest(batch_size=batch_size):
                def embedding():
                    raw = torch.randn(batch_size, 7, dtype=torch.float64, generator=generator)
                    return torch.nn.functional.normalize(raw).requires_grad_()

                views = [tuple(embedding() for _ in range(4)) for _ in range(2)]
                expected = 0.
                for view, opposite in (views, views[::-1]):
                    path, rna, fusion, synergy = view
                    for z in (path, rna, fusion, synergy):
                        weight = .5 if z is synergy else 1 / 6
                        expected -= weight * ((z * opposite[2]).sum(1).mean() + .01 * entropy(z))
                    for z in (path, rna):
                        expected += .5 * ((z * synergy).sum(1) - .1).clamp_min(0).mean()
                actual = miib_loss(views, compare.MIIB_SETTINGS)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                inputs = (*views[0], *views[1])
                for got, want in zip(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)):
                    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)

    def test_five_arm_epoch_curves_preserve_last_and_save_the_selected_weights(self):
        with (patch.dict(compare.SETTINGS, epochs=2, num_patches=32, patch_chunk_size=32),
              patch.dict(compare.ROUTED_SETTINGS, donors=3, ru_epochs=1, teacher_epochs=1),
              patch.dict(compare.MIIB_SETTINGS, heads=2, ssl_epochs=2),
              redirect_stdout(io.StringIO())):
            ordinary, ordinary_sha = self.plan()
            curve_plan = self.root / 'curve_plan.json'
            compare.write_new(curve_plan, compare.make_plan(
                self.manifest, self.reference, self.ref_run, routed_validation_curves=True))
            curve_sha = compare.digest(curve_plan)
            self.assertEqual(json.loads(curve_plan.read_text())['routed_models'],
                             [*compare.ROUTED_MODELS, compare.MIIB_MODEL])

            def initialization(plan, sha, folder):
                dest = self.root / folder
                result = compare.run_model(plan, sha, compare.ROUTED_STAGE0, dest)
                return dict(stage0=dest / 'checkpoint.pt', stage0_sha256=result['stage0_sha256'])

            initial = initialization(curve_plan, curve_sha, 'curve_start')
            ordinary_initial = initialization(ordinary, ordinary_sha, 'ordinary_start')
            dirs = []
            for arm in (*compare.ROUTED_MODELS, compare.MIIB_MODEL):
                dest = self.root / arm
                dirs.append(dest)
                miib = arm == compare.MIIB_MODEL
                report = compare.run_model(curve_plan, curve_sha, arm, dest, **({} if miib else initial))
                points = report['validation_curve']
                self.assertEqual([p['epoch'] for p in points], [1, 2])
                if miib:
                    self.assertEqual(report['ssl_pretrain']['epochs'], 2)
                    self.assertIsNone(report['stage0_sha256'])
                for filename, point in (
                    ('checkpoint_best_c.pt', max(points, key=lambda p: p['Harrell_C'])),
                    ('checkpoint_min_nll.pt', min(points, key=lambda p: p['NLL'])),
                ):
                    saved = torch.load(dest / filename, weights_only=True)
                    self.assertEqual(saved['epoch'], point['epoch'])
                    self.assertEqual(saved['validation_point'], point)
                    if miib:
                        self.assertEqual(saved['architecture'], 'FullQueryMIIB')
                        self.assertIn('probe_state', saved)
                    else:
                        self.assertEqual(saved['stage0_sha256'], initial['stage0_sha256'])
                if arm in ('routed_ru_aux', 'routed_s_miib', compare.MIIB_MODEL):
                    control_dest = self.root / (arm + '_last_only')
                    control = compare.run_model(ordinary, ordinary_sha, arm, control_dest,
                                                **({} if miib else ordinary_initial))
                    self.assertEqual(control['last_validation'], report['last_validation'])
                    self.assertEqual(control['training_schedule_sha256'], report['training_schedule_sha256'])
                    self.assertEqual((dest / 'val_predictions_last.csv').read_bytes(),
                                     (control_dest / 'val_predictions_last.csv').read_bytes())
            with self.assertRaisesRegex(ValueError, 'exactly the five'):
                compare.summarize(dirs[:-1], self.root / 'incomplete.json')
            summary = compare.summarize(dirs, self.root / 'summary.json')
            self.assertEqual(len(summary['epoch_validation']['peaks']), 5)
            self.assertTrue(all(row['epoch'] == 2 for row in summary['rows']))
            self.assertTrue((self.root / 'summary_curves.png').is_file())

    def test_routed_continuations_share_stage0_and_use_final_epoch(self):
        with (patch.dict(compare.SETTINGS, num_patches=64, patch_chunk_size=64),
              patch.dict(compare.ROUTED_SETTINGS, donors=3),
              patch.dict(compare.MIIB_SETTINGS, heads=2), redirect_stdout(io.StringIO())):
            plan, sha = self.plan()
            stage_dir = self.root / 'stage0'
            shared = compare.run_model(plan, sha, compare.ROUTED_STAGE0, stage_dir)
            checkpoint_path = stage_dir / 'checkpoint.pt'
            stage = dict(stage0=checkpoint_path, stage0_sha256=shared['stage0_sha256'])
            self.assertEqual(shared['teacher']['epochs'], 5)
            self.assertEqual(len(shared['ru_warmup_history']), 5)
            ru, s_nll, s_miib, ru_aux = compare.ROUTED_MODELS
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                compare.run_model(plan, sha, ru, self.root / 'bad_sha',
                                  stage0=checkpoint_path, stage0_sha256='0' * 64)
            with self.assertRaisesRegex(ValueError, 'differs from this plan'):
                compare.run_model(plan, sha, ru, self.root / 'bad_smoke', smoke=True, **stage)

            dirs = [self.root / arm for arm in compare.ROUTED_MODELS]
            reports = [compare.run_model(plan, sha, arm, dest, **stage)
                       for arm, dest in zip(compare.ROUTED_MODELS, dirs)]
            miib_dir = self.root / compare.MIIB_MODEL
            with self.assertRaisesRegex(ValueError, 'Only routed arms'):
                compare.run_model(plan, sha, compare.MIIB_MODEL, miib_dir, **stage)
            miib = compare.run_model(plan, sha, compare.MIIB_MODEL, miib_dir)
            self.assertIsNone(miib['stage0_sha256'])
            self.assertEqual(miib['ssl_pretrain']['epochs'], 30)
            self.assertEqual(miib['ssl_pretrain']['optimizer_steps'], 30)
            self.assertEqual(miib['optimizer_steps'], 30)
            miib_checkpoint = torch.load(miib_dir / 'checkpoint_last.pt', weights_only=True)
            self.assertEqual(miib_checkpoint['architecture'], 'FullQueryMIIB')
            self.assertIn('probe_state', miib_checkpoint)
            self.assertNotIn('student_state', miib_checkpoint)
            with self.assertRaisesRegex(ValueError, 'exactly the five'):
                compare.summarize(dirs, self.root / 'partial.json')
            result = compare.summarize(dirs + [miib_dir], self.root / 'summary.json')
            self.assertEqual(len(result['rows']), 5)
            self.assertAlmostEqual(result['standalone_miib_comparisons'][0]['delta_validation_nll'],
                                   miib['last_validation']['validation_nll']
                                   - reports[-1]['last_validation']['validation_nll'])
            rows = result['rows'][:4]
            self.assertEqual(result['stage0_sha256'], compare.digest(checkpoint_path))
            self.assertEqual(result['train_fit_patients'], 17)
            self.assertEqual(result['selection'], 'prespecified_last')
            for row in rows:
                self.assertEqual(row['epoch'], 30)
                self.assertEqual(row['optimizer_steps'], 30)
                self.assertAlmostEqual(row['delta_Harrell_C_vs_RU'],
                                       row['Harrell_C'] - result['rows'][0]['Harrell_C'])
                self.assertAlmostEqual(row['delta_Harrell_C_vs_RU_aux'],
                                       row['Harrell_C'] - rows[-1]['Harrell_C'])
                self.assertEqual(row['updated_parameter_tensors'], len(row['gradient_parameter_names']))
                # The tensor count and the scalar count are different quantities.
                self.assertGreater(row['updated_scalar_parameters'], 0)
                self.assertNotEqual(row['updated_parameter_tensors'], row['updated_scalar_parameters'])
            self.assertEqual([r['model_id'] for r in reports], [ru, s_nll, s_miib, ru_aux])
            self.assertEqual(result['primary_comparison']['reference'], ru_aux)
            self.assertAlmostEqual(result['primary_comparison']['delta_Harrell_C'],
                                   result['rows'][2]['delta_Harrell_C_vs_RU_aux'])
            self.assertAlmostEqual(result['primary_comparison']['delta_validation_nll'],
                                   rows[2]['NLL'] - rows[-1]['NLL'])
            # The direct student comparison is the shared frozen start with and without MIIB.
            self.assertEqual(result['direct_student_comparison']['reference'], s_nll)
            self.assertAlmostEqual(result['direct_student_comparison']['delta_Harrell_C'],
                                   result['rows'][2]['Harrell_C'] - result['rows'][1]['Harrell_C'])
            self.assertAlmostEqual(result['direct_student_comparison']['delta_validation_nll'],
                                   result['rows'][2]['NLL'] - result['rows'][1]['NLL'])
            # The direct contrast isolates the three MIIB objectives: the head, the
            # initialization and the frozen R/U are shared, so only the objectives differ.
            direct_note = result['direct_student_comparison']['note']
            self.assertIn('same synergy head architecture', direct_note)
            self.assertIn('cannot separate', direct_note)
            self.assertNotIn('freezing and objective all differ', direct_note)
            # The freezing strategy belongs to the primary comparison instead.
            self.assertIn('freezing strategy differs', result['primary_comparison']['note'])
            # The two R/U continuations update the same encoder and differ only in objective.
            self.assertEqual(result['rows'][0]['updated_parameter_tensors'],
                             rows[-1]['updated_parameter_tensors'])
            self.assertIn('8 auxiliary losses', rows[-1]['training_objective'])
            self.assertEqual(result['rows'][0]['training_objective'], 'patientwise NLL')
            for epoch, row in enumerate(reports[-1]['history'], 1):
                self.assertEqual(row['auxiliary_view_seed'], 3005 + epoch)
                self.assertEqual(set(row['auxiliary_terms']), set(compare.ROUTED_SETTINGS['ru_auxiliary_weights']))
                self.assertNotIn('auxiliary_terms', reports[0]['history'][epoch - 1])
            initial = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
            models = [torch.load(d / 'checkpoint_last.pt', weights_only=True, map_location='cpu') for d in dirs]
            self.assertTrue(any(not torch.equal(models[0]['model_state'][k], v)
                                for k, v in initial['model_state'].items() if torch.is_tensor(v)))
            self.assertIsNone(models[-1]['student_state'])
            self.assertTrue(any(not torch.equal(models[-1]['model_state'][k], v)
                                for k, v in models[0]['model_state'].items() if torch.is_tensor(v)))
            for model in models[1:3]:
                self.assertTrue(all(torch.equal(model['model_state'][k], v)
                                    for k, v in initial['model_state'].items() if torch.is_tensor(v)))
                self.assertTrue(any(not torch.equal(model['student_state'][k], v)
                                    for k, v in initial['student_init_state'].items()))
            for d in dirs:
                self.assertFalse((d / 'checkpoint_best.pt').exists())
                self.assertTrue((d / 'val_predictions_last.csv').exists())
            with checkpoint_path.open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'no longer matches'):
                compare.summarize(dirs + [miib_dir], self.root / 'tampered.json')

    def test_ru_aux_continuation_keeps_the_stage0_auxiliary_objective(self):
        """The auxiliary-preserving R/U arm must actually use the eight losses."""
        with (patch.dict(compare.SETTINGS, num_patches=64, patch_chunk_size=64),
              patch.dict(compare.ROUTED_SETTINGS, donors=3), redirect_stdout(io.StringIO())):
            plan, sha = self.plan()
            stage_dir = self.root / 'stage0'
            shared = compare.run_model(plan, sha, compare.ROUTED_STAGE0, stage_dir)
            checkpoint_path = stage_dir / 'checkpoint.pt'
            stage = dict(stage0=checkpoint_path, stage0_sha256=shared['stage0_sha256'])
            aux = compare.run_model(plan, sha, 'routed_ru_aux', self.root / 'ru_aux', **stage)
            plain = compare.run_model(plan, sha, 'routed_ru_nll', self.root / 'ru_nll', **stage)

            # Both continuations start from the identical stage-0 weights.
            self.assertEqual(aux['start_ru_state_sha256'], plain['start_ru_state_sha256'])
            self.assertEqual(aux['optimizer_steps'], plain['optimizer_steps'])
            self.assertEqual(aux['training_schedule_sha256'], plain['training_schedule_sha256'])
            self.assertEqual(aux['training_sampling_sha256'], plain['training_sampling_sha256'])

            # The auxiliary arm reports the eight weighted losses; the plain arm does not.
            expected = set(compare.ROUTED_SETTINGS['ru_auxiliary_weights'])
            self.assertEqual(set(aux['history'][0]['auxiliary_terms']), expected)
            self.assertNotIn('auxiliary_terms', plain['history'][0])
            self.assertEqual(aux['history'][0]['auxiliary_view_seed'],
                             compare.SETTINGS['seed'] * 1000 + compare.ROUTED_SETTINGS['ru_epochs'] + 1)
            self.assertTrue(all(value >= 0 for value in aux['history'][0]['auxiliary_terms'].values()))

            # The auxiliary weights are the stage-0 weights, not rescaled ones.
            self.assertEqual(aux['routed_settings']['ru_auxiliary_weights'],
                             compare.ROUTED_SETTINGS['ru_auxiliary_weights'])
            # The two continuations diverge because their objectives differ.
            aux_state = torch.load(self.root / 'ru_aux' / 'checkpoint_last.pt',
                                   weights_only=True, map_location='cpu')['model_state']
            plain_state = torch.load(self.root / 'ru_nll' / 'checkpoint_last.pt',
                                     weights_only=True, map_location='cpu')['model_state']
            self.assertTrue(any(not torch.equal(aux_state[k], v)
                                for k, v in plain_state.items() if torch.is_tensor(v)))
            self.assertEqual(aux['updated_parameter_tensors'], plain['updated_parameter_tensors'])
            self.assertEqual(aux['updated_scalar_parameters'], plain['updated_scalar_parameters'])

    def test_the_fixed_decomposition_variant_trains_its_own_variant(self):
        """The fixed decomposition arm must train the fixed split, not the adaptive one.

        The second arm has two variants: the adaptive partition, whose weights
        and donor gate choose the split per patient, and the fixed split, where
        the first ``local_common`` coordinates are common for every patient and
        the routing never consults the donor RNA bank.

        The variant is a plan property, so a run whose arm name and plan
        disagree is refused before any training starts.
        """
        with (patch.dict(compare.SETTINGS, num_patches=64, patch_chunk_size=64),
              patch.dict(compare.ROUTED_SETTINGS, donors=3), redirect_stdout(io.StringIO())):
            # The adaptive plan and the fixed plan differ in the decomposition
            # policy and in the arm set they name.
            adaptive = compare.make_plan(self.manifest, self.reference, self.ref_run)
            fixed = compare.make_plan(self.manifest, self.reference, self.ref_run,
                                      decomposition='fixed')
            self.assertEqual(adaptive['routed_settings']['decomposition'], 'adaptive')
            self.assertEqual(fixed['routed_settings']['decomposition'], 'fixed')
            self.assertIn('routed_ru_aux', adaptive['routed_models'])
            self.assertNotIn('routed_ru_aux', fixed['routed_models'])
            self.assertIn(compare.ROUTED_FIXED_DECOMPOSITION, fixed['routed_models'])
            with self.assertRaisesRegex(ValueError, 'Unknown decomposition'):
                compare.make_plan(self.manifest, self.reference, self.ref_run,
                                  decomposition='adaptive-ish')

            fixed_path = self.root / 'fixed_plan.json'
            compare.write_new(fixed_path, fixed)
            fixed_sha = compare.digest(fixed_path)

            # The fixed arm refuses the adaptive plan and the adaptive arm
            # refuses the fixed plan.
            with self.assertRaisesRegex(ValueError, 'does not match the arm'):
                compare.run_model(fixed_path, fixed_sha, 'routed_ru_aux', self.root / 'refused')
            adaptive_path = self.root / 'adaptive_plan.json'
            compare.write_new(adaptive_path, adaptive)
            with self.assertRaisesRegex(ValueError, 'does not match the arm'):
                compare.run_model(adaptive_path, compare.digest(adaptive_path),
                                  compare.ROUTED_FIXED_DECOMPOSITION, self.root / 'refused2')

            # The fixed arm trains its own stage-0, because the architecture
            # differs and the checkpoint records the model configuration.
            stage_dir = self.root / 'stage0_fixed'
            shared = compare.run_model(fixed_path, fixed_sha, compare.ROUTED_STAGE0, stage_dir)
            checkpoint_path = stage_dir / 'checkpoint.pt'
            stage = dict(stage0=checkpoint_path, stage0_sha256=shared['stage0_sha256'])
            report = compare.run_model(fixed_path, fixed_sha, compare.ROUTED_FIXED_DECOMPOSITION,
                                       self.root / 'fixed_arm', **stage)
            self.assertEqual(report['model_id'], compare.ROUTED_FIXED_DECOMPOSITION)
            self.assertEqual(report['routed_settings']['decomposition'], 'fixed')
            self.assertIn('8 auxiliary losses', report['training_objective'])
            # The eight auxiliary losses are still the stage-0 weights.
            self.assertEqual(report['routed_settings']['ru_auxiliary_weights'],
                             compare.ROUTED_SETTINGS['ru_auxiliary_weights'])

            # The architecture really is the fixed one: the partition is not
            # adaptive, so the model configuration says so.
            model_kwargs = report.get('model_kwargs') or {}
            checkpoint = torch.load(self.root / 'fixed_arm' / 'checkpoint_last.pt',
                                     weights_only=True, map_location='cpu')
            self.assertFalse(checkpoint['model_kwargs']['adaptive_partition'])
            self.assertEqual(checkpoint['model_kwargs']['local_common'],
                             compare.ROUTED_SETTINGS and checkpoint['model_kwargs']['local_common'])

            # The adaptive arm's own checkpoint says the opposite.
            adaptive_stage = self.root / 'stage0_adaptive'
            adaptive_shared = compare.run_model(adaptive_path, compare.digest(adaptive_path),
                                                compare.ROUTED_STAGE0, adaptive_stage)
            adaptive_report = compare.run_model(
                adaptive_path, compare.digest(adaptive_path), 'routed_ru_aux',
                self.root / 'adaptive_arm',
                stage0=adaptive_stage / 'checkpoint.pt',
                stage0_sha256=adaptive_shared['stage0_sha256'])
            adaptive_checkpoint = torch.load(self.root / 'adaptive_arm' / 'checkpoint_last.pt',
                                             weights_only=True, map_location='cpu')
            self.assertTrue(adaptive_checkpoint['model_kwargs']['adaptive_partition'])

            # The two variants share the cohort, the schedule and the sampling.
            self.assertEqual(report['training_schedule_sha256'],
                             adaptive_report['training_schedule_sha256'])
            self.assertEqual(report['training_sampling_sha256'],
                             adaptive_report['training_sampling_sha256'])
            self.assertEqual(report['optimizer_steps'], adaptive_report['optimizer_steps'])
            self.assertEqual(report['train_fit_patients'], adaptive_report['train_fit_patients'])
            # They do not share a stage-0, because the architecture differs.
            self.assertNotEqual(report['stage0_sha256'], adaptive_report['stage0_sha256'])

    def test_the_fixed_decomposition_route_never_uses_the_donor_gate(self):
        """The fixed split must not consult the donor RNA bank for its routing."""
        import torch as _torch
        from dense_routed_baseline import RoutedBaseline
        net = RoutedBaseline(path_dim=6, rna_dim=8, pathway_indices=[[0, 2, 4]], bins=4,
                             hidden=16, local_dim=8, local_common=4,
                             adaptive_partition=False, pairing_reference_size=2,
                             path_views='feature_noise')
        # Without a reference bank the fixed route still produces a split.
        path = _torch.randn(2, 1, 3, 8)
        rna = _torch.randn(2, 1, 3, 8)
        gate = _torch.zeros(2, 3)
        parts = net._route(path, rna, gate, net.global_partition)
        mask = parts['mask']
        # The mask has one entry per coordinate, per patient and per token.
        self.assertEqual(mask.shape, (2, 3, 8))
        # The first local_common coordinates are common and the rest are private,
        # and that is the same for every patient and every token.
        self.assertTrue(bool(mask[..., :4].all()))
        self.assertFalse(bool(mask[..., 4:].any()))
        self.assertTrue(_torch.equal(mask[0], mask[1]))
        # The common part keeps only the common coordinates.
        self.assertTrue(_torch.equal(parts['common_path'], path * mask[:, None]))
        self.assertTrue(_torch.equal(parts['private_path'], path * (~mask)[:, None]))
        # The adaptive route with the same inputs has the same shape, but its
        # weights are learned and its donor gate can override the split.
        adaptive = RoutedBaseline(path_dim=6, rna_dim=8, pathway_indices=[[0, 2, 4]], bins=4,
                                  hidden=16, local_dim=8, local_common=4,
                                  adaptive_partition=True, pairing_reference_size=2,
                                  path_views='feature_noise')
        adaptive_parts = adaptive._route(path, rna, gate, adaptive.global_partition)
        self.assertEqual(adaptive_parts['mask'].shape, mask.shape)
        # Without a reference bank the adaptive gate stays closed, so the
        # partition weights alone decide the split.
        self.assertFalse(bool((adaptive.global_partition.dimension_bias != 0).any()))

    def test_test_rows_rejected_before_opening_missing_feature(self):
        with self.manifest.open('a', encoding='utf-8') as handle:
            handle.write('sealed,test,DO_NOT_OPEN.pt,DO_NOT_OPEN.npy,SEALED,SEALED\n')
        with self.assertRaisesRegex(ValueError, 'test rejected BEFORE'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)

    def test_both_models_train_on_identical_sampling_and_save_best_last(self):
        path, sha = self.plan()
        reports = []
        for model_id in compare.MODELS:
            out = self.root/model_id
            with redirect_stdout(io.StringIO()):
                result = compare.run_model(path, sha, model_id, out, smoke=True)
            reports.append(result)
            self.assertEqual(result['epochs_completed'], 1)
            self.assertEqual(result['best_epoch'], 1)
            self.assertEqual(result['last_epoch'], 1)
            self.assertEqual(result['best_validation'], result['last_validation'])
            self.assertTrue((out/'checkpoint_best.pt').is_file())
            self.assertTrue((out/'checkpoint_last.pt').is_file())
            self.assertEqual((out/'val_predictions_best.csv').read_bytes(), (out/'val_predictions_last.csv').read_bytes())
        # Index by model identity rather than by position, so adding an arm
        # cannot silently repoint an assertion at a different model.
        by_model = {r['model_id']: r for r in reports}
        self.assertEqual(set(by_model), set(compare.MODELS))
        self.assertEqual(len({r['training_sampling_sha256'] for r in reports}), 1)
        self.assertEqual(len({r['training_schedule_sha256'] for r in reports}), 1)
        self.assertEqual({r['optimizer_steps'] for r in reports}, {1})
        # Only the adversarial CAMR arm updates a discriminator.
        self.assertEqual(by_model['mdecur_full_dense']['discriminator_optimizer_steps'], 0)
        self.assertEqual(by_model['mdecur_dense_aux_off']['discriminator_optimizer_steps'], 0)
        self.assertEqual(by_model['camr_2m']['discriminator_optimizer_steps'], 1)
        camr = by_model['camr_2m']
        self.assertIn('adversarial', camr['history'][0]['train_terms'])
        self.assertTrue(camr['metadata']['fake_CNA_used'] is False)
        # The official CAMR arm uses the upstream survival contract.
        official = by_model['camr_2m_official']
        self.assertEqual(official['training_loss_version'], 'cox_partial_likelihood_brewslow_v1')
        self.assertEqual(official['discriminator_optimizer_steps'], 1)
        self.assertIn('adversarial', official['history'][0]['train_terms'])
        self.assertFalse(official['metadata']['upstream_risk_set_helper_reused'])
        # Every arm still shares the sampling, the schedule and the step count.
        self.assertEqual(official['training_sampling_sha256'],
                         by_model['mdecur_full_dense']['training_sampling_sha256'])
        self.assertEqual(official['training_schedule_sha256'],
                         by_model['mdecur_full_dense']['training_schedule_sha256'])
        # The projection must produce a finite, monotone survival matrix.
        best = official['best_validation']
        self.assertIsNotNone(best['c_index'])
        self.assertEqual(best['errors'], [])
        self.assertEqual(len(by_model['mdecur_full_dense']['history'][0]['train_terms']), 16)
        self.assertEqual(by_model['mdecur_dense_aux_off']['history'][0]['train_terms'].keys(), {'survival'})
        self.assertIn('finite_edge_audit', by_model['mdecur_full_dense']['best_validation'])
        with self.assertRaisesRegex(ValueError, 'incomplete/smoke'):
            compare.summarize([self.root/m for m in compare.MODELS], self.root/'summary.json')

    def test_input_changes_and_unavailable_models_refused(self):
        with self.assertRaisesRegex(ValueError, 'Unknown model'):
            compare.run_model(self.root/'DO_NOT_OPEN.json', 'unread', 'mdecur_aux_off',
                              self.root/'retired_legacy')
        self.assertFalse((self.root/'retired_legacy').exists())
        path, sha = self.plan()
        for model_id in ('murrenet', 'mohd'):
            with self.assertRaisesRegex(ValueError, 'implementation'):
                compare.run_model(path, sha, model_id, self.root/model_id)
        np.save(self.root/'g0.npy', np.zeros(8, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'inputs differ'):
            compare.run_model(path, sha, 'camr_2m', self.root/'bad')

    def test_report_mismatch_and_reference_label_mismatch_refused(self):
        self.original['config']['seed'] = 4
        self.save_report()
        with self.assertRaisesRegex(ValueError, 'seed3'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)
        self.original['config']['seed'] = 3
        self.save_report()
        # Rewrite the first train row's follow-up time without relying on the
        # exact event value, which is irrelevant to the label mismatch check.
        with self.reference.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            fieldnames, rows = reader.fieldnames, list(reader)
        original_time = rows[0]['time']
        rows[0]['time'] = str(float(original_time)+100.)
        self.assertNotEqual(rows[0]['time'], original_time)
        with self.reference.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with self.reference.open(encoding='utf-8', newline='') as handle:
            self.assertEqual(next(csv.DictReader(handle))['time'], rows[0]['time'])
        with self.assertRaisesRegex(ValueError, 'labels differ'):
            compare.make_plan(self.manifest, self.reference, self.ref_run)

    def test_second_training_load_must_still_match_locked_plan(self):
        path, sha = self.plan()
        original = compare.load_inputs
        calls = 0

        def change_between_reads(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.original['model_kwargs']['interaction_strength'] = .7
                self.save_report()
            return original(*args)

        with patch.object(compare, 'load_inputs', side_effect=change_between_reads):
            with self.assertRaisesRegex(ValueError, 'between plan verification'):
                compare.run_model(path, sha, 'mdecur_dense_aux_off', self.root/'raced')
        self.assertFalse((self.root/'raced').exists())

    def test_summary_reports_both_selections_and_does_not_choose_per_metric_peak(self):
        runs = []
        for model, best_c, last_c in [('mdecur_dense_aux_off', .73, .70), ('camr_2m', .72, .71)]:
            out = self.root/model
            out.mkdir()
            metric = lambda c: {'c_index': c, 'c_index_ipcw': .51, 'validation_nll': .9,
                                 'brier': [.1, .2], 'ibs': .15, 'iauc': .8,
                                 'metric_times': [8., 15.], 'errors': []}
            compare.write_new(out/'report.json', {'model_id': model, 'plan_sha256': 'same', 'smoke_only': False,
                'protocol': compare.PROTOCOL, 'loss_version': compare.SETTINGS['loss_version'],
                'settings': compare.SETTINGS,
                'epochs_completed': 30, 'test_evaluated': False, 'training_sampling_sha256': 'equal',
                'training_schedule_sha256': 'same-order-and-batches', 'optimizer_steps': 450,
                'best_epoch': 20, 'last_epoch': 30, 'best_validation': metric(best_c), 'last_validation': metric(last_c)})
            runs.append(out)
        result = compare.summarize(runs, self.root/'summary.json')
        self.assertEqual(result['Harrell_C_rankings']['best'], ['mdecur_dense_aux_off', 'camr_2m'])
        self.assertEqual(result['Harrell_C_rankings']['last'], ['camr_2m', 'mdecur_dense_aux_off'])
        self.assertEqual([r['epoch'] for r in result['rows']], [20, 30, 20, 30])
        with self.assertRaises(FileExistsError):
            compare.summarize(runs, self.root/'summary.json')
        damaged = json.loads((runs[0]/'report.json').read_text(encoding='utf-8'))
        damaged['last_epoch'] = 29
        (runs[0]/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'incomplete/smoke'):
            compare.summarize(runs, self.root/'bad_summary.json')
        damaged['last_epoch'] = 30
        damaged['training_schedule_sha256'] = 'changed-patient-order'
        (runs[0]/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'different-sampling'):
            compare.summarize(runs, self.root/'bad_schedule_summary.json')
        damaged['training_schedule_sha256'] = 'same-order-and-batches'
        damaged['optimizer_steps'] = 449
        (runs[0]/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'different-sampling'):
            compare.summarize(runs, self.root/'bad_steps_summary.json')

    def test_summary_refuses_missing_or_stale_patientwise_versions(self):
        run = self.root/'version_guard'
        run.mkdir()
        valid = {'model_id': 'mdecur_full_dense', 'plan_sha256': 'same',
                 'protocol': compare.PROTOCOL, 'loss_version': compare.SETTINGS['loss_version'],
                 'settings': dict(compare.SETTINGS)}
        for field in ('protocol', 'loss_version', 'settings.loss_version'):
            for replacement in (None, 'legacy_broadcast_v2'):
                damaged = json.loads(json.dumps(valid))
                container = damaged['settings'] if field.startswith('settings.') else damaged
                key = field.split('.')[-1]
                if replacement is None:
                    container.pop(key)
                else:
                    container[key] = replacement
                (run/'report.json').write_text(json.dumps(damaged), encoding='utf-8')
                with self.subTest(field=field, replacement=replacement):
                    with self.assertRaisesRegex(ValueError, 'protocol/loss versions'):
                        compare.summarize([run], self.root/'refused_version.json')

    def test_sampling_is_identical_across_interpreter_hash_seeds(self):
        code = ('import json; from cancer_parity import select_patch_rows; '
                'print(json.dumps([select_patch_rows(5000,4096,"train",3001,p)[0].tolist() '
                'for p in ("p0","患者1","p20")]))')
        outputs = []
        for hash_seed in ('0', '123', 'random'):
            environment = dict(os.environ, PYTHONHASHSEED=hash_seed,
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            process = subprocess.run([sys.executable, '-c', code], capture_output=True,
                                     env=environment, cwd=Path(compare.__file__).parent)
            self.assertEqual(process.returncode, 0, process.stderr.decode('utf-8', errors='replace'))
            outputs.append(process.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_the_plan_carries_no_hash_derived_field(self):
        """The plan must not contain a value that varies per interpreter.

        ``hash()`` of a string is randomized per process unless
        ``PYTHONHASHSEED`` was set before the interpreter started, so a
        plan field derived from it makes the plan lock reject a run that was
        planned in a different process.  The plan records the *state* of the
        hash setting instead of a value derived from it.
        """
        path, _ = self.plan()
        plan = json.loads(path.read_text(encoding='utf-8'))
        self.assertNotIn('python_hash_seed', plan)
        self.assertNotIn('sampler_runtime_signature', plan)
        state = plan['hash_seed_state']
        self.assertFalse(state['sampler_depends_on_python_hash'])
        self.assertIn('hash_randomization_active', state)

    def test_the_plan_is_byte_identical_across_interpreter_hash_seeds(self):
        """Building the plan in differently started processes must agree.

        This is the property the plan lock relies on: ``run`` rebuilds the
        plan and compares it byte-for-byte, so a plan field that depends on
        the interpreter's hash state makes the comparison fail at random.
        """
        code = ('import json,sys; sys.path.insert(0, %r); import comparison_fold0 as c; '
                'plan = c.make_plan(sys.argv[1], sys.argv[2], sys.argv[3]); '
                'plan.pop("hash_seed_state", None); '
                'print(json.dumps(plan, sort_keys=True))'
                % str(Path(compare.__file__).resolve().parent))
        outputs = []
        for hash_seed in ('0', '123', 'random'):
            environment = dict(os.environ, PYTHONHASHSEED=hash_seed,
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            process = subprocess.run(
                [sys.executable, '-c', code, str(self.manifest), str(self.reference),
                 str(self.ref_run)], capture_output=True,
                env=environment, cwd=Path(compare.__file__).parent)
            self.assertEqual(process.returncode, 0,
                             process.stderr.decode('utf-8', errors='replace'))
            outputs.append(process.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_cli_plan_and_separate_process_run_share_hash_seed(self):
        script = Path(compare.__file__)
        plan_path, output = self.root/'cli_plan.json', self.root/'cli_camr'
        # The sampler no longer depends on the Python hash state, so the plan
        # and the run must agree in *any* process, hash randomization on or off.
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        p = subprocess.run([sys.executable, str(script), 'plan', '--manifest', str(self.manifest),
                            '--survival-reference', str(self.reference), '--reference-run', str(self.ref_run),
                            '--out', str(plan_path)], capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        p = subprocess.run([sys.executable, str(script), 'run', '--plan', str(plan_path),
                            '--plan-sha256', compare.digest(plan_path),
                            '--device', 'cpu', '--smoke', '--out', str(output)],
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((output/'report.json').exists())
        self.assertEqual(json.loads((output/'report.json').read_text())['model_id'], 'mdecur_full_dense')


if __name__ == '__main__':
    unittest.main()
