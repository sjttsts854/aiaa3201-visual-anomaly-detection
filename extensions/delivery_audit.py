"""Audit actual expanded deliverables without treating queued work as complete."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/extensions_20261125'


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def audit():
    checks = []
    def check(name, ok, detail):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})

    preserved = read(BASE / 'preserved_core_manifest.json', {}).get('files', {})
    modified = [name for name, expected in preserved.items()
                if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    check('original_files_preserved', bool(preserved) and not modified,
          {'verified_files': len(preserved), 'missing_or_modified': modified})

    analysis = read(BASE / 'analysis/expanded_analysis.json', {})
    rows = analysis.get('runs', [])
    from extensions.analyze_expanded import collect
    _, current_rows = collect()
    by_key = lambda values: {tuple(r[k] for k in ('scope', 'method', 'category', 'shot', 'seed')): r for r in values}
    check('analysis_matches_current_records', by_key(rows) == by_key(current_rows),
          {'summarized_runs': len(rows), 'current_runs': len(current_rows)})
    new = [r for r in rows if r['scope'] == 'expanded']
    expected = {
        'dino_multilayer': 36, 'dino_foreground': 36,
        'dino_multilayer_balanced25': 36, 'balanced_r10': 18, 'balanced_r50': 18,
        'balanced_fg25': 18, 'balanced_fg50': 18, 'balanced_fg100': 18,
        'coverage_global25': 18, 'anomalydino': 72, 'balanced_memory': 72,
        'template_ssim': 36, 'template_ecc_rgb': 36, 'template_ecc_ssim': 36,
        'normal_cae': 18, 'cutpaste_head': 36,
    }
    actual = dict(Counter(r['method'] for r in new))
    manifest = read(BASE / 'manifest.json', {})
    categories = tuple(manifest.get('required_categories', []))
    extra_categories = tuple(c for c in manifest.get('categories', {}) if c not in categories)
    expected_keys = set()
    for method in expected:
        selected = extra_categories if method in ('anomalydino', 'balanced_memory') else categories
        shots = ((1, 2, 4, 8) if method in ('anomalydino', 'balanced_memory') else
                 (0,) if method == 'normal_cae' else
                 (1,) if method == 'coverage_global25' else
                 (8,) if method.startswith('balanced_') else (1, 8))
        expected_keys.update((method, c, k, s) for c in selected for k in shots for s in (0, 1, 2))
    keys = [(r['method'], r['category'], r['shot'], r['seed']) for r in new]
    check('new_clean_inference_grid', actual == expected and len(keys) == len(set(keys)) and
          set(keys) == expected_keys and len(categories) == len(extra_categories) == 6,
          {'expected': expected, 'observed': actual,
           'missing_keys': sorted(expected_keys - set(keys)), 'extra_keys': sorted(set(keys) - expected_keys)})
    core_keys = {(m, c, k, s) for m in ('template', 'anomalydino', 'random_memory', 'coverage_memory', 'balanced_memory')
                 for c in categories for k in (1, 2, 4, 8) for s in (0, 1, 2)}
    observed_core = [(r['method'], r['category'], r['shot'], r['seed']) for r in rows if r['scope'] == 'core']
    check('original_complete_protocol', len(observed_core) == len(set(observed_core)) == 360 and
          set(observed_core) == core_keys, {'expected': 360, 'observed': len(observed_core)})
    check('all_clean_native_pixel_auroc', len(rows) == 882 and
          all(r.get('native_pixel_complete') for r in rows),
          {'expected': 882, 'observed': sum(bool(r.get('native_pixel_complete')) for r in rows)})
    check('new_clean_native_ap_aupro', len(new) == 522 and
          all(r.get('native_optional_complete') for r in new),
          {'expected': 522, 'observed': sum(bool(r.get('native_optional_complete')) for r in new)})
    checkpoint_inventory, checkpoint_errors = [], []
    fitted_rows = [r for r in new if r['method'] in ('normal_cae', 'cutpaste_head')]
    for row in fitted_rows:
        directory = Path(row['directory']) / 'checkpoint'
        names = (('cae.pt', 'cae.json') if row['method'] == 'normal_cae' else
                 ('synthetic_head.npz', 'synthetic_head.json', 'synthetic_logits.json'))
        try:
            hashes = {name: sha(directory / name) for name in names}
            if row['method'] == 'normal_cae':
                import torch
                weights = torch.load(directory / 'cae.pt', map_location='cpu', weights_only=True)
                if not weights or not all(torch.isfinite(v).all() for v in weights.values()):
                    raise ValueError('Invalid CAE weights')
                metadata = read(directory / 'cae.json')
                if metadata['configuration']['epochs'] != 15 or len(metadata['resources']['training_loss_by_epoch']) != 15:
                    raise ValueError('Incomplete fixed-epoch training')
            else:
                import numpy as np
                with np.load(directory / 'synthetic_head.npz', allow_pickle=False) as weights:
                    if not weights.files or not all(np.isfinite(weights[k]).all() for k in weights.files):
                        raise ValueError('Invalid synthetic-head weights')
                binding = read(directory / 'synthetic_logits.json')
                if binding['classifier_weights_sha256'] != hashes['synthetic_head.npz'] or binding['training_metadata_sha256'] != hashes['synthetic_head.json']:
                    raise ValueError('Synthetic checkpoint binding mismatch')
            checkpoint_inventory.append({'directory': str(directory.relative_to(ROOT)), 'sha256': hashes})
        except Exception as exc:
            checkpoint_errors.append({'directory': str(directory), 'reason': str(exc)})
    check('all_trained_checkpoints', len(checkpoint_inventory) == 54 and not checkpoint_errors,
          {'expected': 54, 'verified': len(checkpoint_inventory), 'errors': checkpoint_errors})
    legacy_optional = [r for r in rows if r['scope'] == 'core' and
                       (r['method'] in ('anomalydino', 'balanced_memory') or
                        (r['method'] == 'template' and r['shot'] == 8))]
    check('legacy_optional_metrics', len(legacy_optional) == 162 and
          all(r.get('native_optional_complete') for r in legacy_optional),
          {'expected': 162, 'observed': sum(bool(r.get('native_optional_complete')) for r in legacy_optional)})
    robust = read(BASE / 'runs_robustness/summary.json', {})
    check('robustness_native_metrics', robust.get('complete') and robust.get('expected_configurations') == 228,
          {k: robust.get(k) for k in ('complete', 'expected_configurations', 'missing_or_incomplete_count')})
    robust_audit = read(BASE / 'robustness_completion_audit.json', {})
    robust_counts = {'expected_configurations': 228, 'inference_complete': 228,
                     'native_complete': 228, 'clean_control_checks': 36}
    robust_bindings = {
        'summary_sha256': BASE / 'runs_robustness/summary.json',
        'protocol_sha256': BASE / 'robustness_experiment_plan.json',
        'audit_code_sha256': ROOT / 'extensions/audit_robustness.py',
    }
    check('robustness_independent_audit', robust_audit.get('complete') and
          all(robust_audit.get(k) == v for k, v in robust_counts.items()) and
          robust_audit.get('exact_configuration_set') and robust_audit.get('errors') == [] and
          all(p.is_file() and robust_audit.get(k) == sha(p) for k, p in robust_bindings.items()) and
          all(robust_audit.get(k, {}).get('exit_code') == 0 for k in
              ('inference_process_exit', 'native_queue_process_exit')),
          {k: robust_audit.get(k) for k in (*robust_counts, 'complete', 'errors',
              'inference_process_exit', 'native_queue_process_exit')})
    padding = read(BASE / 'robustness_padding_diagnostic/analysis.json', {})
    padding_sources = padding.get('sources', {})
    check('posthoc_padding_diagnostic', padding.get('complete') and
          padding.get('posthoc') and padding.get('formal_results_unchanged') and
          padding.get('source_configurations') == 36 and
          padding.get('derived_variant_configurations') == 72 and
          padding.get('clean_score_checks') == padding.get('rotation_score_checks') == 5760 and
          bool(padding_sources) and all((ROOT / n).is_file() and sha(ROOT / n) == v
                                       for n, v in padding_sources.items()) and
          padding.get('maximum_original_score_difference', float('inf')) <= 1e-12,
          {k: padding.get(k) for k in ('complete', 'posthoc', 'formal_results_unchanged',
              'source_configurations', 'derived_variant_configurations',
              'maximum_original_score_difference')})
    mechanism = read(BASE / 'template_mechanism/summary.json', {})
    mechanism_plan = read(BASE / 'template_mechanism/plan.json', {})
    mechanism_counts = {'expected_records': 216, 'unique_records': 216,
                        'clean_control_records': 72, 'perturbed_records': 144,
                        'failure_count': 0, 'exact_clean_parity_groups': 72,
                        'normal_test_images_unique': 360, 'normal_query_scores': 12960}
    check('template_false_alarm_mechanism', mechanism.get('complete') and
          all(mechanism.get(k) == v for k, v in mechanism_counts.items()) and
          all(mechanism.get(k) for k in ('source_checks_passed', 'input_checks_passed', 'threshold_checks_passed')) and
          mechanism.get('plan_sha256') == mechanism_plan.get('plan_sha256') and bool(mechanism.get('plan_sha256')),
          {k: mechanism.get(k) for k in (*mechanism_counts, 'complete', 'plan_sha256')})
    for name, filename in [('selective_prediction', 'reliability/summary.json'),
                           ('conformal_sensitivity', 'reliability/conformal/summary.json')]:
        result = read(BASE / filename, {})
        check(name, result.get('run_count') == 360, {'expected': 360, 'observed': result.get('run_count')})
    for name, filename, method_count in [('dino_isolated_timing', 'efficiency_expanded.json', 7),
                                        ('baseline_isolated_timing', 'benchmark_baselines.json', 6)]:
        result = read(BASE / filename, {})
        plan = result.get('plan', {})
        expected_methods = ({'anomalydino', 'balanced_r10', 'balanced_memory', 'balanced_r50',
                             'dino_multilayer', 'dino_foreground', 'dino_multilayer_balanced25'}
                            if method_count == 7 else
                            {'template', 'template_ssim', 'template_ecc_rgb', 'template_ecc_ssim', 'normal_cae', 'cutpaste_head'})
        protocol_ok = (plan.get('shots') == [8] and plan.get('seed') == 0 and plan.get('rounds') == 3
                       if method_count == 7 else
                       plan.get('reference_shot') == 8 and plan.get('reference_seed') == 0 and plan.get('measured_rounds') == 3)
        check(name, result.get('complete') and set(plan.get('categories', [])) == set(categories) and
              set(plan.get('methods', [])) == expected_methods and protocol_ok,
              {'complete': result.get('complete'), 'categories': plan.get('categories'),
               'methods': plan.get('methods')})

    dino_timing_audit = read(BASE / 'efficiency_completion_audit.json', {})
    baseline_timing_audit = read(BASE / 'benchmark_baselines_completion_audit.json', {})
    check('timing_score_and_exit_audits',
          dino_timing_audit.get('status') == baseline_timing_audit.get('status') == 'passed' and
          dino_timing_audit.get('process_exit_code') == baseline_timing_audit.get('execution_exit_code') == 0 and
          dino_timing_audit.get('formal_checksum_matches') == dino_timing_audit.get('formal_checksum_comparisons') == 42 and
          baseline_timing_audit.get('exact_formal_score_parity_groups') == baseline_timing_audit.get('exact_repeat_score_hash_groups') == 36 and
          baseline_timing_audit.get('per_method_cudnn_policies_verified') and
          baseline_timing_audit.get('fresh_feature_cache_hits') == 0 and
          dino_timing_audit.get('result_sha256') == sha(BASE / 'efficiency_expanded.json') and
          baseline_timing_audit.get('final_result_sha256') == sha(BASE / 'benchmark_baselines.json'),
          {'dino_formal_groups': dino_timing_audit.get('formal_checksum_matches'),
           'baseline_formal_groups': baseline_timing_audit.get('exact_formal_score_parity_groups'),
           'dino_actual_exit': dino_timing_audit.get('process_exit_code'),
           'baseline_actual_exit': baseline_timing_audit.get('execution_exit_code')})

    assets = read(ROOT / 'report_expanded/assets/asset_manifest.json', {})
    memory = read(BASE / 'memory_profiles/summary.json', {})
    memory_keys = [(r.get('method'), r.get('category')) for r in memory.get('runs', [])]
    memory_methods = {'anomalydino', 'balanced_r10', 'balanced_memory', 'balanced_r50',
                      'dino_multilayer', 'dino_foreground', 'dino_multilayer_balanced25'}
    check('isolated_process_memory', memory.get('complete') and len(memory_keys) == len(set(memory_keys)) == 42 and
          set(memory_keys) == {(m, c) for m in memory_methods for c in categories},
          {'expected': 42, 'observed': len(memory_keys), 'failures': memory.get('failures')})
    memory_audit = read(BASE / 'memory_profiles/completion_audit.json', {})
    check('memory_profile_independent_audit', memory_audit.get('status') == 'passed' and
          memory_audit.get('process_exit_code') == 0 and
          memory_audit.get('run_count') == memory_audit.get('unique_worker_pids') == 42 and
          memory_audit.get('formal_calibration_checksum_matches') == memory_audit.get('formal_calibration_checksum_comparisons') == 42 and
          all(memory_audit.get(k) for k in ('all_worker_status_complete', 'all_plan_bindings_valid',
              'all_source_hashes_unchanged', 'all_cache_hits_zero_and_misses84',
              'all_bank_selections_match_quiet_timing')) and
          memory_audit.get('plan_sha256') == memory.get('plan_sha256') and
          memory_audit.get('summary_sha256') == sha(BASE / 'memory_profiles/summary.json'),
          {'actual_exit': memory_audit.get('process_exit_code'),
           'unique_worker_pids': memory_audit.get('unique_worker_pids'),
           'formal_parity_groups': memory_audit.get('formal_calibration_checksum_matches')})
    stale_assets = [name for name, value in assets.get('source_sha256', {}).items()
                    if not (ROOT / name).is_file() or sha(ROOT / name) != value]
    check('report_results_complete', bool(assets.get('source_sha256')) and
          not assets.get('missing_or_incomplete') and not stale_assets,
          {'missing_or_incomplete': assets.get('missing_or_incomplete', ['asset_manifest_missing']),
           'stale_sources': stale_assets})
    pdf = ROOT / 'report_expanded/main.pdf'
    if pdf.is_file():
        from pypdf import PdfReader
        reader = PdfReader(pdf)
        references = [i for i, page in enumerate(reader.pages)
                      if (page.extract_text() or '').strip().startswith('References')]
        # The manuscript deliberately starts its references on a separate page.
        body = references[0] if references else None
        check('report_page_limit', body is not None and 6 <= body <= 8,
              {'pdf_pages': len(reader.pages), 'body_pages': body,
               'reference_start_detection': 'page begins with References'})
        pending = [i + 1 for i, page in enumerate(reader.pages)
                   if 'PENDING' in (page.extract_text() or '') or '??' in (page.extract_text() or '')]
        final_build = read(ROOT / 'report_expanded/qa/final_build.json', {})
        stale_build = [name for name, value in final_build.get('source_sha256', {}).items()
                       if not (ROOT / name).is_file() or sha(ROOT / name) != value]
        check('report_final_build_review', not pending and final_build.get('pdf_sha256') == sha(pdf) and
              final_build.get('reviewed_all_pages') and bool(final_build.get('source_sha256')) and not stale_build,
              {'pages_with_placeholders': pending, 'stale_build_sources': stale_build,
               'reviewed_all_pages': final_build.get('reviewed_all_pages')})
    else:
        check('report_page_limit', False, {'reason': 'PDF missing'})
    package = read(BASE / 'demo/package_expanded.json', {})
    archive = ROOT / 'submission/anomaly_demo_expanded.zip'
    archive_sha = sha(archive) if archive.is_file() else None
    check('expanded_demo_package', package.get('configurations') == 114 and
          package.get('payload_sha256_check') == 'passed' and archive_sha is not None and
          archive_sha == package.get('sha256'),
          {'configurations': package.get('configurations'),
           'payload_sha256_check': package.get('payload_sha256_check'), 'archive_sha256': archive_sha})
    alias = ROOT / 'submission/expanded/anomaly_demo.zip'
    check('required_demo_filename', archive_sha is not None and alias.is_file() and sha(alias) == archive_sha,
          {'path': 'submission/expanded/anomaly_demo.zip'})
    unpacked = read(BASE / 'demo/unpacked_validation.json', {})
    unpacked_cases = unpacked.get('checked_cases', [])
    expected_demo_methods = {'anomalydino', 'balanced_memory', 'dino_multilayer',
                             'dino_foreground', 'dino_multilayer_balanced25',
                             'template_ssim', 'template_ecc_rgb', 'template_ecc_ssim',
                             'normal_cae', 'cutpaste_head'}
    evidence_dir = Path(unpacked.get('copied_evidence_directory', str(BASE / 'missing')))
    evidence_hashes = unpacked.get('evidence_files_sha256', {})
    check('fresh_unpacked_demo_inference', unpacked.get('complete') and
          archive_sha is not None and unpacked.get('archive_sha256') == archive_sha and
          unpacked.get('gpu_process_exit_code') == 0 and
          len(unpacked_cases) == unpacked.get('checked_case_count') == 10 and
          {r.get('method') for r in unpacked_cases} == expected_demo_methods and
          all(r.get('score_map_agreement') for r in unpacked_cases) and
          all(unpacked.get(k) for k in ('fresh_extraction', 'source_and_model_paths_within_extraction',
              'no_full_project_cache_reliance', 'network_disabled_in_child')) and
          bool(evidence_hashes) and all((evidence_dir / n).is_file() and sha(evidence_dir / n) == v
                                       for n, v in evidence_hashes.items()),
          {'complete': unpacked.get('complete'), 'archive_sha256': unpacked.get('archive_sha256'),
           'checked_case_count': len(unpacked_cases), 'copied_evidence_files': len(evidence_hashes)})
    result = {
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'locally_ready': all(c['passed'] for c in checks), 'checks': checks,
        'checkpoint_inventory': checkpoint_inventory,
        'external_limitations': [
            'Official AnomalyCLIP assets unavailable; CLIP and Direction D unevaluated.',
            'Public GitHub publication and abstract URL await explicit user approval.',
            'Group names and student IDs have not been supplied; no identity invented.',
            'Optional arXiv submission has not been performed.',
        ],
        'interpretation': 'Local readiness does not mean the public-submission requirements are fulfilled.',
    }
    target = BASE / 'delivery_audit.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = audit()
    print(json.dumps({'locally_ready': result['locally_ready'],
                      'checks': [{'name': c['name'], 'passed': c['passed']} for c in result['checks']]}))
    if args.require_complete and not result['locally_ready']:
        raise SystemExit(1)
