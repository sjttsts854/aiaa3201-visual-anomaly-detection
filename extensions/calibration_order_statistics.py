"""Analytic finite-calibration note with a fixed, CPU-only Uniform toy check.

This reads no project scores/images and changes no experiment or decision rule.
The toy is not a VisA experiment and does not establish a cause of project FPR.
"""
from fractions import Fraction
import hashlib
import inspect
from pathlib import Path
import platform
import numpy as np
from protocol import ROOT, write_json

N_CALIBRATION = 20
TOY_CALIBRATION_SETS = 20_000
TOY_SEED = 3201


def estimate(values, exact):
    observed = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    se = sd / np.sqrt(len(values))
    return {'mean_false_alarm_probability': observed, 'mean_percent': 100 * observed,
            'monte_carlo_standard_error': float(se), 'sample_standard_deviation': sd,
            'analytic_expectation': float(exact), 'analytic_exact_fraction': str(exact),
            'difference_in_monte_carlo_standard_errors': (observed - float(exact)) / float(se)}


def calculate():
    n = N_CALIBRATION
    q = Fraction(95, 100)
    virtual = (n - 1) * q
    floor = virtual.numerator // virtual.denominator
    weight = virtual - floor
    lower_rank, upper_rank = floor + 1, floor + 2
    expected_threshold = (1 - weight) * Fraction(lower_rank, n + 1) + weight * Fraction(upper_rank, n + 1)
    uniform_false_alarm = 1 - expected_threshold
    maximum_false_alarm = Fraction(1, n + 1)
    upper_bound = Fraction(2, n + 1)
    assert (virtual, lower_rank, upper_rank, weight) == (Fraction(361, 20), 19, 20, Fraction(1, 20))
    assert expected_threshold == Fraction(127, 140) and uniform_false_alarm == Fraction(13, 140)
    method = inspect.signature(np.percentile).parameters['method'].default
    if method != 'linear':
        raise RuntimeError('This note assumes the documented NumPy linear percentile default')

    rng = np.random.default_rng(TOY_SEED)
    samples = rng.uniform(0., 1., size=(TOY_CALIBRATION_SETS, n))
    ordered = np.sort(samples, axis=1)
    thresholds = np.percentile(samples, 95, axis=1)
    formula = float(1 - weight) * ordered[:, lower_rank - 1] + float(weight) * ordered[:, upper_rank - 1]
    np.testing.assert_allclose(thresholds, formula, rtol=0, atol=2e-15)
    conditional_fpr = 1 - thresholds  # known Uniform CDF; no simulated test-label noise
    maximum_fpr = 1 - ordered[:, -1]
    assert np.all(conditional_fpr >= maximum_fpr - 2e-15)
    assert np.all(conditional_fpr <= 1 - ordered[:, -2] + 2e-15)
    return {
        'kind': 'analytic finite-sample derivation and fixed Uniform toy sanity check',
        'is_project_or_visa_experiment': False, 'project_results_read': False, 'project_settings_changed': False,
        'n_calibration': n, 'percentile': 95, 'decision': 'NG iff new normal score > threshold',
        'numpy_default_method_verified': method,
        'index_identity': {'zero_based_virtual_index': float(virtual), 'exact_index': str(virtual),
            'lower_one_based_order_statistic': lower_rank, 'upper_one_based_order_statistic': upper_rank,
            'lower_weight': str(1 - weight), 'upper_weight': str(weight),
            'threshold': '(19/20) X_(19) + (1/20) X_(20)'},
        'uniform_analytic': {
            'assumptions': '20 IID Uniform[0,1] calibration scores and an independent Uniform[0,1] normal test score; fixed scoring function independent of calibration',
            'order_statistic_identity': 'E[X_(k)] = k/(n+1), from the Beta(k,n+1-k) order-statistic density',
            'expected_threshold_exact': str(expected_threshold),
            'expected_false_alarm_exact': str(uniform_false_alarm),
            'expected_false_alarm_probability': float(uniform_false_alarm),
            'expected_false_alarm_percent': 100 * float(uniform_false_alarm),
            'maximum_threshold_false_alarm_exact': str(maximum_false_alarm),
            'maximum_threshold_false_alarm_percent': 100 * float(maximum_false_alarm),
            'interpretation': 'Marginal expectation over randomly drawn calibration sets; not a bound conditional on a particular realized calibration set'},
        'general_continuous_cdf': {
            'assumptions': 'IID scores from the same continuous normal-score distribution, with scoring function independent of calibration',
            'marginal_false_alarm_bounds_exact': [str(maximum_false_alarm), str(upper_bound)],
            'marginal_false_alarm_bounds': [float(maximum_false_alarm), float(upper_bound)],
            'proof': 'X_(19) <= tau <= X_(20). Thus 1-F(X_(20)) <= P(Y>tau | calibration) <= 1-F(X_(19)). Averaging over calibration gives 1/21 <= E[1-F(tau)] <= 2/21 by the uniform rank/order-statistic identity.',
            'nonlinear_interpolation_warning': 'In general F(0.95 X_(19)+0.05 X_(20)) is not 0.95 F(X_(19))+0.05 F(X_(20)); therefore9.285714% is not a distribution-free exact value.',
            'fixed_calibration_warning': 'The numeric1/21 and2/21 bounds are marginal, not bounds on the conditional FPR for every individual calibration set.'},
        'toy_monte_carlo': {
            'seed_fixed_before_run': TOY_SEED, 'calibration_sets': TOY_CALIBRATION_SETS,
            'scores_per_set': n, 'distribution': 'IID Uniform[0,1]', 'bit_generator': type(rng.bit_generator).__name__,
            'estimator': 'Average known conditional false-alarm probability1-threshold; no project data or anomalies used',
            'linear_percentile': estimate(conditional_fpr, uniform_false_alarm),
            'maximum_threshold': estimate(maximum_fpr, maximum_false_alarm),
            'maximum_numpy_vs_order_formula_error': float(np.max(np.abs(thresholds - formula))),
            'all_samplewise_order_bounds_pass': True,
            'role': 'Sanity check only; the exact calculation is the proof and the simulation does not diagnose project failure causes'},
        'project_limitations': 'The prescribed first20 sorted normal training images are not established to be exchangeable with normal test images. This toy neither guarantees project FPR nor identifies the cause or magnitude of its observed excess. It only illustrates that nominal sample percentile95 does not itself ensure a5% marginal false-alarm rate with20 samples. No threshold, model, confidence rule, or report result is retuned.',
        'source': 'https://numpy.org/doc/2.0/reference/generated/numpy.quantile.html (linear/type7 interpolation); order-statistic expectations and bounds are derived above',
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == '__main__':
    result = calculate()
    target = ROOT / 'outputs/extensions_20261125/reliability/calibration_order_statistics.json'
    write_json(target, result)
    import json
    print(json.dumps({'output': str(target), 'analytic': result['uniform_analytic'],
                      'toy': result['toy_monte_carlo']}, indent=2))
