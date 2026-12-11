"""Eclipse mid-time estimation (four classical methods + batman) and O-C analysis.

Four lightweight methods are implemented directly here:

* ``hd``    — half-depth crossing time on either side of the eclipse.
* ``fold``  — best-fit symmetry point when folding ingress onto egress.
* ``cc``    — cross-correlation of each eclipse against a pooled spline model.
* ``gress`` — same idea as ``cc`` but fit separately to ingress and egress.

A fifth, more precise method (``batman``, full transit-model fitting) lives
in :mod:`EBP_sweep.batman_fit` and is invoked from :func:`compute_eclipse_times`
below alongside these four.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from lmfit import Minimizer, Parameters
from scipy.interpolate import interp1d, LSQUnivariateSpline
from scipy.stats import mode

from . import config
from .batman_fit import get_batman_eclipse_times
from .plotting import save_epoch_fits_pdf, plot_shape_variation, plot_method_comparison
from .utils import estimate_time_uncertainty, find_nearest, get_lc_noise_level, select_best_index


CLASSICAL_METHODS = ('hd', 'fold', 'cc', 'gress')
TIMING_METHODS = (*CLASSICAL_METHODS, 'batman')


def _float_array(values):
    """Convert numeric or masked light-curve columns to float arrays."""
    values = getattr(values, 'value', values)
    if np.ma.isMaskedArray(values):
        return np.ma.asarray(values, dtype=float).filled(np.nan)
    if hasattr(values, 'filled'):
        values = values.filled(np.nan)
    return np.asarray(values, dtype=float)


def prepare_eclipse_windows(eclipse_lc, P, eclipse_test_times):
    """Extract clean, chronological windows shared by the four classical methods.

    The window half-width and coverage cuts are unchanged: 0.1P for P >= 4 d,
    otherwise 0.2P, with at least two points and 10% of the full expected
    window count on each side. Cadence and coverage are measured after removing
    non-finite rows and duplicate observation times.
    """
    times, fluxes, fluxerrs = (_float_array(col) for col in
                               (eclipse_lc.time, eclipse_lc.flux, eclipse_lc.flux_err))
    if times.ndim != 1 or times.shape != fluxes.shape or times.shape != fluxerrs.shape:
        raise ValueError("Time, flux and flux error arrays must be aligned and one-dimensional.")

    good = np.isfinite(times) & np.isfinite(fluxes) & np.isfinite(fluxerrs)
    times, fluxes, fluxerrs = times[good], fluxes[good], fluxerrs[good]
    times, indices = np.unique(times, return_index=True)
    fluxes, fluxerrs = fluxes[indices], fluxerrs[indices]
    half_width = (0.1 if P >= 4 else 0.2) * P
    windows = []
    for T_pred in np.unique(_float_array(eclipse_test_times)):
        if not np.isfinite(T_pred):
            continue
        mask = abs(times - T_pred) <= half_width
        local_times, local_fluxes, local_fluxerrs = times[mask], fluxes[mask], fluxerrs[mask]
        n_left = np.sum(local_times < T_pred)
        n_right = np.sum(local_times > T_pred)
        if n_left < 2 or n_right < 2:
            continue
        cadence = mode(np.diff(local_times)).mode
        expected_npts = 2 * half_width / cadence
        ingress_coverage = n_left / expected_npts
        egress_coverage = n_right / expected_npts
        if ingress_coverage < 0.1 or egress_coverage < 0.1:
            continue
        windows.append(dict(T_pred=T_pred, times=local_times, fluxes=local_fluxes,
                            fluxerrs=local_fluxerrs, cadence=cadence,
                            expected_npts=expected_npts, ingress_coverage=ingress_coverage,
                            egress_coverage=egress_coverage))
    return windows


def _noise_level(fluxes):
    noise = get_lc_noise_level(fluxes)
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Invalid local flux noise estimate.")
    return noise


def _interpolate_window(window):
    times, fluxes = window['times'], window['fluxes']
    new_times = np.linspace(times[0], times[-1], 10000)
    return new_times, interp1d(times, fluxes)(new_times)


def _check_measurement(t0, t0_err):
    if t0_err is None or not np.isfinite(t0_err) or t0_err <= 0 or not np.isfinite(t0):
        raise ValueError("Invalid eclipse midpoint or timing uncertainty.")


def time_half_depth(window, noneclipse_flux):
    """Estimate one eclipse midpoint from its two half-depth crossings."""
    T_pred = window['T_pred']
    new_times, new_fluxes = _interpolate_window(window)
    half_depth = (noneclipse_flux + np.min(new_fluxes)) / 2
    crossings, errors = [], []
    noise = _noise_level(window['fluxes'])
    for mask in (new_times < T_pred, new_times > T_pred):
        times, fluxes = new_times[mask], new_fluxes[mask]
        if not np.min(fluxes) <= half_depth <= np.max(fluxes):
            raise ValueError("Half-depth crossing not observed on both sides.")
        _, crossing, _ = find_nearest(times, fluxes, half_depth)
        crossings.append(crossing)
        errors.append(estimate_time_uncertainty(times, fluxes,
                                                np.full_like(fluxes, noise), half_depth))
    t0 = np.mean(crossings)
    t0_err = 0.5 * np.sqrt(errors[0]**2 + errors[1]**2)
    return t0, t0_err, new_times, new_fluxes


def fold_residuals(params, time, flux, fluxerr_value):
    """Compare the reflected ingress and egress on their overlapping support."""
    delta_t = time - params['t0'].value
    mask_pos, mask_neg = delta_t >= 0, delta_t <= 0
    t_pos, t_neg = delta_t[mask_pos], -delta_t[mask_neg]
    f_pos, f_neg = flux[mask_pos], flux[mask_neg]
    if len(t_pos) < 2 or len(t_neg) < 2:
        raise ValueError("Insufficient data on either side of folding midpoint.")
    interp_neg = interp1d(t_neg, f_neg, bounds_error=False, fill_value='extrapolate')
    interp_pos = interp1d(t_pos, f_pos, bounds_error=False, fill_value='extrapolate')
    t_grid = np.linspace(0, min(t_neg.max(), t_pos.max()), 100)
    return (interp_pos(t_grid) - interp_neg(t_grid)) / fluxerr_value


def time_folding(window):
    """Estimate one eclipse midpoint from ingress/egress symmetry."""
    T_pred = window['T_pred']
    new_times, new_fluxes = _interpolate_window(window)
    shift_limit = 0.05
    t_min = max(T_pred - shift_limit, new_times[1])
    t_max = min(T_pred + shift_limit, new_times[-2])
    candidate_midpoints = np.linspace(t_min, t_max, 1000)
    best_error = np.inf
    best_midpoint = np.nan
    for t0 in candidate_midpoints:
        delta_t = new_times - t0
        mask_pos, mask_neg = delta_t >= 0, delta_t <= 0
        t_pos, t_neg = delta_t[mask_pos], -delta_t[mask_neg]
        if len(t_pos) < 2 or len(t_neg) < 2:
            continue
        interp_model = interp1d(t_neg, new_fluxes[mask_neg], bounds_error=False,
                                fill_value='extrapolate')
        error = np.mean((new_fluxes[mask_pos] - interp_model(t_pos))**2)
        if error < best_error:
            best_error, best_midpoint = error, t0

    if not np.isfinite(best_midpoint):
        raise ValueError("No valid folding midpoint.")
    params = Parameters()
    params.add('t0', value=best_midpoint, min=t_min, max=t_max)
    minner = Minimizer(fold_residuals, params,
                       fcn_args=(new_times, new_fluxes, _noise_level(window['fluxes'])),
                       nan_policy='omit')
    result = minner.minimize(method='leastsq')
    if not result.success:
        raise ValueError("Folding uncertainty fit failed.")
    return best_midpoint, result.params['t0'].stderr, new_times, new_fluxes


def prepare_cc_gress(windows):
    """Normalize each window and pool it on the midpoint-relative time axis.

    No full-eclipse or ingress/egress spline is fitted here: those are
    method-specific, so a Gress template failure cannot disable CC.
    """
    normalized = []
    for window in windows:
        times = window['times'] - window['T_pred']
        fluxes = window['fluxes']
        trend = np.interp(times, times[[0, -1]], fluxes[[0, -1]])
        if np.any(trend <= 0) or not np.all(np.isfinite(trend)):
            continue
        normalized.append(dict(window, relative_times=times, fluxes=fluxes / trend,
                               fluxerrs=window['fluxerrs'] / trend))
    if not normalized:
        raise ValueError("No windows available for pooled eclipse template.")
    times = np.concatenate([window['relative_times'] for window in normalized])
    fluxes = np.concatenate([window['fluxes'] for window in normalized])
    order = np.argsort(times)
    return normalized, times[order], fluxes[order]


def _fit_timing_spline(times, fluxes):
    """Fit the quadratic pooled spline, with knots supported by the data."""
    degree = 2
    # Exact duplicate phases have the same least-squares optimum if averaged
    # and weighted by sqrt(count); do not let them create repeated knots.
    times, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
    fluxes = np.bincount(inverse, weights=fluxes) / counts
    n_points = len(times)
    if n_points < 2 * degree + 3:
        raise ValueError(f"Insufficient spline data points ({n_points}).")
    n_knots = min(max(5, min(30, n_points // 10)), n_points // (degree + 1) - 1)
    knots = np.quantile(times, np.linspace(0, 1, n_knots + 2)[1:-1])
    return LSQUnivariateSpline(times, fluxes, t=knots, k=degree,
                               w=np.sqrt(counts), check_finite=True)


def _get_gress_splines(times, fluxes):
    """Build separate ingress and egress templates using the original depth levels."""
    minimum = np.argmin(fluxes)
    noneclipse_flux = 1.0  # each window was normalized to its local baseline
    half_depth = (noneclipse_flux + fluxes[minimum]) / 2
    outer_flux = half_depth + 0.8 * (noneclipse_flux - half_depth)
    inner_flux = half_depth - 0.8 * (noneclipse_flux - half_depth)
    splines = []
    for side in (slice(0, minimum), slice(minimum, None)):
        t, f = times[side], fluxes[side]
        if len(t) < 2 or np.min(f) > inner_flux or np.max(f) < outer_flux:
            raise ValueError("Ingress/egress template does not cover the required depth range.")
        outer, _, _ = find_nearest(t, f, outer_flux)
        inner, _, _ = find_nearest(t, f, inner_flux)
        start, end = sorted((outer, inner))
        splines.append(_fit_timing_spline(t[start:end+1], f[start:end+1]))
    return tuple(splines)


def get_t0_err_shift(local_times, local_fluxes, local_fluxerrs, T_pred, P, spline,
                     shift_limit, best_shift, ingress_shift, gress=False, center_offset=None):
    """Estimate shift uncertainty using the same fixed support as the grid search.

    ``center_offset`` allows the midpoint-relative template coordinates used
    by the refactored methods. The legacy positional arguments still work.
    """
    if center_offset is None:
        center_offset = ingress_shift if gress else (0.1 if P >= 4 else 0.2) * P
        relative_times = local_times - T_pred + center_offset
        mask = ((relative_times > relative_times[0] + shift_limit)
                & (relative_times < relative_times[-1] - shift_limit))
        relative_times = relative_times[mask]
        local_fluxes, local_fluxerrs = local_fluxes[mask], local_fluxerrs[mask]
    else:
        relative_times = local_times - T_pred + center_offset

    def shift_residuals(params):
        shift = params['shift'].value
        return (local_fluxes - spline(relative_times - shift)) / local_fluxerrs

    params = Parameters()
    params.add('shift', value=best_shift, min=-shift_limit, max=shift_limit)
    result = Minimizer(shift_residuals, params, nan_policy='omit').minimize(method='leastsq')
    if not result.success:
        raise ValueError("Shift uncertainty fit failed.")
    best_t0_err = result.params['shift'].stderr
    _check_measurement(best_shift, best_t0_err)
    return min(best_t0_err, shift_limit)


def _fit_template_shift(window, spline, P):
    """Find a shift without changing the data points used between trials."""
    lower, upper = spline.get_knots()[[0, -1]]
    # Preserve 0.15 d as the maximum shift. A narrow template (especially
    # ingress/egress) cannot support that shift without extrapolation.
    shift_limit = min(0.15, 0.25 * (upper - lower))
    times = window['relative_times']
    mask = (times >= lower + shift_limit) & (times <= upper - shift_limit)
    if np.sum(mask) < 3:
        raise ValueError("Insufficient data within template shift support.")
    local_times, local_fluxes = window['times'][mask], window['fluxes'][mask]
    relative_times = times[mask]
    noise = _noise_level(window['fluxes'])
    shifts = np.linspace(-shift_limit, shift_limit, 1000)
    chi2s = [np.sum(((local_fluxes - spline(relative_times - shift)) / noise)**2)
             for shift in shifts]
    best_shift = shifts[np.argmin(chi2s)]
    best_t0_err = get_t0_err_shift(local_times, local_fluxes, np.full_like(local_fluxes, noise),
                                  window['T_pred'], P, spline, shift_limit, best_shift, 0,
                                  center_offset=0)
    return best_shift, best_t0_err, local_times, spline(relative_times - best_shift)


def time_cross_correlation(window, P, spline):
    """Estimate an eclipse midpoint by shifting the full-eclipse spline."""
    shift, err, times, fluxes = _fit_template_shift(window, spline, P)
    return window['T_pred'] + shift, err, times, fluxes


def time_ingress_egress(window, P, splines):
    """Estimate separate shifts on ingress and egress and average them."""
    ingress = _fit_template_shift(window, splines[0], P)
    egress = _fit_template_shift(window, splines[1], P)
    t0 = window['T_pred'] + (ingress[0] + egress[0]) / 2
    err = np.sqrt(ingress[1]**2 + egress[1]**2) / 2
    # A NaN separator keeps the ingress and egress diagnostic lines distinct.
    times = np.concatenate([ingress[2], [np.nan], egress[2]])
    fluxes = np.concatenate([ingress[3], [np.nan], egress[3]])
    return t0, err, times, fluxes


def _save_classical_diagnostics(tic_id, P, epoch_fits, ecl_type, method):
    label = {'hd': 'half_depth', 'cc': 'CC'}.get(method, method)
    try:
        save_epoch_fits_pdf(tic_id, P, epoch_fits, ecl_type, label)
    except Exception as exc:
        print(f"\t [WARNING] {tic_id}, {ecl_type}, {method}: diagnostic PDF failed: {exc}")


def _run_classical_method(tic_id, P, ecl_type, method, windows, fit_epoch,
                          verbose=True, diagnostics=None):
    """Keep only complete successful (time, uncertainty) pairs from one method."""
    observed, errors, epoch_fits = [], [], []
    for window in windows:
        try:
            t0, t0_err, model_times, model_fluxes = fit_epoch(window)
            _check_measurement(t0, t0_err)
        except Exception as exc:
            if verbose:
                print(f"\t [WARNING] {tic_id}, {ecl_type}, {method} at {window['T_pred']:.6f}: {exc}")
            continue
        observed.append(float(t0))
        errors.append(float(t0_err))
        epoch_fits.append((window['times'], window['fluxes'], model_times, model_fluxes, t0, t0_err))
    if verbose:
        print(f"\t{method}: {len(observed)}/{len(windows)} {ecl_type} eclipse fits succeeded.")
    if epoch_fits:
        plot_args = (tic_id, P, epoch_fits, ecl_type, method)
        if diagnostics is None:
            _save_classical_diagnostics(*plot_args)
        else:
            diagnostics.append(plot_args)
    return observed, np.asarray(errors)


def get_eclipse_times(tic_id, phased_lc, eclipse_lc, P, pdgrm_results, ecl_type,
                       batman_Tpreds=None, methods=CLASSICAL_METHODS, verbose=True, diagnostics=None):
    """Estimate eclipse times independently with the requested classical methods.

    Shared preprocessing runs once per eclipse type. An unsuccessful epoch is
    omitted only from that method. A method-level failure omits its dictionary
    key entirely; unrequested methods are not returned. A successful method
    with no usable epochs returns empty arrays.
    """
    methods = [methods] if isinstance(methods, str) else methods
    if any(m not in CLASSICAL_METHODS for m in methods):
        raise ValueError(f"Classical methods must be chosen from {CLASSICAL_METHODS}.")
    if not methods:
        return {}, {}
    eclipse_test_times = pdgrm_results.transit_times if batman_Tpreds is None else batman_Tpreds
    windows = prepare_eclipse_windows(eclipse_lc, P, eclipse_test_times)
    observed, errors = {}, {}
    template = None
    if 'cc' in methods or 'gress' in methods:
        try:
            template = prepare_cc_gress(windows)
        except Exception as exc:
            print(f"\t [WARNING] {tic_id}, {ecl_type}: CC/Gress preprocessing failed: {exc}")

    for method in CLASSICAL_METHODS:
        if method not in methods:
            continue
        try:
            if method == 'hd':
                noneclipse_flux = np.nanmedian(_float_array(phased_lc.flux))
                fit_epoch = lambda window: time_half_depth(window, noneclipse_flux)
                method_windows = windows
            elif method == 'fold':
                fit_epoch = time_folding
                method_windows = windows
            else:
                if template is None:
                    continue
                method_windows, times, fluxes = template
                if method == 'cc':
                    spline = _fit_timing_spline(times, fluxes)
                    fit_epoch = lambda window: time_cross_correlation(window, P, spline)
                else:
                    splines = _get_gress_splines(times, fluxes)
                    fit_epoch = lambda window: time_ingress_egress(window, P, splines)
            observed[method], errors[method] = _run_classical_method(
                tic_id, P, ecl_type, method, method_windows, fit_epoch, verbose, diagnostics)
        except Exception as exc:
            print(f"\t [WARNING] {tic_id}, {ecl_type}: {method} method failed: {exc}")
    return observed, errors


def _refined_predictions(tls_predictions, batman_predictions, P):
    """Replace TLS predictions by successful BATMAN fits of the same epoch.

    Keep TLS predictions for missing fits; these are search centres only,
    never substitute measurements in BATMAN's timing results.
    """
    predictions = _float_array(tls_predictions)
    predictions = np.unique(predictions[np.isfinite(predictions)])
    refined = predictions.copy()
    for t0 in batman_predictions:
        if len(predictions):
            idx = np.argmin(abs(predictions - t0))
            if abs(predictions[idx] - t0) <= 0.15 * P:
                refined[idx] = t0
    return refined


def _run_batman_pair(kwargs_pri, kwargs_sec, epoch_width, verbose):
    """Run BATMAN independently on primary and secondary eclipse types."""
    results = []
    for args, ecl_type in ((kwargs_pri, 'pri'), (kwargs_sec, 'sec')):
        try:
            print(f"Fitting {ecl_type} eclipses with batman model...")
            result = get_batman_eclipse_times(*args, ecl_type, epoch_width)
            times, errs, _, shape, predictions = result
            if predictions is None or not len(times):
                raise ValueError("No usable BATMAN eclipse times.")
            if verbose:
                print(f"\tP_bat ({ecl_type}) = {shape['P']:.7f} days")
            results.append(result)
        except Exception as exc:
            print(f"\t [WARNING] {args[0]}, {ecl_type}: BATMAN failed: {exc}")
            results.append(None)
    return results


def compute_eclipse_times(tic_id, ecl_dict, epoch_width=0.2, methods=TIMING_METHODS,
                           return_global_eclipse_params=False, verbose=True,
                           disable_batman=False, disable_refinement=False):
    """Compute eclipse times with independent timing methods.

    TLS predictions from ``separate_eclipses`` are always the starting point.
    With ``disable_batman=True`` only the requested classical methods run.
    With ``disable_refinement=True`` BATMAN runs concurrently as a separate
    comparison method; the classical methods use the original TLS predictions. Otherwise valid
    BATMAN times refine the corresponding TLS predictions. Missing BATMAN
    epochs retain their TLS search centres, not substitute BATMAN timings.

    A method-level failure on either eclipse type discards that method from
    the paired output. Individual failures omit only the affected epochs.
    Return ``((obs_pri, obs_sec, err_pri, err_sec), methods_used)`` in canonical
    method order, or None if no timing method produced usable data. If
    ``return_global_eclipse_params`` is True, return BATMAN's two global shape
    dictionaries after its fits instead (None if unavailable).
    """
    methods = [methods] if isinstance(methods, str) else methods
    if any(m not in TIMING_METHODS for m in methods):
        raise ValueError(f"Methods must be chosen from {TIMING_METHODS}.")
    methods = [m for m in TIMING_METHODS if m in methods and not (m == 'batman' and disable_batman)]
    classical = [m for m in methods if m != 'batman']
    p = ecl_dict
    if p['P_primary'] < 4:
        epoch_width = 0.25
    kwargs_pri = (tic_id, p['phased'], p['lc_nonsecondary'], p['P_primary'], p['results_primary'])
    kwargs_sec = (tic_id, p['phased'], p['lc_nonprimary'], p['P_secondary'], p['results_secondary'])

    def _classical(args, ecl_type, predictions, diagnostics=None):
        try:
            return get_eclipse_times(*args, ecl_type, predictions, methods=classical,
                                     verbose=verbose, diagnostics=diagnostics)
        except Exception as exc:
            print(f"\t [WARNING] {tic_id}, {ecl_type}: classical preprocessing failed: {exc}")
            return {}, {}

    def _classical_pair(predictions_pri=None, predictions_sec=None, diagnostics=None):
        pri_times, pri_errs = _classical(kwargs_pri, 'pri', predictions_pri, diagnostics)
        sec_times, sec_errs = _classical(kwargs_sec, 'sec', predictions_sec, diagnostics)
        return pri_times, sec_times, pri_errs, sec_errs

    bat_pri = bat_sec = None
    if disable_refinement and 'batman' in methods and classical and not return_global_eclipse_params:
        # Only numerical classical fits run in the worker. Keep all matplotlib
        # calls on the calling thread, including BATMAN's global-fit plots.
        diagnostics = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_classical_pair, diagnostics=diagnostics)
            bat_pri, bat_sec = _run_batman_pair(kwargs_pri, kwargs_sec, epoch_width, verbose)
            pri_times, sec_times, pri_errs, sec_errs = future.result()
        for plot_args in diagnostics:
            _save_classical_diagnostics(*plot_args)
    else:
        if 'batman' in methods:
            bat_pri, bat_sec = _run_batman_pair(kwargs_pri, kwargs_sec, epoch_width, verbose)
        batman_ok = bat_pri is not None and bat_sec is not None
        if return_global_eclipse_params:
            return (bat_pri[3], bat_sec[3]) if batman_ok else None
        predictions_pri = predictions_sec = None
        if batman_ok and not disable_refinement:
            predictions_pri = _refined_predictions(p['results_primary'].transit_times, bat_pri[4], p['P_primary'])
            predictions_sec = _refined_predictions(p['results_secondary'].transit_times, bat_sec[4], p['P_secondary'])
        pri_times, sec_times, pri_errs, sec_errs = _classical_pair(predictions_pri, predictions_sec)

    batman_ok = bat_pri is not None and bat_sec is not None
    if 'batman' in methods and not batman_ok:
        print(f"\t [WARNING] {tic_id}: BATMAN unavailable; using TLS predictions.")
    if batman_ok:
        pri_times['batman'], pri_errs['batman'] = bat_pri[:2]
        sec_times['batman'], sec_errs['batman'] = bat_sec[:2]
        try:
            plot_shape_variation(tic_id, bat_pri[2], bat_pri[3], bat_sec[2], bat_sec[3])
        except Exception as exc:
            print(f"\t [WARNING] {tic_id}: BATMAN shape variation plot failed: {exc}")

    methods_used = [m for m in methods if m in pri_times and m in sec_times
                    and (len(pri_times[m]) or len(sec_times[m]))]
    if not methods_used:
        config.flag_ticid(tic_id, config.MANUAL_TICIDS_LOG)
        return None
    return ([pri_times[m] for m in methods_used], [sec_times[m] for m in methods_used],
            [pri_errs[m] for m in methods_used], [sec_errs[m] for m in methods_used]), methods_used


def _validate_timing_series(obs, errs, P):
    """Return arrays and distinct cycle numbers for an eligible linear fit.

    Three epochs are needed for a meaningful residual scatter after fitting
    slope and intercept. Reject duplicate cycle assignments rather than
    silently counting the same eclipse twice.
    """
    obs, errs = np.asarray(obs, dtype=float), np.asarray(errs, dtype=float)
    if obs.ndim != 1 or obs.shape != errs.shape or len(obs) < 3:
        raise ValueError("At least three aligned eclipse times and errors are required.")
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(errs) & (errs > 0)):
        raise ValueError("Eclipse times and positive timing errors must be finite.")
    cyc = np.round((obs - obs[0]) / P).astype(int)
    if len(np.unique(cyc)) != len(obs):
        raise ValueError("Duplicate eclipse cycle assignments.")
    return obs, errs, cyc


def _fit_oc_series(obs, errs, P, legacy=False):
    obs, errs, cyc = _validate_timing_series(obs, errs, P)
    if legacy:
        x = obs
        y = obs - (obs[0] + cyc * P)
    else:
        x = cyc
        y = obs
    coeffs, cov = np.polyfit(x, y, 1, w=1 / errs, cov=True)
    res = y - np.polyval(coeffs, x)
    wrms = np.sqrt(np.sum(res**2 / errs**2) / np.sum(1 / errs**2)) * 24 * 60
    red_chi2 = np.sum((res / errs)**2) / (len(obs) - 2) if len(obs) > 4 else None
    uncert = np.sqrt(cov[0, 0])
    if not np.all(np.isfinite(coeffs)) or not np.isfinite(wrms) or not np.isfinite(uncert):
        raise ValueError("Invalid linear ephemeris fit.")
    return dict(wrms=wrms, coeffs=coeffs, uncert=uncert, cyc=cyc, res=res,
                red_chi2=red_chi2, obs=obs, errs=errs)


def _collect_oc_fits(tic_id, observations, errors, methods, P, ecl_type, verbose, legacy=False):
    fits = []
    for method, obs, errs in zip(methods, observations, errors):
        try:
            fits.append(_fit_oc_series(obs, errs, P, legacy=legacy))
        except Exception as exc:
            if verbose:
                print(f"\t [WARNING] {tic_id}, {ecl_type}, {method}: not eligible for O-C: {exc}")
            fits.append(None)
    return fits


def _select_oc_methods(pri_fits, sec_fits, methods, get_single_best_method, use_chisq):
    def _select(stds, chi2):
        # Preserve BATMAN as the preferred fallback by name, not position.
        fallback = methods.index('batman') if 'batman' in methods else None
        return select_best_index(stds, chi2_red=chi2 if use_chisq else None,
                                 fallback_index=fallback)

    if get_single_best_method:
        stds, chi2 = [], []
        for pri, sec in zip(pri_fits, sec_fits):
            if pri is None or sec is None:
                stds.append(np.nan)
                chi2.append(None)
                continue
            res = np.concatenate([pri['res'], sec['res']])
            errs = np.concatenate([pri['errs'], sec['errs']])
            stds.append(np.sqrt(np.sum(res**2 / errs**2) / np.sum(1 / errs**2)) * 24 * 60)
            chi2.append(np.sum((res / errs)**2) / (len(res) - 4) if len(res) > 8 else None)
        bi = _select(stds, chi2)
        return bi, bi

    def _select_one(fits):
        return _select([fit['wrms'] if fit else np.nan for fit in fits],
                       [fit['red_chi2'] if fit else None for fit in fits])

    return _select_one(pri_fits), _select_one(sec_fits)


def _save_oc_data(tic_id, pri, sec, OC_pri, OC_sec):
    primary_data = np.column_stack((pri['obs'], pri['errs'], OC_pri, np.zeros_like(OC_pri)))
    secondary_data = np.column_stack((sec['obs'], sec['errs'], OC_sec, np.ones_like(OC_sec)))
    combined_data = np.vstack((primary_data, secondary_data))
    head = "eclipse_time,eclipse_time_err,OC,flag\nflag: 0=primary, 1=secondary"
    fmt = ['%.15f', '%.15f', '%.19f', '%d']
    out_dir = config.data_path(config.OC_TXT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    np.savetxt(os.path.join(out_dir, f'TIC{tic_id[4:]}_OCwErr_new.txt'), combined_data,
               fmt=fmt, delimiter=",", header=head)


def _compute_oc(tic_id, obs_pri, obs_sec, err_pri, err_sec, P_primary, P_secondary,
                methods, get_single_best_method, use_chisq, verbose, legacy=False):
    methods = list(methods)
    if not len(methods) == len(obs_pri) == len(obs_sec) == len(err_pri) == len(err_sec):
        raise ValueError("Timing result arrays must align with methods.")
    P_avg = (P_primary + P_secondary) / 2
    if not np.isfinite(P_avg) or P_avg <= 0:
        raise ValueError("Invalid reference orbital period.")
    pri_fits = _collect_oc_fits(tic_id, obs_pri, err_pri, methods, P_avg, 'pri', verbose, legacy)
    sec_fits = _collect_oc_fits(tic_id, obs_sec, err_sec, methods, P_avg, 'sec', verbose, legacy)
    try:
        bi_pri, bi_sec = _select_oc_methods(pri_fits, sec_fits, methods, get_single_best_method, use_chisq)
    except ValueError as exc:
        raise ValueError("No eligible timing method(s) for primary and secondary O-C fits.") from exc
    if verbose:
        print(f"\nBest primary method: {methods[bi_pri]}, "
              f"Best secondary method: {methods[bi_sec]}")

    pri, sec = pri_fits[bi_pri], sec_fits[bi_sec]
    if legacy:
        # Retain the original O-C-versus-time period correction in the legacy path.
        mid_coeffs = (pri['coeffs'] + sec['coeffs']) / 2
        P_pri = P_primary + (mid_coeffs - pri['coeffs'])[0] * P_primary
        P_sec = P_secondary + (mid_coeffs - sec['coeffs'])[0] * P_secondary
        OC_pri = (pri['obs'] - (pri['obs'][0] + pri['cyc'] * P_avg)
                  - np.polyval(mid_coeffs, pri['obs'])) * 24 * 60
        OC_sec = (sec['obs'] - (sec['obs'][0] + sec['cyc'] * P_avg)
                  - np.polyval(mid_coeffs, sec['obs'])) * 24 * 60
    else:
        P_pri, P_sec = pri['coeffs'][0], sec['coeffs'][0]
        Pref = (P_pri + P_sec) / 2
        OC_pri = (pri['obs'] - (pri['obs'][0] + Pref * pri['cyc'])) * 24 * 60
        OC_sec = (sec['obs'] - (sec['obs'][0] + Pref * sec['cyc'])) * 24 * 60

    Pref = (P_pri + P_sec) / 2
    Tref_pri, Tref_sec = pri['obs'][0], sec['obs'][0]
    _save_oc_data(tic_id, pri, sec, OC_pri, OC_sec)
    pri_stds = [fit['wrms'] if fit else np.nan for fit in pri_fits]
    sec_stds = [fit['wrms'] if fit else np.nan for fit in sec_fits]
    pri_uncerts = [fit['uncert'] if fit else np.nan for fit in pri_fits]
    sec_uncerts = [fit['uncert'] if fit else np.nan for fit in sec_fits]
    if legacy:
        # The legacy uncertainty is an O-C slope in minutes per day, as before.
        pri_uncerts = [err * 24 * 60 for err in pri_uncerts]
        sec_uncerts = [err * 24 * 60 for err in sec_uncerts]
    pri_red_chi2 = [fit['red_chi2'] if fit else None for fit in pri_fits]
    sec_red_chi2 = [fit['red_chi2'] if fit else None for fit in sec_fits]
    if not legacy:
        try:
            plot_method_comparison(tic_id, obs_pri, obs_sec, err_pri, err_sec, methods,
                                   Tref_pri, Tref_sec, Pref, pri_stds, sec_stds, pri_red_chi2,
                                   sec_red_chi2, best_index_primary=bi_pri, best_index_secondary=bi_sec)
        except Exception as exc:
            print(f"\t [WARNING] {tic_id}: method comparison plot failed: {exc}")

    def _n_epochs(obs):
        try:
            return len(obs)
        except TypeError:
            return 0

    return dict(OC_pri_corr=OC_pri, OC_sec_corr=OC_sec,
                P_primary_new=P_pri, P_secondary_new=P_sec,
                Tref_pri=Tref_pri, Tref_sec=Tref_sec, Pref=Pref,
                best_index_primary=bi_pri, best_index_secondary=bi_sec,
                pri_uncerts=pri_uncerts, sec_uncerts=sec_uncerts,
                pri_stds=pri_stds, sec_stds=sec_stds,
                pri_red_chi2=pri_red_chi2, sec_red_chi2=sec_red_chi2,
                pri_n_epochs=[_n_epochs(obs) for obs in obs_pri],
                sec_n_epochs=[_n_epochs(obs) for obs in obs_sec],
                pri_eligible=[fit is not None for fit in pri_fits],
                sec_eligible=[fit is not None for fit in sec_fits])


def compute_oc_and_best_period_old(tic_id, obs_pri, obs_sec, err_pri, err_sec,
                                   P_primary, P_secondary, methods, verbose=True,
                                   get_single_best_method=True):
    """Compute O-C using the legacy period correction and safe method selection."""
    return _compute_oc(tic_id, obs_pri, obs_sec, err_pri, err_sec, P_primary, P_secondary,
                       methods, get_single_best_method, False, verbose, legacy=True)


def compute_oc_and_best_period_new(tic_id, obs_pri, obs_sec, err_pri, err_sec,
                                   P_primary, P_secondary, methods, get_single_best_method=True,
                                   use_chisq=True, verbose=True):
    """Compute O-C arrays and refined periods from eligible timing series."""
    return _compute_oc(tic_id, obs_pri, obs_sec, err_pri, err_sec, P_primary, P_secondary,
                       methods, get_single_best_method, use_chisq, verbose)


def compute_oc_and_best_period(tic_id, obs_pri, obs_sec, err_pri, err_sec,
                               P_primary, P_secondary, methods, get_single_best_method=True,
                               use_old_func=False, use_chisq=True, verbose=True):
    """Compute O-C, selecting the same method for both eclipse types by default."""
    if use_old_func:
        return compute_oc_and_best_period_old(tic_id, obs_pri, obs_sec, err_pri, err_sec,
                                              P_primary, P_secondary, methods, verbose,
                                              get_single_best_method=get_single_best_method)
    return compute_oc_and_best_period_new(tic_id, obs_pri, obs_sec, err_pri, err_sec,
                                          P_primary, P_secondary, methods, get_single_best_method,
                                          use_chisq=use_chisq, verbose=verbose)
