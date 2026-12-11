"""Instrumented Gaia DR4 -> TIC -> EBP_sweep diagnostic runner.
(Bug-fixed revision of the 703-line version. No magnitude cutoffs: g_median/Tmag are only reported.)

Place beside dr4_tic_crossmatch.py (or make both importable). No modification of
EBP_sweep algorithms. Run diagnose_dr4(...) in the existing EBP_sweep kernel.
See function docstring and README. Stage-level exceptions are isolated per TIC;
full-method baseline is preserved, isolated retries are diagnostic only.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import importlib.metadata as md
import inspect
import io
import json
import math
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("hd", "fold", "cc", "gress", "batman")
DAY_S = 86400.0

# Suggestions are hypotheses/actions, never automatic modifications.
SUGGEST = {
    "CROSSMATCH_EXCEPTION": "Check Gaia TAP/MAST service, parquet schema, dependencies and full traceback; retry transient archive errors separately.",
    "CROSSMATCH_REJECTED": "Review crossmatch status, positions, brightness and ID-chain columns; do not force an ambiguous counterpart.",
    "CROSSMATCH_UNVERIFIED": "Verify the DR4-to-TIC position and brightness independently before scientific use.",
    "DUPLICATE_TIC": "Inspect the multiple Gaia counterparts and crowding; one TIC can blend multiple Gaia sources.",
    "ARCHIVE_QUERY_FAILED": "Retry the MAST query and check connectivity; a query failure is not evidence of missing data.",
    "NO_ARCHIVED_QLP_SPOC": "Check actual TESS image coverage and other products; evaluate eleanor or TGLC only if needed.",
    "ELEANOR_FALLBACK": "Record actual flux product and sector coverage; compare raw/corrected eleanor photometry with EBP_sweep cleaning.",
    "ELEANOR_SECTOR_FAILED": "Check eleanor sector support, metadata and download logs; compare missing sectors with archive coverage.",
    "DOWNLOAD_FAILED": "Inspect archive, network, sector metadata, product and quality-filter tracebacks; distinguish download errors from empty photometry.",
    "NO_LIGHT_CURVE": "Check TIC identity, sector bounds, product availability, downloads and quality mask.",
    "PHOTOMETRY_NONFINITE": "Locate affected sectors and inspect raw extraction, masks, and normalisation; do not silently impute flux.",
    "PHOTOMETRY_EXTREME": "Inspect per-sector flux, background, contamination and normalisation. Compare raw/corrected input and detrending trend before altering filters.",
    "TIME_GRID": "Inspect duplicate/nonmonotonic timestamps and cadence gaps; check sector stitching and time units.",
    "SPARSE_COVERAGE": "Check eclipse coverage and time baseline; assess cycle-count ambiguity and incomplete events.",
    "PERIOD_NOT_FOUND": "Inspect raw eclipse count, BLS thresholds, period bounds, harmonics and DR4 period as an independent candidate.",
    "PERIOD_BOUNDARY": "Inspect a wider controlled period search; boundary peaks may be truncated, not necessarily wrong.",
    "PERIOD_COMPETING_PEAKS": "Compare phase folds and plausible cycle counts at other local maxima; fit candidate-specific epochs, avoid automatically choosing the first successful solution.",
    "GAIA_PERIOD_DISAGREEMENT": "Compare the Gaia and TESS folds, harmonic alternatives, epoch and time baseline; neither catalogue is automatically correct.",
    "MASK_EXCEEDS_PERIOD": "Inspect sector BLS durations and multiplier units. Require a physically meaningful mask; test phase-based masking without changing the baseline run.",
    "FLATTEN_FAILED": "Inspect BLS mask construction, window length, per-sector cadence and baseline trend; compare pre/post flattening.",
    "FLATTEN_AMPLIFIES_FLUX": "Inspect trend values close to zero and over-masking; compare sector normalisation and detrending before any correction.",
    "PRIMARY_MASK_REMOVES_ALL": "Inspect primary mask centre/width and phase wrap. Test a bounded, circular mask and recompute after changing epoch.",
    "SECONDARY_MASK_REMOVES_ALL": "Inspect secondary width, phase centre and multiplier; ensure the primary is retained.",
    "SECONDARY_WINDOW_INSUFFICIENT": "Inspect secondary phase near the wrap boundary, ingress/egress sample counts, window length and refolding consistency.",
    "ECLIPSE_SEPARATION_FAILED": "Inspect inner function return diagnostics, period aliases, secondary depth, half-depth crossings and mask coverage.",
    "SHALLOW_ECLIPSE": "Compare sector-wise phase folds and binned eclipse depth against photometric scatter; check blending, correction and masking before changing detection thresholds.",
    "TIMING_METHOD_MISSING": "Check why a requested timing method was not returned; inspect method logs and validate the comparison sample.",
    "ECLIPSE_MASK_WIDE": "Inspect eclipse mask bounds and finite retained fraction; verify it does not remove the other eclipse.",
    "TIMING_FAILED": "Inspect the failed method and individual eclipse fits, coverage, flux quality and template assumptions.",
    "TIMING_TOO_FEW": "Check sufficient finite eclipse times with positive uncertainties and distinct cycles; inspect incomplete epochs.",
    "TIMING_INVALID_ERRORS": "Trace nonpositive/nonfinite uncertainties to their estimator; exclude only under an explicit validated policy.",
    "TIMING_EXTREME_WEIGHTS": "Investigate the eclipse uncertainty estimator and high-leverage observation; examine weighted design conditioning. Do not set an arbitrary error floor.",
    "REGRESSION_SINGULAR": "Inspect failed method, eclipse family, distinct cycles and weights. Use stable weighted linear regression and isolate invalid method fits after validation.",
    "OC_FAILED": "Inspect timing arrays, fit validity, method selection and covariance; compare independent method diagnostics.",
    "OC_INVALID": "Validate fitted periods, uncertainties, selected method indices and timing consistency before physical interpretation.",
    "PLOT_FAILED": "Check array dimensions, plotting backend, output paths and plotting dependencies; distinguish reporting from numerical failure.",
    "REPORT_FAILED": "Check FPDF/API version, writable paths and report inputs; preserve numerical results even if PDF creation fails.",
    "STAGE_EXCEPTION": "Inspect full traceback and stage log; reproduce the smallest failing call with identical inputs.",
    "PACKAGE_WARNING": "Review the exact warning and preceding stage output; it is not automatically a fatal error.",
    "INTERNAL_DIAGNOSTIC_FAILED": "Check local package API and diagnostic traceback; distinguish instrumentation from pipeline failure.",
}


def _jsonable(x):
    if x is None or x is pd.NA: return None
    if isinstance(x, (str, bool, int)): return x
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, set, np.ndarray)): return [_jsonable(v) for v in x]
    if isinstance(x, Path): return str(x)
    return str(x)


def _arr(x):
    return np.asarray(np.ma.filled(np.ma.asarray(getattr(x, "value", x), dtype=float), np.nan))


def _num(x):
    try: return float(getattr(x, "value", x))
    except (ValueError, TypeError): return None


def _stats(x):
    a = _arr(x).ravel(); b = a[np.isfinite(a)]
    out = dict(n=int(a.size), finite=int(b.size), nonfinite=int(a.size-b.size))
    if b.size:
        out.update(min=float(b.min()), p01=float(np.percentile(b, 1)), median=float(np.median(b)),
                   p99=float(np.percentile(b, 99)), max=float(b.max()), negative=int((b < 0).sum()),
                   zero=int((b == 0).sum()), mad=float(np.median(np.abs(b-np.median(b)))))
    return out


def _truthy(v):
    return v is True or bool(isinstance(v, np.bool_) and v) or str(v).strip().lower() in ('true', '1', 't')


def _close_figures():
    """Stop matplotlib figures piling up (memory) across hundreds of targets."""
    plt = sys.modules.get('matplotlib.pyplot')
    if plt is not None:
        try: plt.close('all')
        except Exception: pass


def _is_pipeline_file(path):
    path = str(path or '')
    return any(k in path for k in ('EBP_sweep', 'dr4_tic_crossmatch', '/eleanor/', '\\eleanor\\'))


def _valid_period(p):
    v = _num(p)
    return v is not None and np.isfinite(v) and v > 0


class StageFailure(RuntimeError):
    def __init__(self, code, msg):
        super().__init__(msg); self.code = code


class Tee:
    def __init__(self, screen, file, echo): self.screen, self.file, self.echo = screen, file, echo
    def write(self, s):
        self.file.write(s)
        if self.echo: self.screen.write(s)
        return len(s)
    def flush(self):
        self.file.flush()
        if self.echo: self.screen.flush()
    def isatty(self): return False
    def writable(self): return True
    def readable(self): return False
    def seekable(self): return False
    def fileno(self): raise io.UnsupportedOperation('fileno')   # libraries probe this and handle the standard exception
    errors = 'replace'
    @property
    def encoding(self): return getattr(self.screen, 'encoding', 'utf-8')


def _location(frame):
    return dict(file=frame.f_code.co_filename, function=frame.f_code.co_name, line=frame.f_lineno)


def _snapshot(frame):
    """Small, read-only snapshot; never retain arrays or frames in report."""
    loc = frame.f_locals; out = _location(frame)
    for k in ('sector', 'P', 'P_best', 'P_correct', 'P_secondary', 'P_primary', 'T0', 'mf',
              'minP', 'maxP', 'n_ecl', 'eclipse_width', 'eclipse_min', 'eclipse_max',
              'mid_eclipse_phase', 'mid_secondary_eclipse_phase', 'secondary_eclipse_width',
              'secondary_eclipse_min', 'secondary_eclipse_max', 'small_window_size', 'window_size',
              'phase_ingress_secondary', 'phase_egress_secondary', 'i'):
        if k in loc: out[k] = _num(loc[k])
    for k in ('pre_eclipse_indices', 'post_eclipse_indices', 'outside_eclipse', 'eclipse_times'):
        if k in loc: out[k+'_n'] = len(loc[k])
    for k in ('lc_nonprimary','lc_nonsecondary'):
        if k in loc: out[k+'_flux'] = _stats(loc[k].flux)
    if 'bls' in loc:
        out['bls_duration'] = _num(getattr(loc['bls'], 'duration_at_max_power', None))
        if out['bls_duration'] is not None: out['primary_requested_mask_days'] = 4.5*out['bls_duration']
    if 'bls_sec' in loc:
        out['bls_secondary_duration'] = _num(getattr(loc['bls_sec'], 'duration_at_max_power', None))
        if out['bls_secondary_duration'] is not None: out['secondary_requested_mask_days'] = 5.5*out['bls_secondary_duration']
    for k in ('prim_eclipse_mask','sec_eclipse_mask','eclipse_mask'):
        if k in loc and len(loc[k]): out[k+'_fraction'] = float(np.mean(loc[k]))
    if 'errs_arr' in loc:
        errs = _arr(loc['errs_arr']); out['fit_errors_days'] = _stats(errs)
        p = errs[np.isfinite(errs)&(errs>0)]
        if p.size: out['fit_error_ratio'] = float(p.max()/p.min())
    if 'cyc' in loc:
        cyc = _arr(loc['cyc']); out['fit_cycles'] = _stats(cyc)
        out['fit_unique_cycles'] = int(np.unique(cyc[np.isfinite(cyc)]).size)
    # Resolve method in caller if available. Eclipse family is identified from
    # caller's actual source line, not guessed from order of execution.
    # Only the pipeline's own frames (never the user's notebook, which may have unrelated
    # variables called `methods` and `i`).
    f = frame
    while f is not None:
        mod = f.f_globals.get('__name__', '')
        if mod.startswith('EBP_sweep') or (mod == __name__ and f.f_code.co_name == 'inspect_times'):
            l = f.f_locals
            if 'methods' in l and 'i' in l:
                try:
                    out['method'] = str(l['methods'][int(l['i'])])
                    import linecache
                    line = linecache.getline(f.f_code.co_filename, f.f_lineno).strip()
                    out['caller_line'] = line
                    sec = 'obs_sec' in line or 'err_sec' in line
                    pri = 'obs_pri' in line or 'err_pri' in line
                    if sec and not pri: out['family'] = 'secondary'
                    elif pri and not sec: out['family'] = 'primary'
                    break
                except (IndexError, TypeError, ValueError, KeyError): pass
        f = f.f_back
    return out


TRACE_NAMES = {'find_orbital_period', 'flatten_tess_by_sector', 'prepare_flat_lc',
               'get_secondary_period', 'get_primary_period', 'separate_eclipses',
               '_weighted_rms_and_coeffs', 'compute_oc_and_best_period_new',
               'compute_oc_and_best_period_old', 'load_and_clean_lc',
               'select_from_parquet', 'select_paper_style', 'fetch_gaia_astrometry',
               'chain_match', 'fetch_dr3_counterparts', 'fetch_dr2_counterparts',
               'tic_from_dr2_ids', 'match_all', 'count_qlp_products'}


@contextlib.contextmanager
def _trace_calls(enabled, records):
    # Do not replace an active VS Code debugger/other tracing session.
    previous = sys.gettrace()
    if not enabled or previous is not None:
        yield; return
    def trace(frame, event, arg):
        if event == 'call':
            mod = frame.f_globals.get('__name__', '')
            if (mod.startswith('EBP_sweep') or mod == 'dr4_tic_crossmatch') and frame.f_code.co_name in TRACE_NAMES:
                frame.f_trace_lines = frame.f_code.co_name == 'flatten_tess_by_sector'
                return local
        return None
    def local(frame, event, arg):
        try:
            if event == 'line' and frame.f_code.co_name == 'flatten_tess_by_sector':
                import linecache
                if 'flat_lc.append(flat_sector_lc)' in linecache.getline(frame.f_code.co_filename,frame.f_lineno):
                    snap=_snapshot(frame)
                    trend=frame.f_locals.get('trend')
                    if trend is not None: snap['trend_flux']=_stats(trend.flux)
                    records.append(dict(event='sector_flatten_completed',**snap))
            elif event == 'exception' and not issubclass(arg[0], (StopIteration, GeneratorExit)):
                records.append(dict(event='internal_exception', **_snapshot(frame), exception=arg[0].__name__, message=str(arg[1])))
            elif event == 'return':
                # Only record failed fits and all important internal period/mask returns.
                name = frame.f_code.co_name
                failed = arg is None or (isinstance(arg, tuple) and len(arg) and isinstance(arg[0], (int,float,np.number)) and arg[0] == 0)
                if name != '_weighted_rms_and_coeffs' or failed:
                    records.append(dict(event='internal_return', **_snapshot(frame), returned_none=arg is None, zero_sentinel=bool(isinstance(arg,tuple) and len(arg) and isinstance(arg[0],(int,float,np.number)) and arg[0]==0)))
        except Exception:
            # Instrumentation must not change the scientific call's behaviour.
            pass
        return local
    sys.settrace(trace)
    try: yield
    finally: sys.settrace(previous)


class Audit:
    def __init__(self, root, echo=True, trace_internal=True):
        self.root = root; self.echo = echo; self.trace_internal = trace_internal
        self.events = []; self.targets = []; self.sectors = []; self.methods = []; self.peaks = []
        self.archive = []; self.crossmatch_rows = []; self.crossmatch_dirty = False; self.eleanor = []
        self.log_dir = root / 'logs'; self.log_dir.mkdir(parents=True)
        self.last_trace = []; self.last_log = ''; self.last_failure = None

    def emit(self, tic, stage, status, code='', message='', attempt='baseline', **extra):
        e = dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(), tic=tic, attempt=attempt,
                 stage=stage, status=status, code=code, message=str(message),
                 suggestion=SUGGEST.get(code, ''), **extra)
        e = _jsonable(e)
        if status != 'INFO': self.events.append(e)          # INFO events live in events.jsonl only (keeps memory/flush cost flat)
        if str(code).startswith('ELEANOR_') and status in ('WARN', 'FAIL'):
            self.eleanor.append({k: e.get(k) for k in ('timestamp', 'tic', 'attempt', 'stage', 'status', 'code', 'message', 'exception_type',
                                                       'exception_module', 'file', 'function', 'line', 'sector', 'route', 'reason_code', 'suggestion')})
        with (self.root/'events.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(e, ensure_ascii=False, allow_nan=False)+'\n')
        if status in ('FAIL','WARN','PASS','START','SKIP'):
            print(f'[{tic} | {attempt} | {stage}] {status}' + (f' {code}: {message}' if code or message else ''), flush=True)
        return e

    def run(self, tic, stage, fn, attempt='baseline', default_code='STAGE_EXCEPTION'):
        self.last_failure = None; records = []; self.last_trace = records
        name = re.sub(r'[^a-zA-Z0-9_-]', '_', f'{tic}_{attempt}_{stage}')
        logfile = self.log_dir / (name+'.log'); self.last_log = str(logfile.relative_to(self.root))
        self.emit(tic, stage, 'START', attempt=attempt, log=self.last_log)
        start = time.perf_counter(); caught = []; result = None; error = None; tb = ''; locs = []
        with logfile.open('w', encoding='utf-8') as f:
            with contextlib.redirect_stdout(Tee(sys.stdout,f,self.echo)), contextlib.redirect_stderr(Tee(sys.stderr,f,self.echo)):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('default')
                    try:
                        with _trace_calls(self.trace_internal, records): result = fn()
                    except Exception as exc:
                        error = exc; tb = traceback.format_exc(); print(tb, file=sys.stderr)
                        t = exc.__traceback__
                        while t:
                            try: locs.append(_snapshot(t.tb_frame) | {'line': t.tb_lineno})
                            except Exception: locs.append(_location(t.tb_frame) | {'line': t.tb_lineno})
                            t = t.tb_next
                for w in caught:
                    print(warnings.formatwarning(w.message,w.category,w.filename,w.lineno), end='', file=sys.stderr)
        for wkey, count in Counter((w.category.__name__,str(w.message),w.filename,w.lineno) for w in caught).items():
            cat,msg,file,line=wkey
            self.emit(tic,stage,'INFO','PACKAGE_WARNING',msg,attempt,warning_type=cat,file=file,line=line,count=count,log=self.last_log)
        for r in records:
            self.emit(tic,stage,'INFO','INTERNAL_TRACE',r['event'],attempt,details=r,log=self.last_log)
        elapsed=round(time.perf_counter()-start,3)
        if error is not None:
            code, why = classify(error, records, locs, default_code)
            fallback_frame = why if isinstance(why, dict) and 'file' in why else (locs[-1] if locs else {})
            origin = why if (isinstance(why, dict) and _is_pipeline_file(why.get('file'))) else \
                next((v for v in reversed(locs) if _is_pipeline_file(v.get('file'))), fallback_frame)
            self.last_failure=self.emit(tic,stage,'FAIL',code,str(error),attempt,exception_type=type(error).__name__,
                    file=origin.get('file'),function=origin.get('function'),line=origin.get('line'),method=origin.get('method'),family=origin.get('family'),evidence=why,traceback=tb,frames=locs,internal_trace=records,seconds=elapsed,log=self.last_log)
            return False, None
        self.emit(tic,stage,'PASS',attempt=attempt,seconds=elapsed,log=self.last_log)
        return True,result

    def flush(self):
        # Rewrite compact reports after every completed target; JSONL persists each event immediately.
        def save(name,rows,headers):
            df=pd.DataFrame([_jsonable(r) for r in rows]) if rows else pd.DataFrame(columns=headers)
            for col in df.columns:
                if df[col].map(lambda x:isinstance(x,(dict,list))).any():
                    df[col]=df[col].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x)
            tmp=self.root/(name+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(self.root/name)
        save('targets.csv',self.targets,['tic','status','failure_stage','error_type'])
        save('issues.csv',[e for e in self.events if e['status'] in ('FAIL','WARN') or (e['status']=='SKIP' and e['code'])],['tic','stage','status','code','message','suggestion'])
        save('stages.csv',[e for e in self.events if e['status'] in ('PASS','FAIL','SKIP')],['tic','stage','attempt','status'])
        save('sector_metrics.csv',self.sectors,['tic','stage','sector'])
        save('method_metrics.csv',self.methods,['tic','attempt','method','family'])
        save('period_peaks.csv',self.peaks,['tic','stage','period_days','power'])
        save('archive_products.csv',self.archive,['tic','author','mission'])
        if self.crossmatch_dirty:                       # big table: write once, not after every target
            save('crossmatch_audit.csv',self.crossmatch_rows,['source_id','tic_id','status','selected']); self.crossmatch_dirty=False
        save('eleanor_issues.csv',self.eleanor,['tic','stage','status','code','message'])
        self.summary()

    def summary(self):
        lines=['DR4 / EBP_sweep diagnostic report','='*50,
               'Computational success does NOT validate apsidal precession or a companion.',
               'Baseline failures are retained even when isolated diagnostic attempts succeed.',
               'All thresholds are screening flags, not rejection criteria or automatic fixes.', '',
               f'Targets completed: {len(self.targets)}', 'Target outcomes: '+str(dict(Counter(r['status'] for r in self.targets))),
               'Baseline first failure stages: '+str(dict(Counter(r.get('failure_stage') for r in self.targets if r.get('failure_stage')))),
               'Issue counts (all attempts; repeated issues are possible):']
        for (stage,code),n in Counter((e['stage'],e['code']) for e in self.events if e['status'] in ('FAIL','WARN')).most_common():
            lines += [f'  {n:4}  {stage} / {code}', '        '+SUGGEST.get(code,'Inspect logs.')]
        el=Counter(r['code'] for r in self.eleanor)
        if el:
            lines += ['', 'eleanor issues (events / distinct targets), details in eleanor_issues.csv:']
            for code,nn in el.most_common():
                lines += [f"  {nn:4} / {len({r['tic'] for r in self.eleanor if r['code']==code}):3}  {code}", '        '+SUGGEST.get(code,'Inspect logs.')]
        lines += ['', 'Target-by-target:']
        for r in self.targets:
            lines.append(f"{r['tic']}: {r['status']} | source={r.get('source','unknown')} | {r.get('failure_stage','')} | {r.get('error_type','')} | isolated O-C passed={r.get('isolated_oc_passed', '')}")
        (self.root/'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def classify(exc, trace, frames, fallback):
    if isinstance(exc, StageFailure):
        if exc.code=='ECLIPSE_SEPARATION_FAILED':
            for r in reversed(trace):
                if not r.get('zero_sentinel'): continue
                if r['function']=='get_secondary_period' and r.get('lc_nonprimary_flux',{}).get('finite')==0:
                    return 'PRIMARY_MASK_REMOVES_ALL',r
                if r['function']=='get_primary_period':
                    if r.get('lc_nonsecondary_flux',{}).get('finite')==0: return 'SECONDARY_MASK_REMOVES_ALL',r
                    n=r.get('small_window_size'); a=r.get('pre_eclipse_indices_n'); b=r.get('post_eclipse_indices_n')
                    if n is not None and a is not None and b is not None and min(a,b)<n: return 'SECONDARY_WINDOW_INSUFFICIENT',r
        if exc.code=='PERIOD_NOT_FOUND':
            for r in reversed(trace):
                if r.get('function')=='find_orbital_period' and r.get('event')=='internal_return': return exc.code,r
        if exc.code=='ECLIPSE_SEPARATION_FAILED':
            for r in reversed(trace):
                if r.get('zero_sentinel') and r.get('function') in ('get_primary_period','get_secondary_period'): return exc.code,r
        return exc.code, 'Explicit return-value validation; inspect internal trace for cause.'
    msg=str(exc).lower()
    if isinstance(exc,np.linalg.LinAlgError) and ('singular' in msg or 'svd' in msg):
        return 'REGRESSION_SINGULAR', next((r for r in reversed(frames) if r.get('function')=='_weighted_rms_and_coeffs'),frames[-1] if frames else {})
    if 'duration' in msg and 'period' in msg:
        for r in reversed(frames):
            p=r.get('P'); d=max(r.get('primary_requested_mask_days') or 0,r.get('secondary_requested_mask_days') or 0)
            if p and d>=p: return 'MASK_EXCEEDS_PERIOD',r
    return fallback, frames[-1] if frames else {}


def inspect_lc(audit,tic,stage,lc):
    if lc is None or len(lc)==0: raise StageFailure('NO_LIGHT_CURVE','No light curve or empty light curve')
    flux=_arr(lc.flux); t=_arr(lc.time)
    if not (np.isfinite(flux)&np.isfinite(t)).any(): raise StageFailure('NO_LIGHT_CURVE','No finite time/flux pairs')
    sec=np.asarray(lc.sector); overall=_stats(flux)
    metrics=[]
    for s in np.unique(sec):
        ix=sec==s; f=flux[ix]; tt=t[ix]; z=_stats(f); q=tt[np.isfinite(tt)]; dif=np.diff(q)
        row=dict(tic=tic,stage=stage,sector=str(s),**z,baseline_days=float(np.ptp(q)) if q.size else None,
                 duplicate_times=int(q.size-np.unique(q).size),nonincreasing_steps=int((dif<=0).sum()),
                 cadence_median_minutes=float(np.median(dif[dif>0])*1440) if (dif>0).any() else None)
        metrics.append(row); audit.sectors.append(row)
        if z['nonfinite']: audit.emit(tic,stage,'WARN','PHOTOMETRY_NONFINITE',f'Sector {s}: {z["nonfinite"]} nonfinite flux values',details=row)
        if z.get('negative',0) or z.get('max',1)>5 or z.get('min',1)<0 or abs(z.get('median',1)-1)>0.5:
            audit.emit(tic,stage,'WARN','PHOTOMETRY_EXTREME',f'Sector {s}: unusual normalised flux (screening flag)',details=row)
        if row['nonincreasing_steps']: audit.emit(tic,stage,'WARN','TIME_GRID',f'Sector {s}: duplicate or out-of-order times',details=row)
    return dict(n=int(len(lc)),sectors=[str(s) for s in np.unique(sec)],baseline_days=float(np.ptp(t[np.isfinite(t)])),flux=overall,sector_metrics=metrics)


def _distinct_peaks(x, y, max_peaks=10, valley_frac=0.7, candidates=150):
    """
    Local maxima that are separated by a REAL valley: between two peaks the power must drop below
    valley_frac of the lower peak's height above the median baseline. Ripple on top of one broad
    peak therefore does not count as a second peak.
    """
    base = float(np.median(y)); h = y - base
    cand = np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:])) + 1
    cand = np.unique(np.r_[cand, int(np.argmax(y))])
    cand = cand[np.argsort(y[cand])[::-1]][:candidates]
    kept = []
    for j in cand:
        if h[j] <= 0 and kept: break                      # remaining candidates are at/below the baseline
        distinct = True
        for k in kept:
            lo, hi = (j, k) if j < k else (k, j)
            if h[lo:hi + 1].min() > valley_frac * min(h[j], h[k]): distinct = False; break
        if distinct: kept.append(int(j))
        if len(kept) >= max_peaks: break
    return np.array(kept, dtype=int)


HARMONICS = {0.25: '1/4', 1/3: '1/3', 0.5: '1/2', 1.0: '1', 2.0: '2', 3.0: '3', 4.0: '4'}


def _harmonic_label(ratio, tol=0.02):
    for r, lab in HARMONICS.items():
        if abs(ratio / r - 1) <= tol: return lab
    return None


def inspect_period(audit,tic,stage,p,res,gaia_period=None):
    if not _valid_period(p) or res is None: raise StageFailure('PERIOD_NOT_FOUND','Period search returned no positive finite period/result')
    pv=_num(p)                                            # plain float even if the pipeline returns an astropy Quantity
    data=dict(period_days=pv,epoch=_num(getattr(res,'T0',None)),duration_days=_num(getattr(res,'duration',None)),sde=_num(getattr(res,'SDE',None)))
    x=_arr(res.periods); y=_arr(res.power); good=np.isfinite(x)&np.isfinite(y); x=x[good]; y=y[good]
    if x.size>2:
        ix=np.argsort(x); x=x[ix]; y=y[ix]; span=float(x[-1]-x[0]); edge=min(abs(pv-x[0]),abs(pv-x[-1]))
        data.update(search_min_days=float(x[0]),search_max_days=float(x[-1]),edge_fraction_linear=edge/span if span else None)
        # TLS/BLS grids are close to uniform in frequency, so judge the edge on a log-period scale
        if x[0]>0 and x[-1]>x[0]:
            lspan=float(np.log(x[-1]/x[0])); edge_log=float(min(np.log(pv/x[0]),np.log(x[-1]/pv))/lspan)
            data['edge_fraction']=edge_log
            if edge_log<=.02: audit.emit(tic,stage,'WARN','PERIOD_BOUNDARY','Selected period within outer 2% (log scale) of the search grid',details=data)
        peaks=_distinct_peaks(x,y)
        top=float(y[peaks[0]])
        for rank,j in enumerate(peaks,1):
            audit.peaks.append(dict(tic=tic,stage=stage,rank=rank,period_days=float(x[j]),power=float(y[j]),power_ratio_to_max=float(y[j]/top) if top>0 else None,offset_days=float(x[j]-pv)))
        if len(peaks)>1 and top>0 and y[peaks[1]]>=.85*top:
            audit.emit(tic,stage,'WARN','PERIOD_COMPETING_PEAKS','A distinct second maximum reaches >=85% of the strongest power; not proof of aliasing',details={'periods_days':x[peaks[:3]].tolist(),'power':y[peaks[:3]].tolist()})
    if _valid_period(gaia_period):
        g=_num(gaia_period); frac=abs(pv-g)/g; ratio=pv/g; lab=_harmonic_label(ratio)
        data.update(gaia_relative_difference=frac,gaia_period_ratio=ratio,gaia_harmonic=lab)
        if frac>.01:
            why=f' (TESS/DR4 = {ratio:.4g}, about {lab}x: a harmonic/alias of the DR4 period)' if lab and lab!='1' else f' (TESS/DR4 = {ratio:.4g})'
            audit.emit(tic,stage,'WARN','GAIA_PERIOD_DISAGREEMENT',f'TESS and DR4 periods differ by {frac:.2%}'+why,details=data)
    audit.emit(tic,stage,'INFO','PERIOD_METRICS',details=data)
    return data


def inspect_times(audit,tic,attempt,arrays,methods,periods):
    obs_pri,obs_sec,err_pri,err_sec=arrays
    periods=tuple(_num(v) for v in periods)
    if any(v is None or v<=0 for v in periods): raise StageFailure('TIMING_FAILED','Invalid period passed to timing inspection')
    for i,m in enumerate(methods):
        for family,obs,errs,p in [('primary',obs_pri[i],err_pri[i],periods[0]),('secondary',obs_sec[i],err_sec[i],periods[1])]:
            t=_arr(obs).ravel(); e=_arr(errs).ravel()
            if len(t)!=len(e): raise StageFailure('TIMING_FAILED',f'{m} {family}: time/error arrays differ in length')
            valid=np.isfinite(t)&np.isfinite(e)&(e>0); v=e[valid]; tt=t[valid]
            r=dict(tic=tic,attempt=attempt,method=str(m),family=family,n=int(t.size),finite_times=int(np.isfinite(t).sum()),valid_pairs=int(valid.sum()),
                   invalid_errors_for_finite_time=int((np.isfinite(t)&(~np.isfinite(e)|(e<=0))).sum()),
                   unique_cycles_estimate=int(np.unique(np.rint((tt-tt.min())/p)).size) if tt.size else 0)
            if v.size:
                k=np.flatnonzero(valid)[np.argmin(v)]; ratio=float(v.max()/v.min()); median=float(np.median(v));
                r.update(min_error_s=float(v.min()*DAY_S),median_error_s=median*DAY_S,max_error_s=float(v.max()*DAY_S),
                         error_ratio=ratio,min_error_index=int(k),min_error_eclipse_btjd=float(t[k]),
                         median_to_min_ratio=float(median/v.min()))
                if ratio>=1e6 or median/v.min()>=1e4:
                    audit.emit(tic,'06_timing','WARN','TIMING_EXTREME_WEIGHTS',f'{m} {family}: uncertainty ratio {ratio:.3g}',attempt,details=r)
            if r['valid_pairs']<3 or r['unique_cycles_estimate']<3:
                audit.emit(tic,'06_timing','WARN','TIMING_TOO_FEW',f'{m} {family}: fewer than 3 usable distinct cycles',attempt,details=r)
            if r['invalid_errors_for_finite_time']:
                audit.emit(tic,'06_timing','WARN','TIMING_INVALID_ERRORS',f'{m} {family}: invalid timing uncertainties',attempt,details=r)
            audit.methods.append(r)


def validate_oc(oc,methods):
    if not isinstance(oc,dict): raise StageFailure('OC_FAILED','O-C returned no dictionary')
    try:
        i=int(oc['best_index_primary']); j=int(oc['best_index_secondary'])
        if not (0<=i<len(methods) and 0<=j<len(methods)): raise ValueError('Invalid selected method index')
        p=float(oc['P_primary_new']); q=float(oc['P_secondary_new']); a=float(oc['pri_uncerts'][i]); b=float(oc['sec_uncerts'][j])
        if not all(_valid_period(v) for v in (p,q,a,b)): raise ValueError('Nonfinite/nonpositive period or uncertainty')
    except (KeyError,TypeError,ValueError,IndexError) as e: raise StageFailure('OC_INVALID',str(e)) from e
    d=(p-q)*DAY_S; err=float(np.hypot(a,b)*DAY_S)
    return dict(primary_method=str(methods[i]),secondary_method=str(methods[j]),p_primary_days=p,p_secondary_days=q,
                p_primary_err_s=a*DAY_S,p_secondary_err_s=b*DAY_S,delta_p_s=d,delta_p_err_s_independent=err,
                delta_p_sigma_independent=abs(d)/err,bi_pri=i,bi_sec=j)


def _source_from_log(text):
    # Source evidence from pipeline messages, not inferred from availability.
    if re.search(r'trying eleanor|eleanor sector',text,re.I): return 'eleanor_attempted'
    hit=re.findall(r'Downloading\s+(TESS-SPOC|SPOC|QLP)\s+light curve',text,re.I)
    return '+'.join(dict.fromkeys(h.upper() for h in hit)) if hit else 'unknown'


def diagnose_dr4(parquet_path=None, *, n=50, selection='all',
                 seed=42, crossmatch_kwargs=None, matches_csv=None, tic_list=None,
                 max_tics=None, output_dir='DR4_diagnostics', quality_bitmask='hardest',
                 sector_bounds=(None,None), methods=METHODS, epoch_width=.2,
                 archive_probe=True, eleanor_probe='auto', eleanor_tc=True,
                 isolate_methods=True, make_plots=True,
                 make_pdf=True, echo=True, trace_internal=True, get_single_best_method=None):
    """Run a fresh, sequential diagnostic batch. Returns dict of DataFrames + output path.

    Choose exactly one input: parquet_path (calls your crossmatch), matches_csv
    (reuses saved matches, respects crossmatch status but cannot reconstruct all
    original eligibility filters; pass crossmatch_kwargs to reapply QLP/baseline),
    or tic_list (known controls). n is the number of Gaia sources sampled BEFORE
    crossmatch; max_tics caps the number of eligible unique TICs tested AFTER it.
    selection='all' samples n stars at random (seed 42) from the whole parquet; 'paper' applies the
    period/model cuts. No magnitude cut exists anywhere; pass crossmatch_kwargs for other options.
    eleanor_probe: 'auto' (default) re-checks a target with eleanor itself only when eleanor is
    likely involved (no QLP/SPOC archive products, the pipeline log shows an eleanor attempt, or the
    download failed); True always; False never. The probe tries the TIC, coordinate, Gaia DR3 and
    Gaia DR4 routes separately so Gaia-ID problems are visible. It never changes the baseline run.
    For eleanor-inclusive tests leave check_tess=False (crossmatch otherwise filters
    out targets without QLP). No automatic period/mask/uncertainty corrections.
    Full baseline methods run together first; on timing/O-C failure isolated
    attempts test each method independently; never replace the original outcome.
    get_single_best_method=None preserves installed function's default; set False
    to reproduce the tutorial's explicit choice, or True for a single shared method.
    """
    if sum(v is not None for v in (parquet_path,matches_csv,tic_list))!=1:
        raise ValueError('Provide exactly one of parquet_path, matches_csv or tic_list')
    if not methods or len(set(methods))!=len(methods) or any(m not in METHODS for m in methods): raise ValueError('methods must be unique members of '+str(METHODS))
    if max_tics is not None and max_tics<1: raise ValueError('max_tics must be positive')
    if n is not None and n<1: raise ValueError('n must be positive or None')
    root=Path(output_dir).expanduser().resolve()/dt.datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); root.mkdir(parents=True)
    audit=Audit(root,echo,trace_internal)
    old_output=None; config=None
    params=dict(parquet_path=parquet_path,matches_csv=matches_csv,tic_list=tic_list,n=n,selection=selection,seed=seed,eleanor_probe=eleanor_probe,eleanor_tc=eleanor_tc,
                max_tics=max_tics,quality_bitmask=quality_bitmask,sector_bounds=sector_bounds,methods=list(methods),epoch_width=epoch_width,
                archive_probe=archive_probe,isolate_methods=isolate_methods,make_plots=make_plots,make_pdf=make_pdf,trace_internal=trace_internal,
                get_single_best_method=get_single_best_method,crossmatch_kwargs=crossmatch_kwargs or {})
    versions={}
    for pkg in ('EBP_sweep','numpy','pandas','lightkurve','astropy','astroquery','transitleastsquares','eleanor','fpdf2','duckdb'):
        try: versions[pkg]=md.version(pkg)
        except md.PackageNotFoundError: versions[pkg]='not found as distribution'
    manifest=dict(parameters=params,python=sys.executable,python_version=sys.version,platform=platform.platform(),versions=versions,
                  trace_available=sys.gettrace() is None,screening_thresholds={'period_edge_fraction':.02,'competing_peak_power_ratio':.85,'gaia_period_difference':.01,'timing_error_ratio':1e6,'median_to_min_error_ratio':1e4,'minimum_cycles_flag':3,'shallow_depth_proxy':.02})
    def write_manifest(): (root/'manifest.json').write_text(json.dumps(_jsonable(manifest),indent=2,ensure_ascii=False,allow_nan=False))
    write_manifest(); print('Diagnostic output:',root,flush=True)
    try:
        def imports():
            import EBP_sweep
            from EBP_sweep import config,periods,timing,plotting,reporting
            from EBP_sweep.io import load_and_clean_lc
            return EBP_sweep,config,periods,timing,plotting,reporting,load_and_clean_lc
        ok,mods=audit.run('RUN','00_imports',imports)
        if not ok: return _result(audit)
        package,config,periods,timing,plotting,reporting,loader=mods
        old_output=config.OUTPUT_DIR; config.OUTPUT_DIR=str(root/'pipeline_outputs')
        manifest['package_file']=getattr(package,'__file__',None)
        manifest['signatures']={}; missing=[]
        for label,mod,name in (('load_and_clean_lc',None,None),('find_orbital_period',periods,'find_orbital_period'),('prepare_flat_lc',periods,'prepare_flat_lc'),
                               ('separate_eclipses',periods,'separate_eclipses'),('compute_eclipse_times',timing,'compute_eclipse_times'),
                               ('compute_oc_and_best_period',timing,'compute_oc_and_best_period'),('plot_subfigures',plotting,'plot_subfigures'),
                               ('plot_best_oc',plotting,'plot_best_oc'),('create_DV_summary_pdf',reporting,'create_DV_summary_pdf')):
            fn=loader if mod is None else getattr(mod,name,None)
            if fn is None: manifest['signatures'][label]='MISSING'; missing.append(label); continue
            try: manifest['signatures'][label]=str(inspect.signature(fn))
            except (TypeError,ValueError) as exc: manifest['signatures'][label]=f'unavailable: {exc}'
        if missing: audit.emit('RUN','00_imports','WARN','INTERNAL_DIAGNOSTIC_FAILED',f'This EBP_sweep version lacks functions the runner calls: {missing}')
        manifest['source_files']={getattr(m,'__name__',str(m)):getattr(m,'__file__',None) for m in (periods,timing,plotting,reporting)}
        write_manifest()
        if trace_internal and sys.gettrace() is not None: audit.emit('RUN','00_imports','WARN','INTERNAL_DIAGNOSTIC_FAILED','Active debugger/tracer detected; internal tracing disabled, outer traceback still captured')
        matches=None
        if tic_list is None:
            opts=dict(crossmatch_kwargs or {})
            def get_matches():
                from dr4_tic_crossmatch import crossmatch,load_matches,GOOD_STATUSES
                if matches_csv is not None:
                    df=load_matches(matches_csv); good=df['status'].isin(GOOD_STATUSES|({'ambiguous'} if opts.get('include_ambiguous') else set()))
                    if opts.get('check_tess'):
                        good &= pd.to_numeric(df['n_qlp_products'],errors='coerce').fillna(0)>0
                        if opts.get('min_baseline_days') is not None: good &= pd.to_numeric(df['tess_baseline_days'],errors='coerce').fillna(0)>=opts['min_baseline_days']
                    if opts.get('min_parallax') is not None: good &= pd.to_numeric(df['parallax'],errors='coerce')>opts['min_parallax']
                    return df,df.loc[good,'tic_id'].dropna().unique().tolist()
                args=dict(n=n,selection=selection,mode='random',seed=seed,check_tess=False)
                args.update(opts); args['out_csv']=str(root/'crossmatch_full.csv')
                args.setdefault('cache_path',str(root.parent/'tic_candidates_cache.pkl'))
                manifest['effective_crossmatch_kwargs']=args; write_manifest()
                return crossmatch(str(parquet_path),**args)
            ok,got=audit.run('RUN','01_crossmatch',get_matches,default_code='CROSSMATCH_EXCEPTION')
            if not ok: return _result(audit)
            matches,tic_list=got
        # Exact TIC strings, no digit-length assumption; invalid entries explicitly logged.
        selected=[]
        for t in tic_list:
            if isinstance(t,(int,np.integer)) or (isinstance(t,str) and t.strip().isdigit()): t='TIC '+str(t).strip()
            if not isinstance(t,str) or not re.fullmatch(r'TIC\s+\d+',t.strip(),re.I):
                audit.emit(str(t),'01_crossmatch','SKIP','CROSSMATCH_REJECTED','Invalid TIC identifier format'); continue
            t='TIC '+t.split()[-1]
            if t not in selected: selected.append(t)
        eligible=set(selected)
        if max_tics is not None and len(selected)>max_tics:
            # Deterministic random subsample after crossmatching.
            selected=np.random.default_rng(seed).choice(selected,size=max_tics,replace=False).tolist()
        chosen=set(selected)
        by_tic={}; rejected=Counter(); rejected_examples=[]
        if matches is not None:
            for row in matches.to_dict('records'):
                # pandas nullable Int64 -> Python ints, preserve Gaia identifiers as strings in report.
                for k in ('source_id','dr3_source_id','dr2_source_id'):
                    if k in row: row[k]=None if pd.isna(row[k]) else str(row[k])
                tic=row.get('tic_id'); row['eligible']=isinstance(tic,str) and tic in eligible; row['selected']=isinstance(tic,str) and tic in chosen
                audit.crossmatch_rows.append(row); audit.crossmatch_dirty=True
                if not row['eligible']:
                    # one aggregated event instead of one per row (a 100k-star run would otherwise bury the report)
                    rejected[(str(row.get('status')),str(row.get('chain_failed_stage') or ''))]+=1
                    if len(rejected_examples)<20: rejected_examples.append({'source_id':row.get('source_id'),'status':row.get('status')})
                elif row['selected']:
                    by_tic.setdefault(tic,[]).append(row)
                    if row.get('status') in ('chain_unverified','ambiguous'): audit.emit(tic,'01_crossmatch','WARN','CROSSMATCH_UNVERIFIED',str(row.get('status')))
                    if _truthy(row.get('dup_tic')): audit.emit(tic,'01_crossmatch','WARN','DUPLICATE_TIC','Multiple DR4 sources share this TIC')
            if rejected:
                audit.emit('RUN','01_crossmatch','SKIP','CROSSMATCH_REJECTED',f'{sum(rejected.values())} crossmatched stars were not eligible (may be intentional selection cuts); full list in crossmatch_audit.csv',
                           details={'by_status_and_failed_stage':{f'{k[0]} | {k[1]}':v for k,v in rejected.items()},'examples':rejected_examples})
        manifest['eligible_unique_tics']=len(eligible); manifest['selected_tics']=selected; write_manifest()
        audit.flush()
        if not selected: audit.emit('RUN','01_crossmatch','WARN','CROSSMATCH_REJECTED','No eligible TICs to test'); return _result(audit)
        print(f'Testing {len(selected)} of {len(eligible)} eligible unique TICs',flush=True)
        for index,tic in enumerate(selected,1):
            print(f'\n===== TARGET {index}/{len(selected)}: {tic} =====',flush=True)
            meta=by_tic.get(tic,[])
            config.OUTPUT_DIR=str(root/'pipeline_outputs'/tic.replace(' ','_'))
            Path(config.OUTPUT_DIR).mkdir(parents=True,exist_ok=True)
            try:
                _one(audit,tic,meta,periods,timing,plotting,reporting,loader,quality_bitmask,sector_bounds,list(methods),epoch_width,archive_probe,isolate_methods,make_plots,make_pdf,get_single_best_method,eleanor_probe,eleanor_tc)
            except Exception as exc:
                audit.emit(tic,'diagnostic_runner','FAIL','INTERNAL_DIAGNOSTIC_FAILED',str(exc),exception_type=type(exc).__name__,traceback=traceback.format_exc())
                audit.targets.append(dict(tic=tic,status='DIAGNOSTIC_ERROR',failure_stage='diagnostic_runner',error_type=type(exc).__name__))
            finally:
                _close_figures(); audit.flush()
        return _result(audit)
    finally:
        if config is not None: config.OUTPUT_DIR=old_output
        audit.flush()
        print('Reports saved in:',root,flush=True)


def _result(audit):
    audit.flush()
    return dict(output_dir=audit.root,targets=pd.DataFrame(audit.targets),issues=pd.DataFrame([e for e in audit.events if e['status'] in ('FAIL','WARN') or (e['status']=='SKIP' and e['code'])]),
                stages=pd.DataFrame([e for e in audit.events if e['status'] in ('PASS','FAIL','SKIP')]),sector_metrics=pd.DataFrame(audit.sectors),method_metrics=pd.DataFrame(audit.methods),crossmatches=pd.DataFrame(audit.crossmatch_rows))


def _one(a,tic,meta,periods,timing,plotting,reporting,loader,quality,bounds,methods,epoch_width,archive_probe,isolate,plots,pdf,single,eleanor_probe='auto',eleanor_tc=True):
    row=dict(tic=tic,status='INCOMPLETE',source='unknown',failure_stage='',error_type='',isolated_oc_passed='')
    if meta:
        row.update(gaia_source_ids=';'.join(str(r.get('source_id','')) for r in meta),
                   g_median=meta[0].get('g_median'),tmag=meta[0].get('tmag'),gaia_period_days=meta[0].get('period_dr4_d'),match_status=meta[0].get('status'))
    def fail():
        f=a.last_failure or {}; row.update(status='FAILED',failure_stage=f.get('stage','unknown'),error_type=f.get('code','unknown'),exception_type=f.get('exception_type',''),error_message=f.get('message',''),failure_file=f.get('file'),failure_function=f.get('function'),failure_line=f.get('line'),failed_method=f.get('method'),failed_family=f.get('family'),suggestion=f.get('suggestion'))
    def skip(stages):
        for stage in stages: a.emit(tic,stage,'SKIP',message='Upstream baseline failure')
    stages=['03_download_clean','04_period','05_flatten','05b_separate','05c_eclipse_plot','06_timing','07_oc','08_oc_plot','09_pdf']
    def stop():
        fail(); skip(stages[stages.index(row['failure_stage'])+1:] if row['failure_stage'] in stages else []); a.targets.append(row)
    if archive_probe:
        def probe():
            import lightkurve as lk
            s=lk.search_lightcurve(tic,mission='TESS'); tab=s.table
            for r in tab:
                a.archive.append(dict(tic=tic,**{c:_jsonable(r[c]) for c in ('author','mission','exptime','productFilename','t_min','t_max','target_name','distance') if c in tab.colnames}))
            return dict(n=len(tab),authors=sorted(set(map(str,tab['author']))) if len(tab) and 'author' in tab.colnames else [])
        ok,arch=a.run(tic,'02_archive_probe',probe,default_code='ARCHIVE_QUERY_FAILED')
        if ok:
            row['archive_products']=arch['n']; row['archive_authors']=';'.join(arch['authors'])
            if not set(arch['authors'])&{'QLP','SPOC','TESS-SPOC'}: a.emit(tic,'02_archive_probe','WARN','NO_ARCHIVED_QLP_SPOC','Search returned no QLP/SPOC/TESS-SPOC products; not proof of absent image coverage',details=arch)
    else: a.emit(tic,'02_archive_probe','SKIP',message='Disabled')
    def download():
        lc=loader(tic,quality,sector_bounds=bounds)
        return lc,inspect_lc(a,tic,'03_download_clean',lc)
    ok,d=a.run(tic,'03_download_clean',download,default_code='DOWNLOAD_FAILED')
    log=(a.root/a.last_log).read_text(errors='replace'); row['source']=_source_from_log(log)
    if row['source']=='eleanor_attempted': a.emit(tic,'03_download_clean','WARN','ELEANOR_FALLBACK','Pipeline log indicates an eleanor attempt; confirm actual product from log')
    failed_sectors=re.findall(r'eleanor sector\s+(\d+)\s+failed[^\n]*',log,re.I)
    for s in failed_sectors: a.emit(tic,'03_download_clean','WARN','ELEANOR_SECTOR_FAILED',f'Sector {s} failed; inspect download log')
    row['eleanor_failed_sectors']=';'.join(failed_sectors)
    found=re.findall(r'Found star in Sector\(s\)\s+([0-9 ]+)',log,re.I)
    row['eleanor_identified_sectors']=';'.join(found[-1].split()) if found else ''
    if not ok: stop(); return
    lc,lcm=d; row.update(n_clean=lcm['n'],sectors=';'.join(lcm['sectors']),n_sectors=len(lcm['sectors']),baseline_days=lcm['baseline_days'])
    if len(lcm['sectors'])<3: a.emit(tic,'03_download_clean','WARN','SPARSE_COVERAGE','Fewer than three loaded sectors (screening flag, not a rejection)',details={'sectors':lcm['sectors'],'baseline_days':lcm['baseline_days']})
    def period():
        p,res=periods.find_orbital_period(tic,lc)
        return p,res,inspect_period(a,tic,'04_period',p,res,row.get('gaia_period_days'))
    ok,r=a.run(tic,'04_period',period,default_code='PERIOD_NOT_FOUND')
    if not ok: stop(); return
    p,res,pm=r; row.update(p_tls_days=float(p),tls_epoch=pm['epoch'],tls_duration_days=pm['duration_days'])
    def flatten():
        flat,t0,phased,of=periods.prepare_flat_lc(tic,lc,p,res)
        m=inspect_lc(a,tic,'05_flatten',flat)
        before={x['sector']:x for x in lcm['sector_metrics']}
        for z in m['sector_metrics']:
            b=before.get(z['sector'],{}); v=max(abs(z.get('min',0)-1),abs(z.get('max',1)-1)); w=max(abs(b.get('min',1)-1),abs(b.get('max',1)-1),.001)
            if v>5 and v/w>10: a.emit(tic,'05_flatten','WARN','FLATTEN_AMPLIFIES_FLUX',f"Sector {z['sector']}: max absolute deviation from unity increased >10x",details={'before':b,'after':z})
        return flat,t0,phased,of,m
    ok,r=a.run(tic,'05_flatten',flatten,default_code='FLATTEN_FAILED')
    if not ok: stop(); return
    flat,t0,phased,of,fm=r; row.update(n_flat=fm['n'],flat_sectors=';'.join(fm['sectors']))
    def separate():
        e=periods.separate_eclipses(tic,flat,phased,p,t0,of)
        if not isinstance(e,dict): raise StageFailure('ECLIPSE_SEPARATION_FAILED','separate_eclipses returned None or non-dictionary')
        if not all(_valid_period(e[k]) for k in ('P_primary','P_secondary')): raise StageFailure('ECLIPSE_SEPARATION_FAILED','Nonpositive/nonfinite primary or secondary period')
        for name,key,curve in [('primary','primary_xlims','lc_nonprimary'),('secondary','secondary_xlims','lc_nonsecondary')]:
            lo,hi=map(_num,e[key]); v=_stats(e[curve].flux); masked=1-v['finite']/v['n'] if v['n'] else 1
            a.emit(tic,'05b_separate','INFO','MASK_METRICS',details=dict(family=name,minimum_phase=lo,maximum_phase=hi,masked_fraction=masked,remaining_flux=v['finite']))
            # Descriptive depth from phase bins, not a detection significance.
            curve_e=e['phased_'+name]; phase=_arr(curve_e.time); flux=_arr(curve_e.flux); good=np.isfinite(phase)&np.isfinite(flux)
            if good.sum()>=20:
                bins=np.linspace(-.5,.5,101); idx=np.clip(np.digitize(phase[good],bins)-1,0,99); f=flux[good]
                med=np.array([np.median(f[idx==k]) if np.sum(idx==k)>=3 else np.nan for k in range(100)])
                if np.isfinite(med).sum()>=5:
                    base=float(np.nanmedian(med)); depth=base-float(np.nanmin(med)); ratio=depth/abs(base) if base else None
                    a.emit(tic,'05b_separate','INFO','ECLIPSE_DEPTH_PROXY',details={'family':name,'binned_baseline':base,'depth_proxy':depth,'relative_depth_proxy':ratio,'phase_bins':100,'min_points_per_bin':3})
                    if ratio is not None and ratio<.02: a.emit(tic,'05b_separate','WARN','SHALLOW_ECLIPSE',f'{name}: binned depth proxy below 2% (heuristic only)',details={'family':name,'relative_depth_proxy':ratio})
            if masked>.8 or (lo is not None and hi is not None and hi-lo>.8): a.emit(tic,'05b_separate','WARN','ECLIPSE_MASK_WIDE',f'{name} mask removes >80% or spans >0.8 phase',details=dict(lo=lo,hi=hi,masked_fraction=masked))
        return e
    ok,e=a.run(tic,'05b_separate',separate,default_code='ECLIPSE_SEPARATION_FAILED')
    if not ok: stop(); return
    row.update(p_primary_initial_days=float(e['P_primary']),p_secondary_initial_days=float(e['P_secondary']))
    report_fail=[]
    if plots:
        ok,_=a.run(tic,'05c_eclipse_plot',lambda:plotting.plot_subfigures(tic,e['phased_primary'],e['phased_secondary'],e['phased_secondary_on_primary'],e['phased_primary_on_secondary'],e['primary_xlims'],e['secondary_xlims']),default_code='PLOT_FAILED')
        if not ok: report_fail.append('05c_eclipse_plot')
    else: a.emit(tic,'05c_eclipse_plot','SKIP',message='Disabled')
    def compute_times(ms,attempt):
        arrays,actual=timing.compute_eclipse_times(tic,e,epoch_width=epoch_width,methods=ms)
        actual=list(actual)
        if not actual or len(arrays)!=4 or any(len(v)!=len(actual) for v in arrays): raise StageFailure('TIMING_FAILED','Missing or inconsistent timing arrays/methods')
        missing=set(ms)-set(actual)
        if missing: a.emit(tic,'06_timing','WARN','TIMING_METHOD_MISSING',f'Requested methods not returned: {sorted(missing)}',attempt)
        inspect_times(a,tic,attempt,arrays,actual,(e['P_primary'],e['P_secondary']))
        try:
            save_dir=a.root/'timing_arrays'/tic.replace(' ','_'); save_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(save_dir/(attempt+'.npz'), methods=np.asarray(actual,dtype=str), **{f'{label}_{m}':_arr(v[i]) for label,v in zip(('obs_pri','obs_sec','err_pri','err_sec'),arrays) for i,m in enumerate(actual)})
        except Exception as exc:   # our own bookkeeping: report it, never fail the pipeline stage for it
            a.emit(tic,'06_timing','WARN','INTERNAL_DIAGNOSTIC_FAILED',f'Could not save timing arrays: {type(exc).__name__}: {exc}',attempt)
        return arrays,actual
    def compute_oc(arrays,ms):
        kw={} if single is None else {'get_single_best_method':single}
        oc=timing.compute_oc_and_best_period(tic,*arrays,e['P_primary'],e['P_secondary'],ms,**kw)
        return oc,validate_oc(oc,ms)
    ok,r=a.run(tic,'06_timing',lambda:compute_times(methods,'baseline'),default_code='TIMING_FAILED')
    baseline_arrays=None; actual=None; numerical_ok=False
    if ok:
        baseline_arrays,actual=r
        ok2,out=a.run(tic,'07_oc',lambda:compute_oc(baseline_arrays,actual),default_code='OC_FAILED')
        if ok2:
            oc,metrics=out; row.update(metrics); numerical_ok=True
        else: fail()
    else:
        fail(); a.emit(tic,'07_oc','SKIP',message='Timing failed')
    if not numerical_ok:
        if isolate and len(methods)>1:
            passed=[]
            # Preserve baseline output directory and avoid overwriting its diagnostics.
            from EBP_sweep import config
            original_dir=config.OUTPUT_DIR
            try:
                for method in methods:
                    attempt='isolated_'+method
                    config.OUTPUT_DIR=str(a.root/'isolated_methods'/tic.replace(' ','_')/method)
                    if baseline_arrays is not None and method in actual:
                        # O-C may read auxiliary products generated by timing. Copy
                        # only this target's baseline directory into the isolated run.
                        shutil.copytree(original_dir,config.OUTPUT_DIR,dirs_exist_ok=True)
                        idx=actual.index(method); arr=tuple([v[idx]] for v in baseline_arrays); ms=[method]
                        a.emit(tic,'06_timing','INFO','REUSE_BASELINE_TIMINGS','Reuse exact original timing arrays (no refit)',attempt)
                    else:
                        Path(config.OUTPUT_DIR).mkdir(parents=True,exist_ok=True)
                        ok_i,r_i=a.run(tic,'06_timing',lambda m=method:compute_times([m],'isolated_'+m),attempt,default_code='TIMING_FAILED')
                        if not ok_i: continue
                        arr,ms=r_i
                    ok_i,out_i=a.run(tic,'07_oc',lambda arr=arr,ms=ms:compute_oc(arr,ms),attempt,default_code='OC_FAILED')
                    if ok_i:
                        passed.append(method); a.emit(tic,'07_oc','INFO','ISOLATED_OC_METRICS',attempt=attempt,details=out_i[1])
            finally: config.OUTPUT_DIR=original_dir
            row['isolated_oc_passed']=';'.join(passed)
        skip(['08_oc_plot','09_pdf']); row['reporting_failures']=';'.join(report_fail); a.targets.append(row); return
    i=metrics['bi_pri']; j=metrics['bi_sec']; op,os,ep,es=baseline_arrays
    if plots:
        ok,_=a.run(tic,'08_oc_plot',lambda:plotting.plot_best_oc(tic,op[i],os[j],oc['OC_pri_corr'],oc['OC_sec_corr'],[v*1440 for v in ep[i]],[v*1440 for v in es[j]]),default_code='PLOT_FAILED')
        if not ok: report_fail.append('08_oc_plot')
    else: a.emit(tic,'08_oc_plot','SKIP',message='Disabled')
    if pdf:
        def make_pdf_stage():
            buf=io.StringIO()
            with contextlib.redirect_stdout(Tee(sys.stdout,buf,True)):    # still reaches the stage log
                reporting.create_DV_summary_pdf(tic,oc['P_primary_new'],oc['pri_uncerts'][i],oc['P_secondary_new'],oc['sec_uncerts'][j],flat,actual[i],actual[j],oc['pri_stds'][i],oc['sec_stds'][j])
            text=buf.getvalue()
            # create_DV_summary_pdf retries 3 times and only PRINTS its failure; it never raises
            bad=re.findall(r'create_DV_summary_pdf:[^\n]*(?:Failed to create PDF|Attempt \d+ failed)[^\n]*',text)
            if re.search(r'Failed to create PDF',text): raise StageFailure('REPORT_FAILED','create_DV_summary_pdf swallowed its own error: '+bad[-2 if len(bad)>1 else -1])
            try:
                import EBP_sweep.config as _c
                expected=Path(_c.fig_path(_c.FIG_DVSUMMARY_DIR))/f"TIC{tic[4:]}_dv_wErr.pdf"
                if not expected.exists(): raise StageFailure('REPORT_FAILED',f'No PDF was written at {expected}')
            except (AttributeError,ImportError): pass
        ok,_=a.run(tic,'09_pdf',make_pdf_stage,default_code='REPORT_FAILED')
        if not ok: report_fail.append('09_pdf')
    else: a.emit(tic,'09_pdf','SKIP',message='Disabled')
    row['status']='NUMERICAL_PASS_REPORT_FAILED' if report_fail else 'PASS'; row['reporting_failures']=';'.join(report_fail); a.targets.append(row)
