"""Rank-0-only progress, called AFTER an existing iteration measurement closes.

No torch/NVML/distributed imports, synchronization, device reads, or background
threads. Flushed file/stdout I/O has off-window CPU cost. Untimed warmups carry
null metrics rather than introducing measurement operations into the replay.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
import math
import numbers
import os
from pathlib import Path
import sys
import threading

FIELDS=('ts_utc','suite','world_size','cell','arm','iter','phase','T_iter_ms','E_iter_j',
        'B_gpu_s','cw_wait_ms','targets_mhz','forecast_T_ms','forecast_E_j','running_n',
        'running_mean_T_ms','running_mean_E_j','running_dT_vs_Base_pct','running_dE_vs_Base_pct',
        'anomaly_flag','anomaly_reason')


class _Mean:
    __slots__=('n','t','e')
    def __init__(self):
        self.n,self.t,self.e=0,0.,0.
    def add(self,t,e):
        self.n+=1
        self.t+=(t-self.t)/self.n
        self.e+=(e-self.e)/self.n


def _number(value,name):
    if value is None:
        return None
    if isinstance(value,bool) or not isinstance(value,numbers.Real):
        raise TypeError(name+' must be a number or None')
    return float(value)


def _int(value,name):
    if isinstance(value,bool) or not isinstance(value,numbers.Integral):
        raise ValueError(name+' must be an integer')
    return int(value)


def _safe(value):
    if isinstance(value,bool):
        return value
    if isinstance(value,numbers.Integral):
        return int(value)
    if isinstance(value,numbers.Real):
        fv=float(value)
        return None if not math.isfinite(fv) else fv
    if isinstance(value,dict):
        return {k:_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_safe(v) for v in value]
    return value


def _text(value):
    return str(value).replace('\r','\\r').replace('\n','\\n')


def _fmt(value,suffix=''):
    return 'n/a' if value is None else f'{value:.3f}{suffix}'


class IterProgressLogger:
    def __init__(self,path,*,rank,suite,world_size,warmup_iters=10,measured_iters=50,
                 base_arm_names=('Base','base','Native','native','ND_C'),
                 fsync_every=0,fsync_on_anomaly=False,stream=None,fail_open=True):
        self.rank=rank
        self.disabled=rank!=0
        self.fail_open=bool(fail_open)
        self._file=None
        self._warned=False
        self._reported_error=None
        self._lock=threading.RLock()
        self.context={}
        if self.disabled:
            return
        try:
            if not isinstance(suite,str) or not suite:
                raise ValueError('nonempty suite required')
            world_size=_int(world_size,'world_size')
            if world_size<=0:
                raise ValueError('positive world_size required')
            warmup_iters=_int(warmup_iters,'warmup_iters')
            measured_iters=_int(measured_iters,'measured_iters')
            fsync_every=_int(fsync_every,'fsync_every')
            if any(n<0 for n in (warmup_iters,measured_iters,fsync_every)):
                raise ValueError('nonnegative integer iteration/fsync counts required')
            self.path=Path(path)
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self._file=open(self.path,'a',encoding='utf-8',buffering=1)
            self.suite,self.world_size=suite,world_size
            self.warmup_iters,self.measured_iters=warmup_iters,measured_iters
            self.base_arm_names=frozenset(base_arm_names)
            self.fsync_every,self.fsync_on_anomaly=fsync_every,fsync_on_anomaly
            self.stream=sys.stdout if stream is None else stream
            self._states,self._baselines={},{}
            self._lines=0
        except Exception as failure:
            if not self.fail_open:
                raise
            self._warn_once('init',failure)
            self.disabled=True

    def _warn_once(self,where,failure):
        if self._warned:
            return
        self._warned=True
        try:
            print(f'[ITER] fail-open logger degraded ({where}): {_text(failure)}',file=sys.stderr,flush=True)
        except Exception:
            pass

    def set_context(self,**context):
        """Set crash context before a window; performs no I/O or device operation."""
        if not self.disabled:
            self.context=context

    def record(self,*,cell,arm,iter,phase=None,T_iter_ms=None,E_iter_j=None,B_gpu_s=None,
               cw_wait_ms=None,targets_mhz=None,forecast_T_ms=None,forecast_E_j=None,error=None,
               measurement_status=None,_event=None):
        if self.disabled:
            return None
        try:
            return self._record_impl(cell=cell,arm=arm,iter=iter,phase=phase,
                T_iter_ms=T_iter_ms,E_iter_j=E_iter_j,B_gpu_s=B_gpu_s,cw_wait_ms=cw_wait_ms,
                targets_mhz=targets_mhz,forecast_T_ms=forecast_T_ms,forecast_E_j=forecast_E_j,
                error=error,measurement_status=measurement_status,_event=_event)
        except Exception as failure:
            if not self.fail_open:
                raise
            self._warn_once('record',failure)
            return None

    def _record_impl(self,*,cell,arm,iter,phase=None,T_iter_ms=None,E_iter_j=None,B_gpu_s=None,
                     cw_wait_ms=None,targets_mhz=None,forecast_T_ms=None,forecast_E_j=None,error=None,
                     measurement_status=None,_event=None):
        if not isinstance(cell,str) or not cell or not isinstance(arm,str) or not arm:
            raise ValueError('nonempty cell and arm required')
        if iter is not None:
            iter=_int(iter,'iter')
            if iter<0:
                raise ValueError('nonnegative integer iteration required')
        if _event is None:
            if iter is None:
                raise ValueError('iteration required for non-event record')
            if phase is None:
                phase='warmup' if iter<self.warmup_iters else 'measured'
            else:
                norm='measured' if phase=='measure' else phase
                if norm not in ('warmup','measured'):
                    raise ValueError('unsupported phase: '+str(phase))
                if iter<self.warmup_iters+self.measured_iters:
                    inferred='warmup' if iter<self.warmup_iters else 'measured'
                    if norm!=inferred:
                        raise ValueError('phase disagrees with iteration index')
                phase=norm
        else:
            phase=phase or 'event'
        t,e,b,cw,ft,fe=(_number(v,n) for v,n in zip(
            (T_iter_ms,E_iter_j,B_gpu_s,cw_wait_ms,forecast_T_ms,forecast_E_j),
            ('T_iter_ms','E_iter_j','B_gpu_s','cw_wait_ms','forecast_T_ms','forecast_E_j')))
        with self._lock:
            if self._file is None:
                raise ValueError('progress logger is closed')
            key=(self.suite,self.world_size,cell)
            state=self._states.setdefault((*key,arm),_Mean())
            baseline=self._baselines.setdefault(key,_Mean())
            reasons=[]
            for name,value,positive in (('T_iter_ms',t,True),('E_iter_j',e,True),('B_gpu_s',b,False),('cw_wait_ms',cw,False)):
                if value is None:
                    if phase=='measured' and name in ('T_iter_ms','E_iter_j'):
                        reasons.append('missing '+name)
                elif not math.isfinite(value):
                    reasons.append('nonfinite '+name)
                elif value<0 or positive and value==0:
                    reasons.append('nonpositive '+name if positive else 'negative '+name)
            if t is not None and math.isfinite(t):
                if ft is not None and math.isfinite(ft) and ft>0 and t>1.5*ft:
                    reasons.append('time>1.5x_forecast')
                # Compare against the PREVIOUS three or more valid measured samples.
                if phase=='measured' and state.n>=3 and t>2.*state.t:
                    reasons.append('time>2x_running_mean')
            if cw is not None and math.isfinite(cw) and cw>5.:
                reasons.append('cw_wait>5ms')
            if error is not None:
                reasons.append('error='+_text(error)[:400])
            valid=all(v is not None and math.isfinite(v) and v>0 for v in (t,e))
            if phase=='measured' and _event is None and valid:
                state.add(t,e)
                if arm in self.base_arm_names:
                    baseline.add(t,e)
            dt=de=None
            if phase=='measured' and _event is None and state.n and baseline.n:
                dt=100*(state.t/baseline.t-1)
                de=100*(state.e/baseline.e-1)
            row=dict(ts_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z'),
                suite=self.suite,world_size=self.world_size,cell=cell,arm=arm,iter=iter,phase=phase,
                T_iter_ms=t,E_iter_j=e,B_gpu_s=b,cw_wait_ms=cw,targets_mhz=targets_mhz,
                forecast_T_ms=ft,forecast_E_j=fe,running_n=state.n,
                running_mean_T_ms=state.t if state.n else None,running_mean_E_j=state.e if state.n else None,
                running_dT_vs_Base_pct=dt,running_dE_vs_Base_pct=de,
                anomaly_flag=bool(reasons),anomaly_reason=';'.join(reasons) if reasons else None)
            if measurement_status:
                row['measurement_status']=measurement_status
            if _event:
                row['event']=_event
            row=_safe(row)
            # Build the complete payload before writing.
            payload=json.dumps(row,allow_nan=False,separators=(',',':'),default=str)+'\n'
            self._file.write(payload)
            self._file.flush()
            self._lines+=1
            if self.fsync_every and self._lines%self.fsync_every==0 or self.fsync_on_anomaly and reasons:
                os.fsync(self._file.fileno())
            final=max(self.warmup_iters+self.measured_iters-1,iter if iter is not None else 0)
            text=(f'[ITER] suite={_text(self.suite)} world={self.world_size} cell={_text(cell)} arm={_text(arm)} '
                  f'iter={iter}/{final} {phase} T={_fmt(row["T_iter_ms"],"ms")} E={_fmt(row["E_iter_j"],"J")} '
                  f'B={_fmt(row["B_gpu_s"],"s")} run_mean=({_fmt(row["running_mean_T_ms"],"ms")},'
                  f'{_fmt(row["running_mean_E_j"],"J")}) vsBase=({_fmt(dt,"%")},{_fmt(de,"%")})')
            if reasons:
                text+=' ANOM='+_text(row['anomaly_reason'])
            print(text,file=self.stream,flush=True)
            return row

    def record_event(self,event,*,cell='startup',arm='event',iter=None,error=None,**kwargs):
        if self.disabled:
            return None
        return self.record(cell=cell,arm=arm,iter=iter,error=error,_event=event,**kwargs)

    def record_error(self,error,**kwargs):
        return self.record_event('error',error=error,**kwargs)

    def error_preserving_exception(self,error,**kwargs):
        """Best effort only for I/O faults while an original exception is active."""
        if self.disabled or error is self._reported_error:
            return None
        self._reported_error=error
        try:
            return self.record_error(error,**(kwargs or self.context))
        except Exception as failure:
            self._warn_once('error_preserving_exception',failure)
            return None

    def close(self):
        if self.disabled:
            return
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except Exception as failure:
                    self._file=None
                    if not self.fail_open:
                        raise
                    self._warn_once('close',failure)
                    return
                self._file=None

    def __enter__(self):
        return self

    def __exit__(self,kind,error,tb):
        if error is not None:
            self.error_preserving_exception(error)
        try:
            self.close()
        except OSError:
            if error is None and not self.fail_open:
                raise
            try:
                print('[ITER] progress close failed during exception teardown',file=sys.stderr,flush=True)
            except Exception:
                pass
        return False


def record_flexsp(logger,cell,arm,row,*,records=None,bubble=None):
    """Only already-completed rank records; unmetered warmups add no reads."""
    if logger is None or logger.disabled:
        return None
    forecast=row[arm].get('forecast',{})
    if records is None:
        return logger.record(cell=cell,arm=arm,iter=row['iter'],targets_mhz=[0]*logger.world_size,
            forecast_T_ms=forecast.get('T_ms'),forecast_E_j=forecast.get('E_j'),measurement_status='unmetered_warmup')
    return logger.record(cell=cell,arm=arm,iter=row['iter'],T_iter_ms=bubble['T_iter_ms'],
        E_iter_j=math.fsum(r['joules'] for r in records),B_gpu_s=bubble['bubble_gpu_s'],
        cw_wait_ms=max(bubble['cw_wait_ms']),targets_mhz=[r['target_sm_mhz'] for r in records],
        forecast_T_ms=forecast.get('T_ms'),forecast_E_j=forecast.get('E_j'))
