"""Independent prediction audit and complete descriptive comparisons."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'round3';RES=OUT/'results'
COLS=['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    df=pd.read_csv(RES/'test_per_run.csv')
    assert len(df)==72 and sum(df.kind=='rcf')==60 and sum(df.kind=='ridge')==8 and sum(df.kind=='naive')==4
    freeze=read(RES/'frozen_evaluation.json')
    for name,value in freeze['source_sha256'].items():assert sha(ROOT/name)==value
    assert freeze['test_used_for_selection'] is False
    assert read(ROOT/'round2/results/independent_audit.json')['status']=='PASS'
    gr=pd.read_csv(RES/'group_per_run.csv');cr=pd.read_csv(RES/'channel_per_run.csv');hr=pd.read_csv(RES/'horizon_per_run.csv')
    assert len(gr)==216 and len(cr)==504 and len(hr)==15552
    checks=[];cycles=[];files=[]
    for i,r in df.iterrows():
        ds,h,mid=r.dataset,int(r.horizon),r.model_id
        base=OUT/'predictions'/ds/f'H{h}'
        pp=ROOT/r.prediction_path
        y=np.load(base/'targets.npy',mmap_mode='r')
        pred=np.load(pp,mmap_mode='r')
        origins=np.load(base/'origins.npy');groups=np.load(base/'group_ids.npy')
        assert pred.shape==y.shape==(2545 if h==336 else 2785,h,7)
        assert origins[0]==11520 and origins[-1]+h==14400 and (np.diff(origins)==1).all()
        assert np.isfinite(pred).all() and pred.dtype==np.float32
        sums=np.zeros(2);gs=np.zeros((3,2));cs=np.zeros((7,2));hs=np.zeros((h,2));ns=np.zeros(3,int)
        windows=[]
        for start in range(0,len(y),41):
            e=(pred[start:start+41]-y[start:start+41]).astype(np.float64)
            sq=e*e;ab=abs(e)
            sums+=[sq.sum(),ab.sum()]
            cs[:,0]+=sq.sum((0,1));cs[:,1]+=ab.sum((0,1))
            hs[:,0]+=sq.sum((0,2));hs[:,1]+=ab.sum((0,2))
            windows.extend(zip(sq.mean((1,2)),ab.mean((1,2))))
            for g in range(3):
                mask=groups[start:start+41]==g
                gs[g,0]+=sq[mask].sum();gs[g,1]+=ab[mask].sum();ns[g]+=mask.sum()
        mse,mae=sums/y.size
        assert abs(mse-r.test_mse)<1e-12 and abs(mae-r.test_mae)<1e-12
        def filt(t):
            mask=(t.dataset==ds)&(t.horizon==h)&(t.model_id==mid)
            mask&=t.seed.isna() if pd.isna(r.seed) else t.seed==r.seed
            return t[mask]
        gg=filt(gr).set_index('group').loc[['low','medium','high']]
        cc=filt(cr).set_index('channel').loc[COLS];hh=filt(hr).sort_values('step')
        assert np.array_equal(gg.n,ns)
        for actual,expected in [(gg[['mse','mae']],gs/(ns[:,None]*h*7)),
                                (cc[['mse','mae']],cs/(len(y)*h)),(hh[['mse','mae']],hs/(len(y)*7))]:
            assert np.allclose(actual,expected,rtol=1e-12,atol=1e-12)
        w=pd.read_csv(pp.parent/'window_metrics.csv')
        assert np.array_equal(w.origin,origins)
        assert np.allclose(w[['mse','mae']],windows,rtol=1e-12,atol=1e-12)
        if r.kind=='rcf':
            folder=(ROOT/r.checkpoint).parent
            hist=pd.read_csv(folder/'history.csv')
            assert not any('test' in c for c in hist.columns)
            assert int(hist.loc[hist.val_mse.idxmin(),'epoch'])==int(r.best_epoch)
            assert abs(hist.val_mse.min()-r.best_val_mse)<1e-12
            lr=[.005]+[.005*.5**(e-2) for e in range(2,len(hist)+1)]
            assert np.allclose(hist.lr,lr,rtol=0,atol=1e-16)
            assert (hist.steps==({96:8209,336:7969}[h]//32)).all()
            q=np.load(pp.parent/'cycle_template.npy')
            assert q.shape==(24,7) and np.isfinite(q).all()
            if mid in ['R0','R1','RN']:assert abs(q.mean(0)).max()<1e-6
            for c,col in enumerate(COLS):
                cycles.append(dict(dataset=ds,horizon=h,model_id=mid,seed=int(r.seed),channel=col,
                     mean=float(q[:,c].mean()),std_phase=float(q[:,c].std()),range_phase=float(np.ptp(q[:,c]))))
        checks.append(dict(dataset=ds,horizon=h,model_id=mid,seed=None if pd.isna(r.seed) else int(r.seed),
                           mse_recomputed=float(mse),mae_recomputed=float(mae),passed=True))
        files.append(dict(path=str(pp.relative_to(ROOT)),bytes=pp.stat().st_size,sha256=sha(pp)))
        print('AUDITED',i+1,'/72',ds,h,mid,flush=True)
    candidates=pd.read_csv(RES/'ridge_candidate_validation.csv')
    selected=pd.read_csv(RES/'ridge_selected_validation.csv')
    assert len(candidates)==48 and not any('test' in c for c in candidates.columns)
    assert candidates.normal_equation_relative_residual.max()<1e-10
    ridgechecks=[]
    for _,r in selected[selected.kind=='ridge'].iterrows():
        group=candidates[(candidates.dataset==r.dataset)&(candidates.horizon==r.horizon)&(candidates.model_id==r.model_id)]
        assert len(group)==6 and float(group.best_val_mse.min())==float(r.best_val_mse)
        assert float(group.loc[group.best_val_mse.idxmin(),'selected_lambda'])==float(r.selected_lambda)
        stat=np.load(OUT/'runs/ridge'/r.dataset/f'H{int(r.horizon)}'/'training_statistics.npz')
        gram,cross,muf,muv,m=[stat[k] for k in ['gram','cross','mean_f','mean_v','n_samples']]
        state=torch.load(ROOT/r.checkpoint,map_location='cpu',weights_only=False)['state_dict']
        B,b=state['B'].numpy(),state['b'].numpy()
        B0=np.zeros_like(B)
        if r.model_id=='LP':B0[312+np.arange(int(r.horizon))%24,np.arange(int(r.horizon))]=1
        a=gram+int(m)*r.selected_lambda*np.eye(336);rhs=cross+int(m)*r.selected_lambda*B0
        residual=float(np.linalg.norm(a@B-rhs)/(np.linalg.norm(rhs)+1e-30))
        assert residual<1e-10 and np.allclose(b,muv-muf@B,rtol=1e-12,atol=1e-12)
        assert np.count_nonzero(gram[-1])==0 and np.count_nonzero(cross[-1])==0 and muf[-1]==0
        ridgechecks.append(dict(dataset=r.dataset,horizon=int(r.horizon),model_id=r.model_id,
              selected_lambda=float(r.selected_lambda),independent_numpy_stationarity=residual,
              norm_B=float(np.linalg.norm(B)),norm_distance_to_prior=float(np.linalg.norm(B-B0))))
    stats=pd.read_csv(RES/'ridge_training_statistics.csv')
    assert (stats.max_target_row==8639).all()
    assert np.array_equal(stats.n_channel_samples,stats.n_windows*7)
    log=(OUT/'logs/all.log').read_text()
    assert log.index('RECOMMENDATION 2 COMPLETE')<log.index('RIDGE ETTh1')
    assert log.index('RECOMMENDATION 3 COMPLETE')<log.index('ALL NEW CHOICES FROZEN')<log.index('TEST ETTh1')
    assert read(OUT/'evidence/implementation_checks.json')['status']=='PASS'
    assert read(OUT/'evidence/protocol_replay.json')['status']=='PASS'
    pd.DataFrame(cycles).to_csv(RES/'cycle_template_statistics.csv',index=False)
    pd.DataFrame(ridgechecks).to_csv(RES/'ridge_solution_audit.csv',index=False)
    pd.DataFrame(files).to_csv(RES/'prediction_sha256.csv',index=False)
    dump(RES/'independent_audit.json',dict(status='PASS',n_new_forecast_runs=72,n_rcf_fits=60,
        n_ridge_candidates=48,n_selected_ridge=8,n_naive=4,
        full_predictions_recomputed=checks,all_group_channel_horizon_window_metrics_verified=True,
        selected_ridge_numpy_equations_verified=True,ridge_selection_validation_only=True,
        train_target_boundary_verified=True,source_hashes_verified=True,
        execution_order_and_test_freeze_verified=True,old_predictions_reused_from_round2_audit=True,
        protocol_replay='frozen-zero RCF exactly reproduces original DLinear epochs and weights'))
    return df

def aggregate(df):
    old=pd.read_csv(ROOT/'round2/results/test_per_run.csv')
    old['kind']='sgd';old['selected_lambda']=np.nan;old['result_source']='round2'
    df['result_source']='round3'
    allrows=pd.concat([old,df],ignore_index=True,sort=False)
    assert len(allrows)==144
    allrows.to_csv(RES/'comparison_per_run.csv',index=False)
    keys=['dataset','horizon','model_id']
    summary=allrows.groupby(keys,sort=False).agg(
        mse_mean=('test_mse','mean'),mse_std=('test_mse','std'),
        mae_mean=('test_mae','mean'),mae_std=('test_mae','std'),
        n_runs=('test_mse','size'),parameters=('parameters','first'),kind=('kind','first'),
        selected_lambda=('selected_lambda','first'),val_mse_mean=('best_val_mse','mean')).reset_index()
    summary.to_csv(RES/'comparison_summary.csv',index=False)
    pd.DataFrame(summary[summary.model_id.isin(['R0','R1','RN','CY','CV','LZ','LP','P24'])]).to_csv(RES/'test_summary.csv',index=False)
    pairs=[];det=[]
    for (ds,h),g in allrows.groupby(['dataset','horizon']):
        for target,ref in [('R0','C0'),('R1','C1'),('RN','N'),('R1','RN'),('R1','S'),
                           ('RN','S'),('R1','CY'),('R1','CV'),('CV','CY'),('CV','N')]:
            a=g[g.model_id==target].set_index('seed').sort_index()
            b=g[g.model_id==ref].set_index('seed').sort_index()
            delta=b.test_mse-a.test_mse
            pairs.append(dict(dataset=ds,horizon=int(h),target=target,reference=ref,
               target_mse=float(a.test_mse.mean()),reference_mse=float(b.test_mse.mean()),
               relative_mse_reduction_percent=float(100*delta.mean()/b.test_mse.mean()),
               delta_seed2021=float(delta.loc[2021]),delta_seed2022=float(delta.loc[2022]),
               delta_seed2023=float(delta.loc[2023]),wins=int((delta>0).sum()),all_three_positive=bool((delta>0).all()),
               relative_mae_reduction_percent=float(100*(b.test_mae.mean()-a.test_mae.mean())/b.test_mae.mean())))
        for target in ['LZ','LP']:
            a=g[g.model_id==target].iloc[0]
            for ref in (['N','S','CV','C1'] if target=='LZ' else ['LZ','N','S','CV','C1']):
                b=g[g.model_id==ref]
                det.append(dict(dataset=ds,horizon=int(h),target=target,reference=ref,
                    target_mse=float(a.test_mse),reference_mse_mean=float(b.test_mse.mean()),
                    relative_mse_reduction_percent=float(100*(b.test_mse.mean()-a.test_mse)/b.test_mse.mean()),
                    n_reference_runs=len(b),reference_min=float(b.test_mse.min()),reference_max=float(b.test_mse.max()),
                    lower_than_every_reference_run=bool((a.test_mse<b.test_mse).all()),
                    relative_mae_reduction_percent=float(100*(b.test_mae.mean()-a.test_mae)/b.test_mae.mean())))
    pd.DataFrame(pairs).to_csv(RES/'rcf_paired_comparisons.csv',index=False)
    pd.DataFrame(det).to_csv(RES/'ridge_descriptive_comparisons.csv',index=False)
    for kind,dim in [('group','group'),('channel','channel'),('horizon','step')]:
        a=pd.read_csv(ROOT/'round2/results'/f'{kind}_per_run.csv')
        b=pd.read_csv(RES/f'{kind}_per_run.csv')
        x=pd.concat([a,b],ignore_index=True,sort=False)
        agg=x.groupby(keys+[dim],sort=False).agg(
             mse_mean=('mse','mean'),mse_std=('mse','std'),mae_mean=('mae','mean'),mae_std=('mae','std')).reset_index()
        if kind=='group':
            ns=x.groupby(keys+[dim],sort=False).n.first().reset_index()
            agg=agg.merge(ns,on=keys+[dim],validate='one_to_one')
        agg.to_csv(RES/f'{kind}_comparison_summary.csv',index=False)
    histories=[]
    for _,r in df[df.kind=='rcf'].iterrows():
        x=pd.read_csv((ROOT/r.checkpoint).parent/'history.csv')
        for k in ['dataset','horizon','model_id','seed']:x[k]=r[k]
        histories.append(x)
    pd.concat(histories,ignore_index=True).to_csv(RES/'all_rcf_epoch_history.csv',index=False)
    print(summary[['dataset','horizon','model_id','mse_mean','mse_std','mae_mean','n_runs','selected_lambda']].to_string(index=False),flush=True)
    print('RCF MECHANISM',pd.DataFrame(pairs).to_string(index=False),flush=True)
    print('RIDGE COMPARISONS',pd.DataFrame(det).to_string(index=False),flush=True)

if __name__=='__main__':
    df=audit()
    aggregate(df)
    print('ROUND3 INDEPENDENT AUDIT AND ALL COMPARISONS COMPLETE',flush=True)
