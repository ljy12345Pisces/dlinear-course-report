"""Independent CPU audit and descriptive summaries; never trains or selects."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'round2'
RES=OUT/'results'
IDS=['C0','C1','C2','C3','N','S']
COLS=['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']

def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def audit(df):
    assert len(df)==72 and not df.duplicated(['dataset','horizon','model_id','seed']).any()
    freeze=read(RES/'frozen_evaluation.json')
    assert len(freeze['checkpoints'])==72
    assert sum(not x['reused_training'] for x in freeze['checkpoints'])==60
    for name,digest in freeze['source_sha256'].items():assert sha(ROOT/'src'/name)==digest
    for dataset in ['ETTh1','ETTh2']:
        assert sha(ROOT/'data'/f'{dataset}.csv')==read(OUT/'evidence'/f'{dataset}_data_audit.json')['sha256']
    gr=pd.read_csv(RES/'group_per_run.csv')
    cr=pd.read_csv(RES/'channel_per_run.csv')
    hr=pd.read_csv(RES/'horizon_per_run.csv')
    assert len(gr)==216 and len(cr)==504 and len(hr)==15552
    verified=[];inventory=[]
    for i,r in df.iterrows():
        name,h,mid,seed=r.dataset,int(r.horizon),r.model_id,int(r.seed)
        folder=OUT/'predictions'/name/f'H{h}'
        p=ROOT/r.prediction_path
        y=np.load(folder/'targets.npy',mmap_mode='r')
        pred=np.load(p,mmap_mode='r')
        origins=np.load(folder/'origins.npy')
        groups=np.load(folder/'group_ids.npy')
        assert pred.shape==y.shape==(2545 if h==336 else 2785,h,7)
        assert pred.dtype==y.dtype==np.float32
        assert origins[0]==11520 and origins[-1]+h==14400
        assert np.array_equal(np.diff(origins),np.ones(len(origins)-1))
        assert np.isfinite(pred).all() and np.isfinite(y).all()
        sqsum=0.;absum=0.;gs=np.zeros((3,2));ns=np.zeros(3,int)
        cs=np.zeros((7,2));hs=np.zeros((h,2));window=[]
        for start in range(0,len(y),41):
            e=(pred[start:start+41]-y[start:start+41]).astype(np.float64)
            sq=e*e;ab=abs(e)
            sqsum+=sq.sum();absum+=ab.sum()
            cs[:,0]+=sq.sum((0,1));cs[:,1]+=ab.sum((0,1))
            hs[:,0]+=sq.sum((0,2));hs[:,1]+=ab.sum((0,2))
            window.extend(zip(sq.mean((1,2)),ab.mean((1,2))))
            for g in range(3):
                mask=groups[start:start+41]==g
                gs[g,0]+=sq[mask].sum();gs[g,1]+=ab[mask].sum();ns[g]+=mask.sum()
        mse,mae=sqsum/y.size,absum/y.size
        assert abs(mse-r.test_mse)<1e-12 and abs(mae-r.test_mae)<1e-12
        filt=lambda t:t[(t.dataset==name)&(t.horizon==h)&(t.model_id==mid)&(t.seed==seed)]
        gg=filt(gr).set_index('group').loc[['low','medium','high']]
        cc=filt(cr).set_index('channel').loc[COLS]
        hh=filt(hr).sort_values('step')
        assert (ns>0).all() and np.array_equal(gg.n,ns)
        assert np.allclose(gg[['mse','mae']],gs/(ns[:,None]*h*7),rtol=1e-12,atol=1e-12)
        assert np.allclose(cc[['mse','mae']],cs/(len(y)*h),rtol=1e-12,atol=1e-12)
        assert np.allclose(hh[['mse','mae']],hs/(len(y)*7),rtol=1e-12,atol=1e-12)
        assert abs(np.dot(gg.mse,ns)/len(y)-mse)<1e-12
        w=pd.read_csv(p.parent/'window_metrics.csv')
        assert np.array_equal(w.origin,origins)
        assert np.allclose(w[['mse','mae']],window,rtol=1e-12,atol=1e-12)
        cp=ROOT/r.checkpoint
        hist=pd.read_csv(cp.parent/'history.csv')
        assert not any('test' in c for c in hist.columns)
        assert int(hist.loc[hist.val_mse.idxmin(),'epoch'])==int(r.best_epoch)
        assert abs(hist.val_mse.min()-r.best_val_mse)<1e-12
        lr=[.005]+[.005*.5**(e-2) for e in range(2,len(hist)+1)]
        assert np.allclose(hist.lr,lr,rtol=0,atol=1e-16)
        assert (hist.steps==({96:8209,336:7969}[h]//32)).all()
        if bool(r.reused_training):
            # Build explicit path to avoid relying on dataframe row order.
            old=ROOT/'predictions'/f'H{h}'/f'{dict(C0="B3",N="B2")[mid]}_seed{seed}'/'predictions.npy'
            assert np.array_equal(pred,np.load(old,mmap_mode='r'))
        else:
            config=read(cp.parent/'config.json')
            assert config['source_sha256']==freeze['source_sha256']
        inventory.extend([dict(path=str(z.relative_to(ROOT)),bytes=z.stat().st_size,sha256=sha(z))
                          for z in [p,cp,cp.parent/'history.csv']])
        verified.append(dict(dataset=name,horizon=h,model_id=mid,seed=seed,
                        recomputed_mse=mse,recomputed_mae=mae,passed=True))
        print('AUDITED',i+1,'/72',name,h,mid,seed,flush=True)
    assert read(OUT/'evidence'/'protocol_replay.json')['status']=='PASS'
    assert read(OUT/'evidence'/'implementation_checks.json')['status']=='PASS'
    pd.DataFrame(inventory).to_csv(RES/'artifact_sha256.csv',index=False)
    dump(RES/'independent_audit.json',dict(status='PASS',n_runs=72,
        source_data_hashes_verified=True,source_code_hashes_verified=True,
        train_validation_only_checkpoint_selection=True,lr_steps_verified=True,
        full_predictions_recomputed=verified,window_group_channel_horizon_metrics_verified=True,
        reused_baseline_predictions_exact=12,protocol_replay='all epochs and best weights exactly match',
        note='Audit independently recomputes metrics; it is not 72 independent retrainings.'))

def aggregate(df):
    keys=['dataset','horizon','model_id']
    summary=df.groupby(keys,sort=False).agg(
        mse_mean=('test_mse','mean'),mse_std=('test_mse','std'),
        mae_mean=('test_mae','mean'),mae_std=('test_mae','std'),
        n_seeds=('seed','size'),parameters=('parameters','first'),
        best_epoch_mean=('best_epoch','mean'),epochs_mean=('epochs','mean'),
        train_seconds_mean=('train_seconds','mean'),val_seconds_mean=('val_seconds','mean')).reset_index()
    assert (summary.n_seeds==3).all()
    summary.to_csv(RES/'test_summary.csv',index=False)
    pairs=[];effects=[]
    for (dataset,h),g in df.groupby(['dataset','horizon']):
        v=g.pivot(index='seed',columns='model_id',values='test_mse').sort_index()
        for base in ['C0','C1','C2','N','S']:
            d=v[base]-v.C3
            a=g.set_index(['model_id','seed']).test_mae
            mad=a.loc[base].sort_index()-a.loc['C3'].sort_index()
            pairs.append(dict(dataset=dataset,horizon=int(h),reference=base,target='C3',
                baseline_mse=float(v[base].mean()),c3_mse=float(v.C3.mean()),
                delta_mean=float(d.mean()),delta_sample_sd=float(d.std(ddof=1)),
                relative_mse_reduction_percent=float(100*d.mean()/v[base].mean()),
                delta_seed2021=float(d.loc[2021]),delta_seed2022=float(d.loc[2022]),
                delta_seed2023=float(d.loc[2023]),c3_wins=int((d>0).sum()),
                all_three_positive=bool((d>0).all()),
                relative_mae_reduction_percent=float(100*mad.mean()/a.loc[base].mean())))
        for effect,base,target in [('center_without_sparse','C0','C1'),('sparse_without_center','C0','C2'),
                                   ('center_with_sparse','C2','C3'),('sparse_with_center','C1','C3')]:
            d=v[base]-v[target]
            effects.append(dict(dataset=dataset,horizon=int(h),effect=effect,reference=base,target=target,
                 mse_delta_mean=float(d.mean()),relative_reduction_percent=float(100*d.mean()/v[base].mean()),
                 delta_seed2021=float(d.loc[2021]),delta_seed2022=float(d.loc[2022]),
                 delta_seed2023=float(d.loc[2023])))
    pd.DataFrame(pairs).to_csv(RES/'c3_paired_comparisons.csv',index=False)
    pd.DataFrame(effects).to_csv(RES/'factorial_effects.csv',index=False)
    for kind,dim in [('group','group'),('channel','channel'),('horizon','step')]:
        x=pd.read_csv(RES/f'{kind}_per_run.csv')
        agg=x.groupby(keys+[dim],sort=False).agg(
            mse_mean=('mse','mean'),mse_std=('mse','std'),
            mae_mean=('mae','mean'),mae_std=('mae','std')).reset_index()
        if kind=='group':
            nn=x.groupby(keys+[dim],sort=False).n.first().reset_index()
            agg=agg.merge(nn,on=keys+[dim],validate='one_to_one')
        agg.to_csv(RES/f'{kind}_summary.csv',index=False)
        if kind in ['group','channel']:
            wide=agg.pivot(index=['dataset','horizon',dim],columns='model_id',values='mse_mean')
            wide['C3_reduction_vs_C0_percent']=100*(wide.C0-wide.C3)/wide.C0
            wide['C3_reduction_vs_N_percent']=100*(wide.N-wide.C3)/wide.N
            wide.to_csv(RES/f'{kind}_comparison.csv')
    histories=[]
    for _,r in df.iterrows():
        x=pd.read_csv((ROOT/r.checkpoint).parent/'history.csv')
        for k in ['dataset','horizon','model_id','seed','reused_training']:x[k]=r[k]
        histories.append(x)
    pd.concat(histories,ignore_index=True).to_csv(RES/'all_epoch_history.csv',index=False)
    historical=pd.read_csv(ROOT/'results'/'test_summary.csv')
    rows=[]
    for h in [96,336]:
        for mid in ['B2','B3','B4','M1','M2']:
            r=historical[(historical.horizon==h)&(historical.model_id==mid)].iloc[0]
            rows.append(dict(dataset='ETTh1',horizon=h,round=1,model_id=mid,
                mse_mean=r.mse_mean,mae_mean=r.mae_mean))
        for mid in IDS:
            r=summary[(summary.dataset=='ETTh1')&(summary.horizon==h)&(summary.model_id==mid)].iloc[0]
            rows.append(dict(dataset='ETTh1',horizon=h,round=2,model_id=mid,
                mse_mean=r.mse_mean,mae_mean=r.mae_mean))
    pd.DataFrame(rows).to_csv(RES/'historical_ETTh1_comparison.csv',index=False)
    print(summary[['dataset','horizon','model_id','mse_mean','mse_std','mae_mean','mae_std']].to_string(index=False),flush=True)
    print(pd.DataFrame(pairs).to_string(index=False),flush=True)

if __name__=='__main__':
    df=pd.read_csv(RES/'test_per_run.csv')
    audit(df)
    aggregate(df)
    print('ROUND2 INDEPENDENT AUDIT AND AGGREGATION COMPLETE',flush=True)
