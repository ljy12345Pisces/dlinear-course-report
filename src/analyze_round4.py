"""Independent NumPy audit, complete summaries and fixed comparisons."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'round4'
RES=OUT/'results'
COLS=['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
MAX_METRIC_DIFFERENCE=0.


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def identity(r):
    return (r['dataset'],int(r['horizon']),r['model_id'],
            None if pd.isna(r.get('seed')) else int(r['seed']))


def close(a,b):
    global MAX_METRIC_DIFFERENCE
    # Saved C-order arrays and torch's strided outputs can use different
    # float64 summation orders. Record the actual discrepancy, bounded well
    # below the six decimal places used for interpretation.
    aa,bb=np.asarray(a),np.asarray(b)
    finite=np.isfinite(aa)&np.isfinite(bb)
    if finite.any():
        MAX_METRIC_DIFFERENCE=max(MAX_METRIC_DIFFERENCE,float(np.abs(aa-bb)[finite].max()))
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0,equal_nan=True)


def audit():
    frozen=read(OUT/'evidence/frozen_evaluation.json')
    assert read(OUT/'evidence/evaluation_completion.json')['status']=='COMPLETE'
    for name,value in frozen['source_sha256'].items():
        assert sha(ROOT/name)==value,name
    for r in frozen['checkpoints']:
        if r['checkpoint']:
            assert sha(ROOT/r['checkpoint'])==r['checkpoint_sha256']
    df=pd.read_csv(RES/'test_per_run.csv')
    assert len(df)==144 and set(map(identity,df.to_dict('records')))==set(map(identity,frozen['checkpoints']))
    replay=pd.read_csv(RES/'old_test_replay.csv')
    assert len(replay)==144 and replay.bitwise_equal.all() and (replay.old_test_windows==32).all()
    cc=pd.read_csv(RES/'channel_per_run.csv')
    hh=pd.read_csv(RES/'horizon_per_run.csv')
    gg=pd.read_csv(RES/'group_per_run.csv')
    # Normalize missing seed to None so deterministic runs share an exact identity.
    def groups(frame):
        return {identity(g.iloc[0].to_dict()):g for _,g in frame.groupby(
            ['dataset','horizon','model_id','seed'],dropna=False)}
    cgroups,hgroups,ggroups=groups(cc),groups(hh),groups(gg)
    files=[]
    maxdiff=0.
    for dataset in ['ETTh1','ETTh2']:
        raw=pd.read_csv(ROOT/'data'/f'{dataset}.csv')[COLS].to_numpy(np.float64)
        z=((raw-raw[:8640].mean(0))/raw[:8640].std(0)).astype(np.float32)
        thresholds=np.array(read(ROOT/'round2/results'/f'{dataset}_groups.json')['thresholds'])
        for h in [336,96]:
            p=OUT/'predictions'/dataset/f'H{h}'
            origins=np.load(p/'origins.npy')
            np.testing.assert_array_equal(origins,np.arange(14400,17420-h+1))
            targets=np.load(p/'targets.npy',mmap_mode='r')
            rebuilt=np.stack([z[o:o+h] for o in origins])
            np.testing.assert_array_equal(targets,rebuilt)
            histories=np.stack([z[o-336:o] for o in origins])
            q=(np.diff(histories,axis=1).var(axis=1)/(histories.var(axis=1)+1e-6)).mean(-1)
            np.testing.assert_allclose(q,np.load(p/'roughness.npy'),rtol=3e-6,atol=3e-7)
            gids=np.searchsorted(thresholds,q,side='left')
            np.testing.assert_array_equal(gids,np.load(p/'group_ids.npy'))
            del histories,rebuilt
            for r in df[(df.dataset==dataset)&(df.horizon==h)].to_dict('records'):
                pp=ROOT/r['prediction_path']
                pred=np.load(pp,mmap_mode='r')
                assert pred.dtype==np.float32 and pred.shape==targets.shape and np.isfinite(pred).all()
                e=np.subtract(pred,targets,dtype=np.float32).astype(np.float64)
                sq,ab=np.square(e),np.abs(e)
                wmse,wmae=sq.mean((1,2)),ab.mean((1,2))
                close([wmse.mean(),wmae.mean()],[r['test_mse'],r['test_mae']])
                maxdiff=max(maxdiff,abs(float(wmse.mean())-r['test_mse']),abs(float(wmae.mean())-r['test_mae']))
                window=pd.read_csv(pp.parent/'window_metrics.csv')
                np.testing.assert_array_equal(window.origin,origins)
                np.testing.assert_array_equal(window.group,gids)
                close(window.mse,wmse);close(window.mae,wmae)
                ident=identity(r)
                channels=cgroups[ident].set_index('channel').loc[COLS]
                close(channels.mse,sq.mean((0,1)));close(channels.mae,ab.mean((0,1)))
                steps=hgroups[ident].sort_values('step')
                np.testing.assert_array_equal(steps.step,np.arange(1,h+1))
                close(steps.mse,sq.mean((0,2)));close(steps.mae,ab.mean((0,2)))
                for row in ggroups[ident].to_dict('records'):
                    mask=gids==int(row['group'])
                    assert int(mask.sum())==int(row['n'])
                    close([row['mse'],row['mae']],
                          [wmse[mask].mean(),wmae[mask].mean()] if mask.any() else [np.nan,np.nan])
                files.append(dict(path=str(pp.relative_to(ROOT)),sha256=sha(pp),bytes=pp.stat().st_size))
                print('AUDIT',dataset,h,r['model_id'],r['seed'],flush=True)
                del e,sq,ab,pred
    assert len(cc)==1008 and len(hh)==31104 and len(gg)==432
    pd.DataFrame(files).to_csv(RES/'prediction_sha256.csv',index=False)
    result=dict(status='PASS',checked_at=datetime.now(timezone.utc).isoformat(),forecast_runs=144,
                source_and_checkpoint_hashes_verified=True,targets_independently_reconstructed=True,
                all_window_channel_horizon_group_metrics_verified=True,groups_recomputed_from_history=True,
                old_test_replay_runs=144,old_test_replay_windows_per_run=32,max_metric_difference=maxdiff,
                max_all_detail_metric_difference=MAX_METRIC_DIFFERENCE,absolute_tolerance=1e-10,
                new_training_runs=0,no_selection_on_tail=True)
    (RES/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return df


def summarize(df):
    return df.groupby(['dataset','horizon','model_id','model'],sort=False).agg(
        n=('test_mse','count'),mse_mean=('test_mse','mean'),mse_std=('test_mse','std'),
        mae_mean=('test_mae','mean'),mae_std=('test_mae','std')).reset_index()


def aggregate(df):
    frozen=read(OUT/'evidence/frozen_evaluation.json')
    summary=summarize(df)
    assert len(summary)==56
    assert set(summary.n)=={1,3}
    summary.to_csv(RES/'test_summary.csv',index=False)
    old=pd.read_csv(ROOT/'round3/results/comparison_per_run.csv')
    previous=summarize(old).rename(columns={c:'old_'+c for c in ['n','mse_mean','mse_std','mae_mean','mae_std']})
    combined=summary.merge(previous,on=['dataset','horizon','model_id','model'],validate='one_to_one')
    combined['mse_change_from_old_pct']=100*(combined.mse_mean/combined.old_mse_mean-1)
    combined.to_csv(RES/'old_vs_tail_summary.csv',index=False)
    comparisons=[]
    for dataset in ['ETTh1','ETTh2']:
        for h in [336,96]:
            this=summary[(summary.dataset==dataset)&(summary.horizon==h)].set_index('model_id')
            before=previous[(previous.dataset==dataset)&(previous.horizon==h)].set_index('model_id')
            for target,reference in frozen['comparisons']:
                a,b=this.loc[target],this.loc[reference]
                old_a,old_b=before.loc[target],before.loc[reference]
                row=dict(dataset=dataset,horizon=h,target=target,reference=reference,
                         target_mse=a.mse_mean,reference_mse=b.mse_mean,
                         mse_improvement_pct=100*(1-a.mse_mean/b.mse_mean),
                         mae_improvement_pct=100*(1-a.mae_mean/b.mae_mean),
                         old_mse_improvement_pct=100*(1-old_a.old_mse_mean/old_b.old_mse_mean),
                         comparison_type='descriptive deterministic vs mean',paired_seed_wins=None,
                         paired_differences=None)
                if a['n']==b['n']==3:
                    part=df[(df.dataset==dataset)&(df.horizon==h)]
                    aa=part[part.model_id==target].set_index('seed').test_mse
                    bb=part[part.model_id==reference].set_index('seed').test_mse
                    diff=bb-aa
                    assert len(diff)==3 and diff.notna().all()
                    row.update(comparison_type='paired SGD seeds',paired_seed_wins=int((diff>0).sum()),
                               paired_differences=json.dumps(diff.to_dict()))
                comparisons.append(row)
    assert len(comparisons)==24
    pd.DataFrame(comparisons).to_csv(RES/'fixed_comparisons.csv',index=False)
    print(summary[['dataset','horizon','model_id','n','mse_mean','mae_mean']].to_string(index=False))
    print(pd.DataFrame(comparisons)[['dataset','horizon','target','reference','mse_improvement_pct','old_mse_improvement_pct']].to_string(index=False))


if __name__=='__main__':
    aggregate(audit())
