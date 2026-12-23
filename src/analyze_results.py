"""Audit all saved forecasts, aggregate results, and draw standalone figures.

This program does not train, select checkpoints, or change experimental settings.
All charts are driven by saved, full test predictions rather than example data.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'matplotlib'))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'B0':'Last','B1':'Linear','B2':'NLinear','B3':'DLinear-25',
       'B4':'DLinear-13','B5':'DLinear-49','M0':'EqualMS','M1':'ChannelStaticMS','M2':'AdaptiveMSDLinear'}
IDS=list(NAMES)
COLORS={'B3':'#3569ae','B4':'#9467bd','B5':'#756158','M0':'#df9634','M1':'#43a47d','M2':'#c74453'}
RES=ROOT/'results';FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)

def read(path):return json.loads(Path(path).read_text())

def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))

def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

def aggregate():
    df=pd.read_csv(RES/'test_per_run.csv')
    assert len(df)==50 and df.test_mse.notna().all()
    summary=[]
    for (h,mid),g in df.groupby(['horizon','model_id'],sort=False):
        row=dict(horizon=int(h),model_id=mid,model=NAMES[mid],n_seeds=len(g) if mid!='B0' else 0,
                 mse_mean=float(g.test_mse.mean()),mse_std=float(g.test_mse.std(ddof=1)) if len(g)>1 else None,
                 mae_mean=float(g.test_mae.mean()),mae_std=float(g.test_mae.std(ddof=1)) if len(g)>1 else None,
                 parameters=int(g.parameters.iloc[0]),best_epoch_mean=float(g.best_epoch.mean()) if mid!='B0' else None,
                 epochs_mean=float(g.epochs.mean()) if mid!='B0' else None,
                 total_train_seconds=float(g.train_seconds.sum()) if mid!='B0' else None,
                 total_val_seconds=float(g.val_seconds.sum()) if mid!='B0' else None)
        summary.append(row)
    sm=pd.DataFrame(summary);sm.to_csv(RES/'test_summary.csv',index=False)
    selection=read(RES/'frozen_selection.json')['by_horizon']
    paired=[];claims=[]
    for h in [336,96]:
        m2=df[(df.horizon==h)&(df.model_id=='M2')].set_index('seed')
        best=selection[str(h)]['chosen_model']
        for reference,mid in [('D25','B3'),('BestFixed',best),('EqualMS','M0'),('StaticMS','M1')]:
            base=df[(df.horizon==h)&(df.model_id==mid)].set_index('seed')
            delta=base.test_mse-m2.test_mse
            paired.append(dict(horizon=h,reference=reference,model_id=mid,
                 baseline_mse_mean=float(base.test_mse.mean()),m2_mse_mean=float(m2.test_mse.mean()),
                 ri_percent=float(100*delta.mean()/base.test_mse.mean()),
                 delta_seed2021=float(delta.loc[2021]),delta_seed2022=float(delta.loc[2022]),
                 delta_seed2023=float(delta.loc[2023]),all_three_positive=bool((delta>0).all())))
        refs=[r for r in paired if r['horizon']==h]
        supports=all(r['ri_percent']>0 for r in refs) and all(r['all_three_positive'] for r in refs if r['reference'] in ['D25','StaticMS'])
        claims.append(dict(horizon=h,main_setting=(h==336),supports_predeclared_rule=supports,
            exceeds_one_percent_practical_reference=bool(supports and refs[0]['ri_percent']>=1)))
    pd.DataFrame(paired).to_csv(RES/'paired_comparisons.csv',index=False)
    dump(RES/'claim_check.json',claims)
    group=pd.read_csv(RES/'group_per_run.csv')
    agg=group.groupby(['horizon','model_id','group'],sort=False).agg(
         n=('n','first'),mse_mean=('mse','mean'),mse_std=('mse','std'),
         mae_mean=('mae','mean'),mae_std=('mae','std')).reset_index()
    agg.to_csv(RES/'group_summary.csv',index=False)
    weights=pd.read_csv(RES/'gate_stats_per_channel.csv')
    # Each row already averages over windows for a single channel and seed.
    wg=weights.groupby(['horizon','model_id','group','kernel'],sort=False).agg(
         mean_weight=('weight_mean','mean'),
         mean_channel_window_std=('weight_std_over_windows','mean'),
         std_of_channel_seed_means=('weight_mean','std')).reset_index()
    wg.to_csv(RES/'gate_group_summary.csv',index=False)
    histories=[]
    for phase in ['pilot','formal']:
        for path in sorted((ROOT/'runs'/phase).glob('H*/*/history.csv')):
            cfg=read(path.parent/'config.json')
            hist=pd.read_csv(path)
            for key in ['phase','model_id','horizon','seed']:hist[key]=cfg[key]
            histories.append(hist)
    pd.concat(histories,ignore_index=True).to_csv(RES/'all_epoch_history.csv',index=False)
    return df,sm,pd.DataFrame(paired)

def audit(df):
    checks=[];horizon=[]
    for _,r in df.iterrows():
        h=int(r.horizon);mid=r.model_id
        name=mid if mid=='B0' else f'{mid}_seed{int(r.seed)}'
        out=ROOT/'predictions'/f'H{h}'
        y=np.load(out/'targets.npy',mmap_mode='r')
        pred=np.load(out/name/'predictions.npy',mmap_mode='r')
        origins=np.load(out/'origins.npy');groups=np.load(out/'group_ids.npy')
        assert pred.shape==y.shape==(2545 if h==336 else 2785,h,7)
        assert np.isfinite(pred).all() and origins[0]==11520 and origins[-1]+h==14400
        # Independent streaming numpy recomputation, including all last batches.
        squared=0.;absolute=0.;hs=np.zeros(h);gs=np.zeros((3,2));counts=np.zeros(3,dtype=int)
        for start in range(0,len(pred),41):
            err=(pred[start:start+41]-y[start:start+41]).astype(np.float64)
            sq=err**2;ab=abs(err)
            squared+=sq.sum();absolute+=ab.sum();hs+=sq.sum(axis=(0,2))
            for g in range(3):
                mask=groups[start:start+41]==g
                gs[g,0]+=sq[mask].sum();gs[g,1]+=ab[mask].sum();counts[g]+=mask.sum()
        mse=squared/y.size;mae=absolute/y.size
        assert abs(mse-r.test_mse)<1e-12 and abs(mae-r.test_mae)<1e-12
        saved_h=pd.read_csv(out/name/'horizon_metrics.csv')
        assert np.allclose(saved_h.mse,hs/(len(pred)*7),rtol=1e-12,atol=1e-12)
        saved_g=read(out/name/'groups.json')
        for g,row in enumerate(saved_g):
            assert counts[g]==row['n']
            assert abs(gs[g,0]/(counts[g]*h*7)-row['mse'])<1e-12
        for step,value in enumerate(hs/(len(pred)*7)):
            horizon.append(dict(horizon=h,model_id=mid,seed=None if mid=='B0' else int(r.seed),step=step+1,mse=float(value)))
        if mid in ['M1','M2']:
            pi=np.load(out/name/'weights.npy',mmap_mode='r')
            assert pi.shape==(len(pred),7,3) and np.isfinite(pi).all() and pi.min()>=0
            assert np.allclose(pi.sum(-1),1,atol=2e-7)
        checks.append(dict(horizon=h,model_id=mid,seed=None if mid=='B0' else int(r.seed),
                           mse_recomputed=mse,mae_recomputed=mae,passed=True))
    table=pd.DataFrame(horizon);table.to_csv(RES/'horizon_mse_all_runs.csv',index=False)
    table.groupby(['horizon','model_id','step'],sort=False).agg(mse_mean=('mse','mean'),mse_std=('mse','std')).reset_index().to_csv(RES/'horizon_mse_summary.csv',index=False)
    repeated=[]
    for mid in ['B3','M0','M1','M2']:
        a=pd.read_csv(ROOT/'runs'/'pilot'/'H96'/f'{mid}_seed2021'/'history.csv')
        b=pd.read_csv(ROOT/'runs'/'formal'/'H96'/f'{mid}_seed2021'/'history.csv')
        keys=['epoch','lr','train_mse','val_mse','val_mae','steps']
        assert a[keys].equals(b[keys]), f'Pilot/formal rerun mismatch: {mid}'
        repeated.append(dict(model_id=mid,horizon=96,seed=2021,epoch_metrics_exactly_reproduced=True))
    val=pd.read_csv(RES/'formal_validation.csv')
    assert len(val)==48
    for path in (ROOT/'runs').glob('*/*/*/summary.json'):
        meta=read(path);hist=pd.read_csv(path.parent/'history.csv')
        assert int(hist.loc[hist.val_mse.idxmin(),'epoch'])==meta['best_epoch']
        assert abs(hist.val_mse.min()-meta['best_val_mse'])<1e-14
        assert 'test_mse' not in hist.columns
        expected_lr=[.005]+[.005*.5**(e-2) for e in range(2,len(hist)+1)]
        assert np.allclose(hist.lr,expected_lr,atol=1e-16,rtol=0)
    dump(RES/'independent_results_audit.json',dict(status='PASS',n_forecast_runs=len(checks),
          full_saved_predictions_recomputed=checks,pilot_formal_exact_reruns=repeated,
          checkpoint_argmin_validation_verified=True,lr_schedule_verified=True,
          group_weighted_metrics_verified=True,gate_simplex_verified=True))

def plots():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
         'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold'})
    hs=pd.read_csv(RES/'horizon_mse_summary.csv')
    selection=read(RES/'frozen_selection.json')['by_horizon']
    for h in [336,96]:
        mids=list(dict.fromkeys(['B3',selection[str(h)]['chosen_model'],'M1','M2']))
        fig,ax=plt.subplots(figsize=(8,4.2))
        for mid in mids:
            g=hs[(hs.horizon==h)&(hs.model_id==mid)]
            ax.plot(g.step,g.mse_mean,label=NAMES[mid],color=COLORS[mid],lw=1.6)
            ax.fill_between(g.step,g.mse_mean-g.mse_std,g.mse_mean+g.mse_std,color=COLORS[mid],alpha=.10)
        ax.set(xlabel='Forecast step (hour)',ylabel='Standardized MSE',title=f'ETTh1: L=336, H={h}; mean +/- seed SD')
        ax.legend(frameon=False,ncol=2);fig.tight_layout();savefig(fig,f'horizon_error_H{h}')
    hist=pd.read_csv(RES/'all_epoch_history.csv')
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for col,h in enumerate([336,96]):
        for mid in ['B3','M0','M1','M2']:
            for row,metric in enumerate(['train_mse','val_mse']):
                sub=hist[(hist.phase=='formal')&(hist.horizon==h)&(hist.model_id==mid)]
                for seed in [2021,2022,2023]:
                    s=sub[sub.seed==seed]
                    axs[row,col].plot(s.epoch,s[metric],color=COLORS[mid],alpha=.2,lw=.8)
                avg=sub.groupby('epoch')[metric].mean()
                axs[row,col].plot(avg.index,avg.values,label=NAMES[mid],color=COLORS[mid],lw=1.7)
                axs[row,col].set(xlabel='Epoch',ylabel=metric,title=f'H={h}; {metric}')
    axs[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();savefig(fig,'training_validation_curves')
    weights=pd.read_csv(RES/'gate_group_summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for ax,h in zip(axs,[336,96]):
        for j,k in enumerate([13,25,49]):
            vals=[weights[(weights.horizon==h)&(weights.model_id=='M2')&(weights.group==g)&(weights.kernel==k)].iloc[0] for g in ['low','medium','high']]
            ax.bar(np.arange(3)+(j-1)*.24,[v.mean_weight for v in vals],width=.23,
                   yerr=[v.mean_channel_window_std for v in vals],capsize=3,label=f'k={k}')
        ax.set(xticks=np.arange(3),xticklabels=['Low','Medium','High'],xlabel='Input roughness group',ylabel='Mean M2 scale weight',ylim=(0,1),title=f'H={h}')
        ax.legend(frameon=False,fontsize=9)
    fig.tight_layout();savefig(fig,'gate_weights_by_group')
    # Selection uses only earliest timestamp within each predeclared input group.
    h=96;out=ROOT/'predictions'/'H96';origins=np.load(out/'origins.npy');groups=np.load(out/'group_ids.npy')
    raw=pd.read_csv(ROOT/'data'/'ETTh1.csv');meta=read(RES/'data_audit.json')
    fig,axs=plt.subplots(3,1,figsize=(11,9))
    cases=[]
    for g,ax in enumerate(axs):
        i=int(np.flatnonzero(groups==g)[0]);t=int(origins[i])
        ax.plot(np.arange(-336,0),raw.OT.iloc[t-336:t],color='.65',lw=.9,label='Observed history')
        ax.plot(np.arange(96),raw.OT.iloc[t:t+96],color='black',lw=1.4,label='Ground truth')
        for mid in ['B3','M1','M2']:
            pred=np.load(out/f'{mid}_seed2021'/'predictions.npy',mmap_mode='r')[i,:,6]
            ax.plot(np.arange(96),pred*meta['std_ddof0'][6]+meta['mean'][6],color=COLORS[mid],label=NAMES[mid],lw=1.2)
        ax.axvline(0,color='.4',ls='--',lw=.8)
        ax.set(xlabel='Hour relative to forecast origin',ylabel='OT (original units)',title=f'{["Low","Medium","High"][g]} group: earliest origin {raw.date.iloc[t]} (row {t})')
        cases.append(dict(group=['low','medium','high'][g],window_index=i,origin=t,date=raw.date.iloc[t],seed=2021,horizon=96,channel='OT'))
    axs[0].legend(frameon=False,ncol=3,fontsize=8);fig.tight_layout();savefig(fig,'fixed_OT_examples')
    pd.DataFrame(cases).to_csv(RES/'example_selection.csv',index=False)

def main():
    df,summary,paired=aggregate()
    audit(df)
    plots()
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print('Independent audits and figures COMPLETE')

if __name__=='__main__':main()
