"""60 new formal fits, 12 reused training checkpoints, one protocol replay.

All new fits/validation selections finish before any new test evaluation.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from round2_models import ROOT, IDS, NAMES, build, parameter_count
from models import roughness, seed_all
from run_experiments import dump, table, now, synchronize, evaluate_loss, COLS

OUT=ROOT/'round2'
SEEDS=[2021,2022,2023]
HORIZONS=[336,96]
CONFIG=dict(version='round2-v1',datasets=['ETTh1','ETTh2'],seq_len=336,horizons=HORIZONS,
       models=IDS,seeds=SEEDS,period=24,moving_average=25,features='M',channels=COLS,
       split=[0,8640,11520,14400],fit_scaler_rows=[0,8640],scaler_ddof=0,
       optimizer='Adam',lr=.005,betas=[.9,.999],eps=1e-8,weight_decay=0,
       schedule='official_type1',batch=32,max_epochs=10,patience=3,
       train_shuffle=True,train_drop_last=True,eval_shuffle=False,eval_drop_last=False,
       independent_shuffle_generator=True,resident_gpu_windows=True,
       amp=False,tf32=False,deterministic_algorithms=True,cpu_threads=1,
       metric_accumulation='float64',test_during_training=False,
       etth1_interpretation='exploratory follow-up after seeing round-one test',
       etth2_interpretation='previously untested dataset; fixed settings, no test tuning',
       expected_new_formal_fits=60,expected_reused_training_checkpoints=12,
       expected_protocol_replays=1)

def source_hashes():
    return {name:hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()
            for name in ['models.py','run_experiments.py','round2_models.py','run_round2.py']}

class Data:
    def __init__(self,name,device):
        self.name,self.device=name,device
        path=ROOT/'data'/(name+'.csv')
        self.df=pd.read_csv(path)
        dates=pd.to_datetime(self.df.date)
        assert len(self.df)==17420 and dates.is_unique
        assert (dates.diff().iloc[1:]==pd.Timedelta(hours=1)).all()
        raw=self.df[COLS].to_numpy(dtype=np.float64)
        assert np.isfinite(raw).all()
        self.mean,self.std=raw[:8640].mean(0),raw[:8640].std(0)
        self.zcpu=((raw[:14400]-self.mean)/self.std).astype(np.float32)
        self.z=torch.from_numpy(self.zcpu).to(device)
        self.xview=self.z.unfold(0,336,1).permute(0,2,1)
        self.audit=dict(dataset=name,source_url=f'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv',
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(raw),n_unused=3020,
             columns=COLS,fit_rows=[0,8640],mean=self.mean.tolist(),std_ddof0=self.std.tolist(),
             boundaries=[0,8640,11520,14400],hourly_continuous=True,
             dates={str(i):str(dates.iloc[i]) for i in [0,8639,8640,11519,11520,14399]})
        if name=='ETTh1':
            original=json.loads((ROOT/'results'/'data_audit.json').read_text())
            assert self.audit['sha256']==original['sha256']
            assert self.audit['mean']==original['mean'] and self.audit['std_ddof0']==original['std_ddof0']
        dump(OUT/'evidence'/f'{name}_data_audit.json',self.audit)

    def split(self,h,split):
        lo,hi={'train':(336,8640),'val':(8640,11520),'test':(11520,14400)}[split]
        t=torch.arange(lo,hi-h+1,device=self.device)
        x=self.xview.index_select(0,t-336).contiguous()
        y=self.z.unfold(0,h,1).permute(0,2,1).index_select(0,t).contiguous()
        assert len(x)=={96:{'train':8209,'val':2785,'test':2785},336:{'train':7969,'val':2545,'test':2545}}[h][split]
        assert int(t[-1])+h==hi
        return x,y,t.cpu().numpy()

def runfolder(dataset,h,mid,seed,phase='formal'):
    return OUT/'runs'/phase/dataset/f'H{h}'/f'{mid}_seed{seed}'

def train_one(data,h,mid,seed,splits,phase='formal'):
    folder=runfolder(data.name,h,mid,seed,phase)
    if (folder/'summary.json').exists():
        old=json.loads((folder/'summary.json').read_text())
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['source_sha256']==source_hashes(), 'Source changed: use a new output directory'
        print('RESUME',data.name,h,mid,seed,phase,flush=True)
        return old
    folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(CONFIG,dataset=data.name,horizon=h,model_id=mid,model=NAMES[mid],seed=seed,
             device=data.device,phase=phase,started_at=now(),source_sha256=source_hashes())
    dump(folder/'config.json',cfg)
    model=build(mid,h,seed).to(data.device)
    tx,ty,_=splits['train'];vx,vy,_=splits['val']
    opt=torch.optim.Adam(model.parameters(),lr=.005,betas=(.9,.999),eps=1e-8,weight_decay=0)
    rng=torch.Generator(device='cpu').manual_seed(seed)
    best=float('inf');best_epoch=0;wait=0;history=[]
    synchronize(data.device);wall=time.perf_counter()
    torch.cuda.reset_peak_memory_stats(data.device)
    for epoch in range(1,11):
        model.train()
        order=torch.randperm(len(tx),generator=rng).to(data.device)
        order=order[:len(tx)//32*32]
        loss_sum=torch.zeros((),device=data.device,dtype=torch.float64)
        synchronize(data.device);start=time.perf_counter()
        for idx in order.split(32):
            x,y=tx.index_select(0,idx),ty.index_select(0,idx)
            opt.zero_grad(set_to_none=True)
            loss=(model(x)-y).square().mean()
            loss.backward();opt.step()
            loss_sum+=loss.detach().double()
        synchronize(data.device);train_s=time.perf_counter()-start
        start=time.perf_counter();vmse,vmae=evaluate_loss(model,vx,vy)
        synchronize(data.device);val_s=time.perf_counter()-start
        tmse=(loss_sum/(len(order)//32)).item()
        assert np.isfinite([tmse,vmse,vmae]).all()
        history.append(dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train_mse=tmse,
                val_mse=vmse,val_mae=vmae,train_seconds=train_s,val_seconds=val_s,steps=len(order)//32))
        table(folder/'history.csv',history)
        if vmse<best:
            best,best_epoch,wait=vmse,epoch,0
            torch.save(dict(state_dict=model.state_dict(),config=cfg,epoch=epoch,val_mse=vmse),folder/'best.pt')
        else:wait+=1
        print(f'{phase} {data.name} H{h} {mid} seed={seed} e={epoch} train={tmse:.6f} val={vmse:.6f} best={best_epoch} train_s={train_s:.2f} val_s={val_s:.2f}',flush=True)
        opt.param_groups[0]['lr']=.005*.5**(epoch-1)
        if wait>=3:break
    summary=dict(dataset=data.name,horizon=h,model_id=mid,model=NAMES[mid],seed=seed,
            best_val_mse=best,best_epoch=best_epoch,epochs=len(history),parameters=parameter_count(model),
            train_seconds=sum(r['train_seconds'] for r in history),val_seconds=sum(r['val_seconds'] for r in history),
            elapsed_seconds=time.perf_counter()-wall,peak_memory_bytes=torch.cuda.max_memory_allocated(data.device),
            checkpoint=str((folder/'best.pt').relative_to(ROOT)),finished_at=now(),reused_training=False,phase=phase)
    dump(folder/'summary.json',summary)
    return summary

def checks(device):
    seed_all(2021)
    x=torch.randn(4,336,7,device=device)
    shift=torch.linspace(-2,2,7,device=device)[None,None,:]
    records=[]
    for h in [96,336]:
        models={mid:build(mid,h,2021).to(device) for mid in IDS}
        expected={'C0':2*h*337,'C1':2*h*337,'C2':h*337+h//24*15,
                  'C3':h*337+h//24*15,'N':h*337,'S':25+(h//24)*14}
        for mid,m in models.items():
            assert parameter_count(m)==expected[mid]
            y=m(x);assert y.shape==(4,h,7) and torch.isfinite(y).all()
            y.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            const=torch.full_like(x,2.1)
            assert torch.isfinite(m(const)).all()
            if mid in ['C1','C3','N','S']:
                assert torch.allclose(m(x+shift),m(x)+shift,rtol=1e-5,atol=5e-6)
        assert torch.equal(models['C0'].Linear_Seasonal.weight,models['C1'].core.Linear_Seasonal.weight)
        for mid in ['C2','C3']:
            assert torch.equal(models[mid].Linear_Trend.weight,models['C0'].Linear_Trend.weight)
        assert torch.equal(models['C2'].Linear_Seasonal.weight,models['C3'].Linear_Seasonal.weight)
        # Independent per-phase loops validate grouping, including every channel.
        r=torch.randn(2,336,7,device=device)
        got=models['C2'].predict_remainder(r)
        ref=torch.zeros_like(got)
        for phase in range(24):
            for c in range(7):
                ref[:,phase::24,c]=models['C2'].Linear_Seasonal(r[:,phase::24,c])
        assert torch.allclose(ref,got,rtol=1e-6,atol=1e-6)
        records.append(dict(horizon=h,parameters=expected,finite_forward_backward=True,
                constant_input_finite=True,shift_equivariance=True,paired_heads=True,
                phase_loop_reference_max_error=float((ref-got).abs().max())))
    dump(OUT/'evidence'/'implementation_checks.json',dict(status='PASS',timestamp=now(),checks=records))
    print('ROUND2 IMPLEMENTATION CHECKS PASS',flush=True)

def replay(data):
    splits={s:data.split(96,s) for s in ['train','val']}
    train_one(data,96,'C0',2021,splits,phase='protocol_replay')
    folder=runfolder('ETTh1',96,'C0',2021,'protocol_replay')
    original=ROOT/'runs'/'formal'/'H96'/'B3_seed2021'
    a=pd.read_csv(folder/'history.csv');b=pd.read_csv(original/'history.csv')
    keys=['epoch','lr','train_mse','val_mse','val_mae','steps']
    assert a[keys].equals(b[keys]), 'Round-two trainer did not exactly replay round-one protocol'
    sa=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['state_dict']
    sb=torch.load(original/'best.pt',map_location='cpu',weights_only=False)['state_dict']
    assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
    dump(OUT/'evidence'/'protocol_replay.json',dict(status='PASS',dataset='ETTh1',horizon=96,
         model='C0 = original B3',seed=2021,all_epoch_metrics_exact=True,best_weights_exact=True,
         excluded_from_formal_statistics=True))
    print('ROUND2 TRAINER EXACTLY REPLAYS ROUND1; checkpoint identical',flush=True)

def imported_baseline(h,mid,seed):
    oldmid={'C0':'B3','N':'B2'}[mid]
    folder=ROOT/'runs'/'formal'/f'H{h}'/f'{oldmid}_seed{seed}'
    old=json.loads((folder/'summary.json').read_text())
    return dict(dataset='ETTh1',horizon=h,model_id=mid,model=NAMES[mid],seed=seed,
          best_val_mse=old['best_val_mse'],best_epoch=old['best_epoch'],epochs=old['epochs'],
          parameters=old['parameters'],train_seconds=old['train_seconds'],val_seconds=old['val_seconds'],
          elapsed_seconds=old['elapsed_seconds'],peak_memory_bytes=old['peak_memory_bytes'],
          checkpoint=old['checkpoint'],finished_at=old['finished_at'],reused_training=True,phase='formal')

def train_all(datasets):
    rows=[]
    for name,data in datasets.items():
        for h in HORIZONS:
            splits={s:data.split(h,s) for s in ['train','val']}
            for seed in SEEDS:
                for mid in IDS:
                    if name=='ETTh1' and mid in ['C0','N']:rows.append(imported_baseline(h,mid,seed))
                    else:rows.append(train_one(data,h,mid,seed,splits))
            del splits
    assert len(rows)==72 and sum(not r['reused_training'] for r in rows)==60
    table(OUT/'results'/'validation_per_run.csv',rows)
    path=OUT/'results'/'frozen_evaluation.json'
    frozen=dict(frozen_at=now(),n_comparison_runs=72,n_new_formal_fits=60,n_reused_training=12,
            period=24,kernel=25,checkpoint_rule='minimum validation MSE per run',
            test_used_for_selection=False,config=CONFIG,checkpoints=rows,source_sha256=source_hashes())
    if path.exists():
        old=json.loads(path.read_text());assert old['source_sha256']==source_hashes()
    else:dump(path,frozen)
    print('ALL TRAINING FINISHED; evaluation choices frozen before new test',flush=True)
    return rows

@torch.inference_mode()
def evaluate_all(datasets):
    frozen=json.loads((OUT/'results'/'frozen_evaluation.json').read_text())
    rows=frozen['checkpoints'];testrows=[];grouprows=[];channelrows=[];horizonrows=[]
    for name,data in datasets.items():
        qs=[]
        for start in range(0,8305,64):
            qs.append(roughness(data.xview[start:min(start+64,8305)]).mean(-1).cpu().numpy())
        thresholds=np.quantile(np.concatenate(qs),[1/3,2/3])
        dump(OUT/'results'/f'{name}_groups.json',dict(training_history_count=8305,thresholds=thresholds.tolist(),
              definition='mean unclipped channel roughness; train-only quantiles',rule='low <=q1; medium <=q2; high >q2'))
        for h in HORIZONS:
            x,y,origins=data.split(h,'test');target=y.cpu().numpy()
            out=OUT/'predictions'/name/f'H{h}';out.mkdir(parents=True,exist_ok=True)
            np.save(out/'targets.npy',target);np.save(out/'origins.npy',origins)
            q=np.concatenate([roughness(x[s:s+64]).mean(-1).cpu().numpy() for s in range(0,len(x),64)])
            groups=np.searchsorted(thresholds,q,side='left');np.save(out/'group_ids.npy',groups)
            for row in [r for r in rows if r['dataset']==name and r['horizon']==h]:
                mid,seed=row['model_id'],row['seed'];folder=out/f'{mid}_seed{seed}'
                folder.mkdir(parents=True,exist_ok=True)
                m=build(mid,h,seed).to(data.device).eval()
                cp=torch.load(ROOT/row['checkpoint'],map_location=data.device,weights_only=False)
                m.load_state_dict(cp['state_dict'])
                pred=np.concatenate([m(x[s:s+32]).cpu().numpy() for s in range(0,len(x),32)])
                assert np.isfinite(pred).all()
                if row['reused_training']:
                    oldmid={'C0':'B3','N':'B2'}[mid]
                    old=np.load(ROOT/'predictions'/f'H{h}'/f'{oldmid}_seed{seed}'/'predictions.npy',mmap_mode='r')
                    assert np.array_equal(pred,old), 'Reused baseline predictions differ from round one'
                np.save(folder/'predictions.npy',pred)
                err=(pred-target).astype(np.float64);sq=err**2;ab=abs(err)
                wmse=sq.mean((1,2));wmae=ab.mean((1,2))
                result=dict(row,test_mse=float(wmse.mean()),test_mae=float(wmae.mean()),n_windows=len(x),
                            prediction_path=str((folder/'predictions.npy').relative_to(ROOT)))
                dump(folder/'metrics.json',result);testrows.append(result)
                table(folder/'window_metrics.csv',[dict(origin=int(t),date=str(data.df.date.iloc[t]),
                      group=['low','medium','high'][int(g)],q=float(qi),mse=float(mse),mae=float(mae))
                      for t,g,qi,mse,mae in zip(origins,groups,q,wmse,wmae)])
                for g in range(3):
                    mask=groups==g
                    grouprows.append(dict(dataset=name,horizon=h,model_id=mid,seed=seed,group=['low','medium','high'][g],
                              n=int(mask.sum()),mse=float(wmse[mask].mean()),mae=float(wmae[mask].mean())))
                for c,col in enumerate(COLS):
                    channelrows.append(dict(dataset=name,horizon=h,model_id=mid,seed=seed,channel=col,
                                  mse=float(sq[:,:,c].mean()),mae=float(ab[:,:,c].mean())))
                for step,(mse,mae) in enumerate(zip(sq.mean((0,2)),ab.mean((0,2)))):
                    horizonrows.append(dict(dataset=name,horizon=h,model_id=mid,seed=seed,step=step+1,mse=float(mse),mae=float(mae)))
                print(f'TEST {name} H{h} {mid} seed={seed} MSE={result["test_mse"]:.6f} MAE={result["test_mae"]:.6f}',flush=True)
            del x,y
    table(OUT/'results'/'test_per_run.csv',testrows)
    table(OUT/'results'/'group_per_run.csv',grouprows)
    table(OUT/'results'/'channel_per_run.csv',channelrows)
    table(OUT/'results'/'horizon_per_run.csv',horizonrows)
    print('ROUND2 ALL 72 TEST EVALUATIONS COMPLETE; no tuning follows',flush=True)

@torch.inference_mode()
def benchmark(data):
    checkpoints=json.loads((OUT/'results'/'frozen_evaluation.json').read_text())['checkpoints']
    rows=[]
    for h in HORIZONS:
        for mid in IDS:
            row=next(r for r in checkpoints if r['dataset']=='ETTh1' and r['horizon']==h and r['model_id']==mid and r['seed']==2021)
            m=build(mid,h,2021).to(data.device).eval()
            m.load_state_dict(torch.load(ROOT/row['checkpoint'],map_location=data.device,weights_only=False)['state_dict'])
            for batch in [1,32]:
                x=data.xview[:batch].contiguous()
                for _ in range(50):m(x)
                synchronize(data.device);blocks=[]
                for _ in range(5):
                    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(200):m(x)
                    end.record();end.synchronize();blocks.append(begin.elapsed_time(end)/200)
                rows.append(dict(model_id=mid,horizon=h,batch=batch,parameters=parameter_count(m),
                     median_ms=float(np.median(blocks)),min_ms=min(blocks),max_ms=max(blocks),
                     block1_ms=blocks[0],block2_ms=blocks[1],block3_ms=blocks[2],block4_ms=blocks[3],block5_ms=blocks[4]))
                print(f'BENCH H{h} {mid} B{batch} {np.median(blocks):.4f}ms',flush=True)
    table(OUT/'results'/'forward_benchmark.csv',rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['check','train','evaluate','benchmark','all'],default='all')
    p.add_argument('--device',default='cuda:1');args=p.parse_args()
    assert torch.cuda.is_available()
    torch.cuda.set_device(args.device);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dump(OUT/'evidence'/'execution_manifest.json',dict(started_at=now(),command=vars(args),
           config=CONFIG,source_sha256=source_hashes(),python=os.sys.version,torch=torch.__version__,
           cuda=torch.version.cuda,device=torch.cuda.get_device_name(args.device),
           sparse_commit=subprocess.check_output(['git','-C',str(ROOT/'vendor'/'SparseTSF'),'rev-parse','HEAD'],text=True).strip(),
           dlinear_commit=subprocess.check_output(['git','-C',str(ROOT/'vendor'/'LTSF-Linear'),'rev-parse','HEAD'],text=True).strip()))
    datasets={name:Data(name,args.device) for name in ['ETTh1','ETTh2']}
    if args.phase in ['check','all']:checks(args.device)
    if args.phase in ['train','all']:
        replay(datasets['ETTh1'])
        train_all(datasets)
    if args.phase in ['evaluate','all']:evaluate_all(datasets)
    if args.phase in ['benchmark','all']:benchmark(datasets['ETTh1'])
    print('ROUND2 PHASE COMPLETE '+args.phase,flush=True)

if __name__=='__main__':main()
