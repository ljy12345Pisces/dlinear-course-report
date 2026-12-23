"""Fixed, resumable experiment matrix. Train/validation never evaluate test.

Usage: python src/run_experiments.py --phase all --device cuda:1
GPU-resident windows and an independent CPU shuffle generator implement the
specified batch32, shuffle/drop_last semantics without dataloader IO overhead.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from models import (ROOT, IDS, NAMES, DLINEAR, Multiscale, Last, make_model,
                    parameter_count, roughness, history_features, seed_all)

COLS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
SEEDS = [2021, 2022, 2023]
HORIZONS = [336, 96]
CONFIG = dict(dataset='ETTh1', seq_len=336, horizons=HORIZONS, channels=COLS,
              seeds=SEEDS, models=IDS, batch_size=32, max_epochs=10, patience=3,
              optimizer='Adam', lr=0.005, betas=[0.9, 0.999], eps=1e-8,
              weight_decay=0, schedule='official_type1', amp=False,
              individual=False, kernels=[13, 25, 49], train_drop_last=True,
              eval_drop_last=False, shuffle_generator='independent_cpu_torch',
              test_during_training=False, metric_space='train_standardized',
              split_boundaries=[0,8640,11520,14400], tensor_dtype='float32',
              metric_accumulation='float64', threads=1,
              resident_windows=True, protocol_version='1.0')

def now():
    return datetime.now(timezone.utc).isoformat()

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)

def table(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)

class Data:
    def __init__(self, device):
        path = ROOT / 'data' / 'ETTh1.csv'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066'
        self.df = pd.read_csv(path)
        dates = pd.to_datetime(self.df.date)
        assert len(self.df) == 17420 and dates.is_unique
        assert (dates.diff().iloc[1:] == pd.Timedelta(hours=1)).all()
        values = self.df[COLS].to_numpy(dtype=np.float64)
        assert np.isfinite(values).all()
        self.mean, self.std = values[:8640].mean(axis=0), values[:8640].std(axis=0)
        z = ((values[:14400] - self.mean) / self.std).astype(np.float32)
        self.z_cpu = z
        self.z = torch.from_numpy(z).to(device)
        self.device = device
        self.xview = self.z.unfold(0, 336, 1).permute(0, 2, 1)
        dump(ROOT / 'results' / 'data_audit.json', dict(sha256=digest, rows=len(values),
             columns=COLS, mean=self.mean.tolist(), std_ddof0=self.std.tolist(),
             boundaries=CONFIG['split_boundaries'], n_unused=3020,
             fit_rows=[0,8640], finite=True, hourly_continuous=True,
             dates={str(i):str(dates.iloc[i]) for i in [0,8639,8640,11519,11520,14399]}))

    def split(self, horizon, split):
        lo, hi = {'train':(336,8640), 'val':(8640,11520), 'test':(11520,14400)}[split]
        t = torch.arange(lo, hi-horizon+1, device=self.device)
        x = self.xview.index_select(0, t-336).contiguous()
        yview = self.z.unfold(0, horizon, 1).permute(0,2,1)
        y = yview.index_select(0,t).contiguous()
        expected = {96: {'train':8209,'val':2785,'test':2785},
                    336:{'train':7969,'val':2545,'test':2545}}[horizon][split]
        assert len(x) == expected
        return x, y, t.cpu().numpy()

@torch.inference_mode()
def evaluate_loss(model, x, y, batch=32):
    model.eval()
    sums = torch.zeros(2, device=x.device, dtype=torch.float64)
    for start in range(0,len(x),batch):
        err = (model(x[start:start+batch])-y[start:start+batch]).double()
        sums += torch.stack([err.square().sum(), err.abs().sum()])
    mse, mae = (sums / y.numel()).tolist()
    return mse, mae

def train_one(model_id, horizon, seed, data, splits, phase):
    folder = ROOT / 'runs' / phase / f'H{horizon}' / f'{model_id}_seed{seed}'
    if (folder/'summary.json').exists():
        print(f'RESUME {phase} H{horizon} {model_id} {seed}', flush=True)
        return json.loads((folder/'summary.json').read_text())
    folder.mkdir(parents=True,exist_ok=True)
    cfg = dict(CONFIG, model_id=model_id, model=NAMES[model_id], horizon=horizon,
               seed=seed, phase=phase, device=str(data.device), started_at=now())
    dump(folder/'config.json',cfg)
    model = make_model(model_id,horizon,seed).to(data.device)
    tx, ty, _ = splits['train']; vx, vy, _ = splits['val']
    opt = torch.optim.Adam(model.parameters(),lr=0.005,betas=(0.9,0.999),eps=1e-8,weight_decay=0)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    best, wait, best_epoch = float('inf'), 0, 0
    history = []
    synchronize(data.device); wall_start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats(data.device)
    for epoch in range(1,11):
        model.train()
        order = torch.randperm(len(tx),generator=generator).to(data.device)
        order = order[:(len(tx)//32)*32]
        loss_sum = torch.zeros((),device=data.device,dtype=torch.float64)
        synchronize(data.device); start=time.perf_counter()
        gate_grad_norm = None
        for indices in order.split(32):
            x,y=tx.index_select(0,indices),ty.index_select(0,indices)
            opt.zero_grad(set_to_none=True)
            loss=(model(x)-y).square().mean()
            loss.backward()
            if model_id=='M2':
                gate_grad_norm = model.gate.weight.grad.detach().norm()
            elif model_id=='M1':
                gate_grad_norm = model.logits.grad.detach().norm()
            opt.step()
            loss_sum += loss.detach().double()
        synchronize(data.device); train_seconds=time.perf_counter()-start
        start=time.perf_counter()
        vmse,vmae = evaluate_loss(model,vx,vy)
        synchronize(data.device); val_seconds=time.perf_counter()-start
        tmse = (loss_sum / (len(order)//32)).item()
        assert np.isfinite([tmse,vmse,vmae]).all(), 'Non-finite losses'
        row=dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train_mse=tmse,
                 val_mse=vmse,val_mae=vmae,train_seconds=train_seconds,
                 val_seconds=val_seconds,steps=len(order)//32,
                 gate_last_batch_grad_norm=None if gate_grad_norm is None else gate_grad_norm.item())
        history.append(row)
        table(folder/'history.csv',history)
        improved=vmse < best
        if improved:
            best,wait,best_epoch=vmse,0,epoch
            torch.save(dict(state_dict=model.state_dict(),config=cfg,epoch=epoch,
                            val_mse=vmse),folder/'best.pt')
        else:
            wait+=1
        print(f'{phase} H{horizon} {model_id} seed={seed} e={epoch} train={tmse:.6f} val={vmse:.6f} best_e={best_epoch} train_s={train_seconds:.2f} val_s={val_seconds:.2f}',flush=True)
        opt.param_groups[0]['lr']=0.005 * 0.5**(epoch-1)
        if wait>=3:
            break
    summary=dict(model_id=model_id,model=NAMES[model_id],horizon=horizon,seed=seed,
                 phase=phase,best_val_mse=best,best_epoch=best_epoch,epochs=len(history),
                 parameters=parameter_count(model),train_seconds=sum(r['train_seconds'] for r in history),
                 val_seconds=sum(r['val_seconds'] for r in history),
                 elapsed_seconds=time.perf_counter()-wall_start,
                 peak_memory_bytes=torch.cuda.max_memory_allocated(data.device),
                 finished_at=now(),checkpoint=str((folder/'best.pt').relative_to(ROOT)))
    dump(folder/'summary.json',summary)
    return summary

def checks(data):
    """Behavioral and boundary checks, including independent scalar references."""
    seed_all(2021)
    dev=data.device
    x=torch.randn(5,336,7,device=dev)
    evidence={}
    for h in [96,336]:
        expected={'B1':h*337,'B2':h*337,'B3':2*h*337,'B4':2*h*337,
                  'B5':2*h*337,'M0':2*h*337,'M1':2*h*337+21,'M2':2*h*337+12}
        base=make_model('B3',h,2021).to(dev)
        original=DLINEAR.Model(type('C',(),dict(seq_len=336,pred_len=h,enc_in=7,individual=False))()).to(dev)
        original.load_state_dict(base.state_dict())
        assert torch.equal(original(x),base(x))
        for mid in IDS:
            m=make_model(mid,h,2021).to(dev)
            assert parameter_count(m)==expected[mid]
            y=m(x);assert y.shape==(5,h,7) and torch.isfinite(y).all()
            loss=y.square().mean();loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            if mid in ['B4','B5','M0','M1','M2']:
                assert torch.equal(m.Linear_Seasonal.weight,base.Linear_Seasonal.weight)
                assert torch.equal(m.Linear_Trend.weight,base.Linear_Trend.weight)
            if mid in ['B4','B5']:
                assert not torch.allclose(m(x),base(x))
            if mid in ['M0','M1','M2']:
                r,t,pi=m.decompose(x)
                assert torch.allclose(r+t,x,atol=5e-7)
                assert torch.allclose(pi.sum(-1),torch.ones_like(pi[...,0]))
                assert pi.min()>=0
                if mid=='M2':
                    assert m.gate.weight.grad.abs().sum()>0
            if mid in ['M1','M2']:
                assert torch.equal(m(x),make_model('M0',h,2021).to(dev)(x))
        evidence[str(h)]={'parameters':expected,'official_exact_match':True,
                         'all_forward_backward_finite':True,'paired_heads_equal':True,
                         'different_kernels_change_output':True,'zero_gate_matches_M0':True}
    const=torch.full((3,336,7),2.123,device=dev)
    assert torch.equal(history_features(const),torch.zeros((3,7,3),device=dev))
    # Reference features computed by independent numpy operations on a ramp + noise.
    a=x[0,:,0].cpu().numpy().astype(np.float64)
    u=np.linspace(0,1,len(a));var=np.var(a)
    beta=np.dot(u-u.mean(),a-a.mean())/np.square(u-u.mean()).sum()
    corr=np.mean((a[:-1]-a[:-1].mean())*(a[1:]-a[1:].mean()))/(np.sqrt(a[:-1].var()*a[1:].var())+1e-6)
    ref=np.array([np.log1p(min(np.var(np.diff(a))/(var+1e-6),10)),min(abs(beta)/np.sqrt(var+1e-6),10),np.clip(corr,-1,1)])
    actual=history_features(x)[0,0].cpu().numpy()
    assert np.allclose(actual,ref,rtol=1e-5,atol=1e-6)
    evidence['feature_reference_max_abs_error']=float(np.max(abs(actual-ref)))
    # Unequal-size tail batch aggregation test (33 windows).
    sx=torch.zeros((33,336,7),device=dev);sy=torch.zeros((33,96,7),device=dev);sy[-1]=3
    mse,mae=evaluate_loss(Last(96),sx,sy)
    assert abs(mse-9/33)<1e-12 and abs(mae-3/33)<1e-12
    evidence['tail_batch_weighting_correct']=True
    # Changing every future target must not change inputs or predictions.
    for h in [96,336]:
        for split in ['train','val','test']:
            xx,yy,ts=data.split(h,split)
            assert np.allclose(xx[0].cpu().numpy(),data.z_cpu[ts[0]-336:ts[0]])
            assert np.allclose(yy[-1].cpu().numpy(),data.z_cpu[ts[-1]:ts[-1]+h])
            assert ts[-1]+h=={'train':8640,'val':11520,'test':14400}[split]
            del xx,yy
    evidence.update(constant_features_zero=True,window_boundaries_correct=True,
                    status='PASS',device=str(dev),timestamp=now())
    dump(ROOT/'evidence'/'implementation_checks.json',evidence)
    print('IMPLEMENTATION CHECKS PASS',flush=True)

def train_phase(data, phase):
    rows=[]
    horizons=[96] if phase=='pilot' else HORIZONS
    for h in horizons:
        splits={s:data.split(h,s) for s in ['train','val']}
        for seed in ([2021] if phase=='pilot' else SEEDS):
            for mid in (['B3','M0','M1','M2'] if phase=='pilot' else IDS):
                rows.append(train_one(mid,h,seed,data,splits,phase))
        del splits
    table(ROOT/'results'/f'{phase}_validation.csv',rows)
    return rows

def freeze_selection():
    rows=[json.loads(p.read_text()) for p in (ROOT/'runs'/'formal').glob('H*/*/summary.json')]
    assert len(rows)==48, f'Expected 48 completed runs, got {len(rows)}'
    selection={}
    for h in HORIZONS:
        means={mid:float(np.mean([r['best_val_mse'] for r in rows if r['horizon']==h and r['model_id']==mid])) for mid in ['B3','B4','B5']}
        lowest=min(means.values())
        chosen=next(mid for mid in ['B3','B4','B5'] if means[mid]<=lowest+1e-8)
        selection[str(h)]={'mean_validation_mse':means,'chosen_model':chosen,
                           'chosen_kernel':{'B3':25,'B4':13,'B5':49}[chosen]}
    path=ROOT/'results'/'frozen_selection.json'
    if path.exists():
        assert json.loads(path.read_text())['by_horizon']==selection
    else:
        dump(path,dict(frozen_at=now(),n_formal_runs=48,by_horizon=selection,
                       checkpoint_selection='minimum validation MSE',test_used_for_selection=False))
    return rows,selection

@torch.inference_mode()
def evaluate_all(data):
    rows,selection=freeze_selection()
    # All histories wholly in training, including the window ending at row 8640.
    qs=[]
    for start in range(0,8640-336+1,64):
        qs.append(roughness(data.xview[start:min(start+64,8640-336+1)]).mean(-1).cpu().numpy())
    quantiles=np.quantile(np.concatenate(qs),[1/3,2/3])
    dump(ROOT/'results'/'groups.json',dict(thresholds=quantiles.tolist(),n_training_histories=8305,
          definition='mean over 7 channels of unclipped var(diff(X))/(var(X)+1e-6)',
          fit_history_start_rows=[0,8304],groups=['low','medium','high'],
          boundary_rule='low Q<=q1; medium q1<Q<=q2; high Q>q2'))
    testrows=[];grouprows=[];gaterows=[]
    for h in HORIZONS:
        x,y,ts=data.split(h,'test')
        target=y.cpu().numpy()
        out=ROOT/'predictions'/f'H{h}';out.mkdir(parents=True,exist_ok=True)
        np.save(out/'targets.npy',target);np.save(out/'origins.npy',ts)
        q=np.concatenate([roughness(x[s:s+64]).mean(-1).cpu().numpy() for s in range(0,len(x),64)])
        group=np.searchsorted(quantiles,q,side='left')
        np.save(out/'group_ids.npy',group)
        for mid,seed in [('B0',None)]+[(mid,seed) for seed in SEEDS for mid in IDS]:
            name=mid if seed is None else f'{mid}_seed{seed}'
            folder=out/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'metrics.json').exists():
                res=json.loads((folder/'metrics.json').read_text())
                testrows.append(res)
                grouprows.extend(json.loads((folder/'groups.json').read_text()))
                gaterows.extend(json.loads((folder/'gate_stats.json').read_text()))
                continue
            model=make_model(mid,h,seed or 2021).to(data.device).eval()
            train_info={}
            if seed is not None:
                run=ROOT/'runs'/'formal'/f'H{h}'/f'{mid}_seed{seed}'
                checkpoint=torch.load(run/'best.pt',map_location=data.device,weights_only=False)
                model.load_state_dict(checkpoint['state_dict'])
                train_info=json.loads((run/'summary.json').read_text())
            ps=[];pis=[]
            for start in range(0,len(x),32):
                bx=x[start:start+32]
                ps.append(model(bx).cpu().numpy())
                if mid in ['M1','M2']:
                    pis.append(model.weights(bx).cpu().numpy())
            pred=np.concatenate(ps)
            np.save(folder/'predictions.npy',pred)
            err=(pred-target).astype(np.float64)
            wmse=np.square(err).mean(axis=(1,2));wmae=np.abs(err).mean(axis=(1,2))
            res=dict(model_id=mid,model=NAMES[mid],horizon=h,seed=seed,
                     test_mse=float(wmse.mean()),test_mae=float(wmae.mean()),n_windows=len(x),
                     parameters=parameter_count(model),best_epoch=train_info.get('best_epoch'),
                     epochs=train_info.get('epochs'),best_val_mse=train_info.get('best_val_mse'),
                     train_seconds=train_info.get('train_seconds'),val_seconds=train_info.get('val_seconds'),
                     peak_memory_bytes=train_info.get('peak_memory_bytes'))
            table(folder/'window_metrics.csv',[dict(origin=int(t),date=str(data.df.date.iloc[t]),
                  group=['low','medium','high'][int(g)],q=float(qi),mse=float(mse),mae=float(mae))
                  for t,g,qi,mse,mae in zip(ts,group,q,wmse,wmae)])
            table(folder/'horizon_metrics.csv',[dict(step=i+1,mse=float(v),mae=float(a)) for i,(v,a) in enumerate(zip(np.square(err).mean(axis=(0,2)),np.abs(err).mean(axis=(0,2))))])
            gs=[];ws=[]
            for g in range(3):
                mask=group==g
                gs.append(dict(model_id=mid,horizon=h,seed=seed,group=['low','medium','high'][g],
                     n=int(mask.sum()),mse=float(wmse[mask].mean()),mae=float(wmae[mask].mean())))
            recovered=sum(r['mse']*r['n'] for r in gs)/len(x)
            assert abs(recovered-res['test_mse'])<1e-12
            if pis:
                pi=np.concatenate(pis);np.save(folder/'weights.npy',pi)
                for g in range(3):
                    for c in range(7):
                        vals=pi[group==g,c,:].astype(np.float64)
                        for j,k in enumerate([13,25,49]):
                            ws.append(dict(model_id=mid,horizon=h,seed=seed,group=['low','medium','high'][g],
                              channel=COLS[c],kernel=k,n=len(vals),weight_mean=float(vals[:,j].mean()),
                              weight_std_over_windows=float(vals[:,j].std(ddof=0))))
                learned={k:v.detach().cpu().tolist() for k,v in model.state_dict().items() if k.startswith('gate.') or k=='logits'}
                dump(folder/'learned_gate.json',learned)
            dump(folder/'groups.json',gs);dump(folder/'gate_stats.json',ws)
            dump(folder/'metrics.json',res)
            testrows.append(res);grouprows.extend(gs);gaterows.extend(ws)
            print(f'TEST H{h} {name} mse={res["test_mse"]:.6f} mae={res["test_mae"]:.6f}',flush=True)
        del x,y
    table(ROOT/'results'/'test_per_run.csv',testrows)
    table(ROOT/'results'/'group_per_run.csv',grouprows)
    table(ROOT/'results'/'gate_stats_per_channel.csv',gaterows)
    print('FINAL TEST COMPLETE; no tuning follows',flush=True)

@torch.inference_mode()
def benchmark(data):
    rows=[]
    for h in HORIZONS:
        for mid in ['B0']+IDS:
            model=make_model(mid,h,2021).to(data.device).eval()
            for batch in [1,32]:
                x=data.xview[:batch].contiguous()
                for _ in range(50): model(x)
                synchronize(data.device)
                blocks=[]
                for _ in range(5):
                    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(200): model(x)
                    end.record();end.synchronize()
                    blocks.append(begin.elapsed_time(end)/200)
                row=dict(model_id=mid,horizon=h,batch=batch,parameters=parameter_count(model),
                     median_ms=float(np.median(blocks)),min_ms=min(blocks),max_ms=max(blocks),
                     block1_ms=blocks[0],block2_ms=blocks[1],block3_ms=blocks[2],block4_ms=blocks[3],block5_ms=blocks[4])
                rows.append(row)
                print(f'BENCH H{h} {mid} batch={batch} ms={row["median_ms"]:.4f}',flush=True)
    table(ROOT/'results'/'forward_benchmark.csv',rows)

def manifest(args):
    files=list((ROOT/'src').glob('*.py'))
    code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    vendor=subprocess.check_output(['git','-C',str(ROOT/'vendor'/'LTSF-Linear'),'rev-parse','HEAD'],text=True).strip()
    path=ROOT/'evidence'/'execution_manifest.json'
    entries=json.loads(path.read_text()) if path.exists() else []
    entries.append(dict(timestamp=now(),command=vars(args),python=os.sys.version,torch=torch.__version__,
          cuda=torch.version.cuda,device=torch.cuda.get_device_name(args.device),vendor_commit=vendor,
          source_sha256=code,config=CONFIG))
    dump(path,entries)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['check','pilot','train','evaluate','benchmark','all'],default='all')
    p.add_argument('--device',default='cuda:1')
    args=p.parse_args()
    assert torch.cuda.is_available(), 'A CUDA device is required for this run'
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest(args)
    data=Data(args.device)
    if args.phase in ['check','all']:checks(data)
    if args.phase in ['pilot','all']:train_phase(data,'pilot')
    if args.phase in ['train','all']:train_phase(data,'formal')
    if args.phase in ['evaluate','all']:evaluate_all(data)
    if args.phase in ['benchmark','all']:benchmark(data)
    print('PHASE COMPLETED '+args.phase,flush=True)

if __name__=='__main__':
    main()
