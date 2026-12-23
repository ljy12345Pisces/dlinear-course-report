"""Execute remaining recommendations in order; freeze before any new test."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from round3_models import ROOT, IDS, NAMES, RCF, Ridge, RepeatDay, build, make_model, parameter_count
from run_experiments import dump, table, now, synchronize, COLS
from run_round2 import CONFIG as OLD_CONFIG

OUT=ROOT/'round3'
SEEDS=[2021,2022,2023]
HS=[336,96]
LAMBDAS=[.0001,.001,.01,.1,1.,10.]
CONFIG=dict(OLD_CONFIG,version='round3-v1',models=IDS,
    order=['RCF SGD training','ridge fitting and validation','freeze','all new test','benchmark'],
    rcf_zero_mean=['R0','R1','RN'],official_revin={'CY':False,'CV':True},
    cycle=24,ridge_lambdas=LAMBDAS,ridge_priors=['LZ','LP'],ridge_dtype='float64',
    ridge_all_legal_training_windows=True,expected_rcf_fits=60,expected_ridge_candidates=48,
    expected_selected_ridge=8,expected_naive_evaluations=4,expected_new_test_runs=72,
    etth1_interpretation='exploratory after seeing prior-round test',
    etth2_interpretation='exploratory after seeing round-two test')
CONFIG.pop('expected_new_formal_fits',None)
CONFIG.pop('expected_reused_training_checkpoints',None)

def read(p):return json.loads(p.read_text())
def hashes():
    paths=['src/models.py','src/run_experiments.py','src/run_round2.py','src/round2_models.py',
           'src/round3_models.py','src/run_round3.py','round3/protocol.md',
           'vendor/CycleNet/models/CycleNet.py']
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}

class Data:
    def __init__(self,name,device):
        self.name,self.device=name,device
        path=ROOT/'data'/f'{name}.csv'
        self.df=pd.read_csv(path)
        dates=pd.to_datetime(self.df.date)
        assert len(self.df)==17420 and dates.is_unique
        assert (dates.diff().iloc[1:]==pd.Timedelta(hours=1)).all()
        raw=self.df[COLS].to_numpy(np.float64)
        mean,std=raw[:8640].mean(0),raw[:8640].std(0)
        old=read(ROOT/'round2/evidence'/f'{name}_data_audit.json')
        assert old['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        assert old['mean']==mean.tolist() and old['std_ddof0']==std.tolist()
        self.zcpu=((raw[:14400]-mean)/std).astype(np.float32)
        self.z=torch.from_numpy(self.zcpu).to(device)
        self.xview=self.z.unfold(0,336,1).permute(0,2,1)
        dump(OUT/'evidence'/f'{name}_data_audit.json',dict(old,
             absolute_phase_origin=str(dates.iloc[0]),phase_not_reset_at_boundaries=True))
    def split(self,h,split):
        lo,hi={'train':(336,8640),'val':(8640,11520),'test':(11520,14400)}[split]
        t=torch.arange(lo,hi-h+1,device=self.device)
        x=self.xview.index_select(0,t-336).contiguous()
        y=self.z.unfold(0,h,1).permute(0,2,1).index_select(0,t).contiguous()
        assert len(t)=={96:{'train':8209,'val':2785,'test':2785},
                       336:{'train':7969,'val':2545,'test':2545}}[h][split]
        assert int(t[-1])+h==hi
        return x,y,t

@torch.inference_mode()
def evaluate_loss(model,x,y,t):
    model.eval()
    sums=torch.zeros(2,device=x.device,dtype=torch.float64)
    for s in range(0,len(x),32):
        e=(model(x[s:s+32],t[s:s+32])-y[s:s+32]).double()
        sums+=torch.stack([e.square().sum(),e.abs().sum()])
    return (sums/y.numel()).tolist()

def train_one(data,h,mid,seed,splits,replay=False):
    folder=OUT/'runs'/('protocol_replay' if replay else 'formal')/data.name/f'H{h}'/f'{mid}_seed{seed}'
    if (folder/'summary.json').exists():
        assert read(folder/'config.json')['source_sha256']==hashes()
        print('RESUME',data.name,h,mid,seed,flush=True)
        return read(folder/'summary.json')
    folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(CONFIG,dataset=data.name,horizon=h,model_id=mid,seed=seed,
             started_at=now(),source_sha256=hashes(),protocol_replay=replay)
    dump(folder/'config.json',cfg)
    m=build(mid,h,seed).to(data.device)
    if replay:m.Q.requires_grad_(False)
    tx,ty,tt=splits['train'];vx,vy,vt=splits['val']
    opt=torch.optim.Adam(m.parameters(),lr=.005,betas=(.9,.999),eps=1e-8,weight_decay=0)
    rng=torch.Generator(device='cpu').manual_seed(seed)
    best=float('inf');best_epoch=0;wait=0;hist=[]
    synchronize(data.device);wall=time.perf_counter()
    for epoch in range(1,11):
        m.train()
        order=torch.randperm(len(tx),generator=rng).to(data.device)
        order=order[:len(tx)//32*32]
        loss_sum=torch.zeros((),device=data.device,dtype=torch.float64)
        synchronize(data.device);start=time.perf_counter()
        for idx in order.split(32):
            x,y,t=tx.index_select(0,idx),ty.index_select(0,idx),tt.index_select(0,idx)
            opt.zero_grad(set_to_none=True)
            loss=(m(x,t)-y).square().mean()
            loss.backward();opt.step()
            loss_sum+=loss.detach().double()
        synchronize(data.device);ts=time.perf_counter()-start
        start=time.perf_counter();vmse,vmae=evaluate_loss(m,vx,vy,vt)
        synchronize(data.device);vs=time.perf_counter()-start
        tmse=(loss_sum/(len(order)//32)).item()
        assert np.isfinite([tmse,vmse,vmae]).all()
        hist.append(dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train_mse=tmse,
              val_mse=vmse,val_mae=vmae,train_seconds=ts,val_seconds=vs,steps=len(order)//32))
        table(folder/'history.csv',hist)
        if vmse<best:
            best,best_epoch,wait=vmse,epoch,0
            torch.save(dict(state_dict=m.state_dict(),config=cfg,epoch=epoch,val_mse=vmse),folder/'best.pt')
        else:wait+=1
        print(f'RCF {data.name} H{h} {mid} s{seed} e{epoch} train={tmse:.6f} val={vmse:.6f} best={best_epoch}',flush=True)
        opt.param_groups[0]['lr']=.005*.5**(epoch-1)
        if wait>=3:break
    row=dict(dataset=data.name,horizon=h,model_id=mid,model=NAMES[mid],kind='rcf',seed=seed,
          best_val_mse=best,best_epoch=best_epoch,epochs=len(hist),parameters=parameter_count(m),
          train_seconds=sum(r['train_seconds'] for r in hist),val_seconds=sum(r['val_seconds'] for r in hist),
          elapsed_seconds=time.perf_counter()-wall,checkpoint=str((folder/'best.pt').relative_to(ROOT)),
          selected_lambda=None,reused_training=False,finished_at=now())
    dump(folder/'summary.json',row)
    return row

def replay(data):
    splits={s:data.split(96,s) for s in ['train','val']}
    row=train_one(data,96,'R0',2021,splits,replay=True)
    folder=(ROOT/row['checkpoint']).parent
    old=ROOT/'runs/formal/H96/B3_seed2021'
    a=pd.read_csv(folder/'history.csv');b=pd.read_csv(old/'history.csv')
    keys=['epoch','lr','train_mse','val_mse','val_mae','steps']
    assert a[keys].equals(b[keys]),'Frozen-zero RCF trainer failed exact replay'
    sa=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['state_dict']
    sb=torch.load(old/'best.pt',map_location='cpu',weights_only=False)['state_dict']
    assert all(torch.equal(sa['core.'+k],v) for k,v in sb.items())
    assert (sa['Q']==0).all()
    dump(OUT/'evidence/protocol_replay.json',dict(status='PASS',all_epoch_metrics_exact=True,
           core_weights_exact=True,excluded_from_formal_statistics=True))
    print('FROZEN ZERO RCF EXACTLY REPLAYS ORIGINAL DLINEAR',flush=True)

def solve_ridge(gram,cross,muf,muv,m,lam,B0):
    a=gram+m*lam*torch.eye(len(muf),dtype=gram.dtype,device=gram.device)
    rhs=cross+m*lam*B0
    B=torch.cholesky_solve(rhs,torch.linalg.cholesky(a))
    b=muv-muf@B
    residual=((a@B-rhs).norm()/(rhs.norm()+1e-30)).item()
    assert residual<1e-10
    return B,b,residual

def implementation_checks(device):
    torch.manual_seed(19)
    x=torch.randn(5,336,7,device=device)
    t=torch.tensor([336,8641,11522,1443,341],device=device)
    shift=torch.arange(7,device=device)[None,None,:]*.2
    checks=[]
    for h in [96,336]:
        ms={mid:build(mid,h,2021).to(device) for mid in IDS}
        for mid,m in ms.items():
            y=m(x,t)
            assert y.shape==(5,h,7) and torch.isfinite(y).all()
            y.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            assert parameter_count(m)==(2 if mid in ['R0','R1'] else 1)*h*337+168
            assert torch.isfinite(m(torch.ones_like(x),t)).all()
            if mid in ['R1','RN','CV']:
                assert torch.allclose(m(x+shift,t),m(x,t)+shift,rtol=1e-5,atol=5e-6)
        assert torch.equal(ms['R0'](x,t),make_model('B3',h,2021).to(device)(x))
        v=x[:,-1:,:]
        assert torch.equal(ms['R1'](x,t),make_model('B3',h,2021).to(device)(x-v)+v)
        assert torch.equal(ms['RN'](x,t),make_model('B2',h,2021).to(device)(x))
        assert torch.equal(ms['CY'](x,t),make_model('B1',h,2021).to(device)(x))
        # A nonzero periodic table and zero backbone independently test absolute phase.
        m=ms['R0']
        with torch.no_grad():
            m.Q.copy_(torch.arange(168,device=device).reshape(24,7)/31)
            for p in m.core.parameters():p.zero_()
        got=m(x,t)
        ref=torch.stack([torch.stack([m.template()[int(ti+j)%24] for j in range(h)]) for ti in t])
        assert torch.equal(got,ref) and torch.equal(m(x,t+24),got)
        checks.append(dict(horizon=h,zero_cycle_equivalence=True,absolute_phase_loop_exact=True,
                           finite_forward_backward=True,constant_input_finite=True,shift_equivariance=True))
    # Independent augmented least-squares check of the centered, unpenalized-intercept solve.
    rng=np.random.default_rng(32)
    F=rng.normal(size=(31,6));V=rng.normal(size=(31,4));B0=rng.normal(size=(6,4));lam=.07
    fc=F-F.mean(0);vc=V-V.mean(0)
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float64,device=device)
    B,b,res=solve_ridge(tensor(fc.T@fc),tensor(fc.T@vc),tensor(F.mean(0)),tensor(V.mean(0)),31,lam,tensor(B0))
    aa=np.vstack([np.c_[F,np.ones(31)],np.c_[np.sqrt(31*lam)*np.eye(6),np.zeros(6)]])
    vv=np.vstack([V,np.sqrt(31*lam)*B0])
    independent=np.linalg.lstsq(aa,vv,rcond=None)[0]
    assert np.allclose(B.cpu(),independent[:6],rtol=1e-11,atol=1e-11)
    assert np.allclose(b.cpu(),independent[-1],rtol=1e-11,atol=1e-11)
    dump(OUT/'evidence/implementation_checks.json',dict(status='PASS',rcf=checks,
         ridge_augmented_least_squares_match=True,small_ridge_stationarity_residual=res))
    print('ROUND3 IMPLEMENTATION CHECKS PASS',flush=True)

def train_rcf(datasets):
    rows=[]
    for data in datasets.values():
        for h in HS:
            splits={s:data.split(h,s) for s in ['train','val']}
            for seed in SEEDS:
                for mid in IDS:rows.append(train_one(data,h,mid,seed,splits))
            del splits
    assert len(rows)==60
    table(OUT/'results/rcf_validation_per_run.csv',rows)
    print('RECOMMENDATION 2 COMPLETE: 60 RCF FORMAL FITS; TEST NOT READ',flush=True)
    return rows

def fit_ridges(datasets):
    selected=[];candidates=[];statrows=[]
    for data in datasets.values():
        for h in HS:
            x,y,t=data.split(h,'train')
            vx,vy,vt=data.split(h,'val')
            m=len(x)*7;d=336
            gram=torch.zeros(d,d,dtype=torch.float64,device=data.device)
            cross=torch.zeros(d,h,dtype=torch.float64,device=data.device)
            sf=torch.zeros(d,dtype=torch.float64,device=data.device)
            sv=torch.zeros(h,dtype=torch.float64,device=data.device)
            synchronize(data.device);start=time.perf_counter()
            for s in range(0,len(x),128):
                xx=x[s:s+128].double();v=xx[:,-1:,:]
                F=(xx-v).permute(0,2,1).reshape(-1,d)
                V=(y[s:s+128].double()-v).permute(0,2,1).reshape(-1,h)
                gram.addmm_(F.T,F);cross.addmm_(F.T,V);sf+=F.sum(0);sv+=V.sum(0)
            muf,muv=sf/m,sv/m
            gram-=m*torch.outer(muf,muf);cross-=m*torch.outer(muf,muv)
            gram=(gram+gram.T)/2
            synchronize(data.device);stats_s=time.perf_counter()-start
            folder=OUT/'runs/ridge'/data.name/f'H{h}'
            folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/'training_statistics.npz',gram=gram.cpu().numpy(),cross=cross.cpu().numpy(),
                     mean_f=muf.cpu().numpy(),mean_v=muv.cpu().numpy(),n_samples=m)
            statrows.append(dict(dataset=data.name,horizon=h,n_windows=len(x),n_channel_samples=m,
                  min_origin=int(t[0]),max_origin=int(t[-1]),max_target_row=int(t[-1])+h-1,
                  statistics_seconds=stats_s,dtype='float64'))
            for mid in ['LZ','LP']:
                B0=torch.zeros(d,h,dtype=torch.float64,device=data.device)
                if mid=='LP':B0[312+torch.arange(h,device=data.device)%24,torch.arange(h,device=data.device)]=1
                group=[]
                for i,lam in enumerate(LAMBDAS):
                    sub=folder/mid/f'lambda_{i}'
                    sub.mkdir(parents=True,exist_ok=True)
                    synchronize(data.device);start=time.perf_counter()
                    B,b,res=solve_ridge(gram,cross,muf,muv,m,lam,B0)
                    synchronize(data.device);solve_s=time.perf_counter()-start
                    model=Ridge(B,b)
                    start=time.perf_counter();vmse,vmae=evaluate_loss(model,vx,vy,vt)
                    synchronize(data.device);vs=time.perf_counter()-start
                    cfg=dict(CONFIG,dataset=data.name,horizon=h,model_id=mid,selected_lambda=lam,
                             source_sha256=hashes(),n_channel_samples=m)
                    torch.save(dict(state_dict=model.state_dict(),config=cfg),sub/'best.pt')
                    dump(sub/'config.json',cfg)
                    row=dict(dataset=data.name,horizon=h,model_id=mid,model=NAMES[mid],kind='ridge',seed=None,
                      best_val_mse=vmse,best_epoch=None,epochs=None,parameters=h*337,
                      train_seconds=solve_s,val_seconds=vs,elapsed_seconds=solve_s+vs,
                      checkpoint=str((sub/'best.pt').relative_to(ROOT)),selected_lambda=lam,
                      reused_training=False,finished_at=now())
                    dump(sub/'summary.json',dict(row,val_mae=vmae,normal_equation_relative_residual=res))
                    candidates.append(dict(row,val_mae=vmae,normal_equation_relative_residual=res))
                    group.append(row)
                    print(f'RIDGE {data.name} H{h} {mid} lambda={lam:g} val={vmse:.6f} residual={res:.3e}',flush=True)
                chosen=min(group,key=lambda r:r['best_val_mse'])
                selected.append(chosen)
                dump(folder/mid/'selection.json',dict(selected=chosen,selection='validation MSE only; grid order breaks exact ties'))
                print('RIDGE SELECTED',data.name,h,mid,chosen['selected_lambda'],flush=True)
            naive=RepeatDay(h).to(data.device)
            vmse,_=evaluate_loss(naive,vx,vy,vt)
            selected.append(dict(dataset=data.name,horizon=h,model_id='P24',model=NAMES['P24'],kind='naive',seed=None,
                best_val_mse=vmse,best_epoch=None,epochs=None,parameters=0,train_seconds=0.,val_seconds=0.,
                elapsed_seconds=0.,checkpoint=None,selected_lambda=None,reused_training=False,finished_at=now()))
            del x,y,vx,vy
    assert len(candidates)==48 and len(selected)==12
    table(OUT/'results/ridge_candidate_validation.csv',candidates)
    table(OUT/'results/ridge_training_statistics.csv',statrows)
    table(OUT/'results/ridge_selected_validation.csv',selected)
    print('RECOMMENDATION 3 COMPLETE: 48 CANDIDATES, 8 SELECTED SOLUTIONS, 4 NAIVE CONTROLS',flush=True)
    return selected

def load_model(row,device):
    h=int(row['horizon']);mid=row['model_id']
    if mid=='P24':return RepeatDay(h).to(device).eval()
    cp=torch.load(ROOT/row['checkpoint'],map_location=device,weights_only=False)
    if mid in ['LZ','LP']:
        state=cp['state_dict'];model=Ridge(state['B'],state['b'])
    else:
        model=build(mid,h,int(row['seed'])).to(device)
        model.load_state_dict(cp['state_dict'])
    return model.eval()

@torch.inference_mode()
def evaluate_all(datasets):
    frozen=read(OUT/'results/frozen_evaluation.json')
    assert frozen['source_sha256']==hashes()
    rows=frozen['checkpoints'];tests=[];gs=[];cs=[];hs=[]
    for data in datasets.values():
        for h in HS:
            x,y,t=data.split(h,'test')
            target=y.cpu().numpy();origins=t.cpu().numpy()
            old=ROOT/'round2/predictions'/data.name/f'H{h}'
            assert np.array_equal(target,np.load(old/'targets.npy',mmap_mode='r'))
            assert np.array_equal(origins,np.load(old/'origins.npy'))
            groups=np.load(old/'group_ids.npy')
            out=OUT/'predictions'/data.name/f'H{h}'
            out.mkdir(parents=True,exist_ok=True)
            for name,arr in [('targets',target),('origins',origins),('group_ids',groups)]:np.save(out/f'{name}.npy',arr)
            for row in [r for r in rows if r['dataset']==data.name and r['horizon']==h]:
                mid=row['model_id'];seed=row['seed'];tag=mid if seed is None else f'{mid}_seed{seed}'
                folder=out/tag;folder.mkdir(parents=True,exist_ok=True)
                model=load_model(row,data.device)
                pred=np.concatenate([model(x[s:s+32],t[s:s+32]).cpu().numpy() for s in range(0,len(x),32)])
                assert pred.shape==target.shape and pred.dtype==np.float32 and np.isfinite(pred).all()
                np.save(folder/'predictions.npy',pred)
                if row['kind']=='rcf':np.save(folder/'cycle_template.npy',model.template().detach().cpu().numpy())
                e=(pred-target).astype(np.float64);sq=e*e;ab=abs(e)
                wmse,wmae=sq.mean((1,2)),ab.mean((1,2))
                result=dict(row,test_mse=float(wmse.mean()),test_mae=float(wmae.mean()),n_windows=len(x),
                            prediction_path=str((folder/'predictions.npy').relative_to(ROOT)))
                dump(folder/'metrics.json',result);tests.append(result)
                table(folder/'window_metrics.csv',[dict(origin=int(o),group=['low','medium','high'][int(g)],
                            mse=float(a),mae=float(b)) for o,g,a,b in zip(origins,groups,wmse,wmae)])
                ident=dict(dataset=data.name,horizon=h,model_id=mid,seed=seed,kind=row['kind'])
                for g in range(3):
                    mask=groups==g
                    gs.append(dict(ident,group=['low','medium','high'][g],n=int(mask.sum()),
                                   mse=float(wmse[mask].mean()),mae=float(wmae[mask].mean())))
                for c,col in enumerate(COLS):
                    cs.append(dict(ident,channel=col,mse=float(sq[:,:,c].mean()),mae=float(ab[:,:,c].mean())))
                for step,(a,b) in enumerate(zip(sq.mean((0,2)),ab.mean((0,2)))):
                    hs.append(dict(ident,step=step+1,mse=float(a),mae=float(b)))
                print(f'TEST {data.name} H{h} {tag} MSE={result["test_mse"]:.6f} MAE={result["test_mae"]:.6f}',flush=True)
            del x,y
    assert len(tests)==72
    for name,rs in [('test_per_run',tests),('group_per_run',gs),('channel_per_run',cs),('horizon_per_run',hs)]:
        table(OUT/'results'/f'{name}.csv',rs)
    print('ALL 72 NEW TEST RUNS COMPLETE; NO TUNING FOLLOWS',flush=True)

@torch.inference_mode()
def benchmark(data):
    from round2_models import build as oldbuild
    old=pd.read_csv(ROOT/'round2/results/test_per_run.csv')
    new=read(OUT/'results/frozen_evaluation.json')['checkpoints']
    rows=[]
    for h in HS:
        models=[]
        for mid in IDS+['LZ','LP','P24']:
            r=next(r for r in new if r['dataset']=='ETTh1' and r['horizon']==h and r['model_id']==mid
                   and (r['seed'] in [2021,None]))
            models.append((mid,load_model(r,data.device),int(r['parameters']),False))
        for mid in ['C0','C1','C3','N','S']:
            r=old[(old.dataset=='ETTh1')&(old.horizon==h)&(old.model_id==mid)&(old.seed==2021)].iloc[0]
            model=oldbuild(mid,h,2021).to(data.device).eval()
            model.load_state_dict(torch.load(ROOT/r.checkpoint,map_location=data.device,weights_only=False)['state_dict'])
            models.append((mid,model,int(r.parameters),True))
        for mid,model,nparam,legacy in models:
            for batch in [1,32]:
                x=data.xview[:batch].contiguous();t=torch.arange(336,336+batch,device=data.device)
                forward=lambda:model(x) if legacy else model(x,t)
                for _ in range(50):forward()
                synchronize(data.device);blocks=[]
                for _ in range(5):
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(200):forward()
                    b.record();b.synchronize();blocks.append(a.elapsed_time(b)/200)
                rows.append(dict(dataset='ETTh1',horizon=h,model_id=mid,batch=batch,parameters=nparam,
                   median_ms=float(np.median(blocks)),min_ms=min(blocks),max_ms=max(blocks),
                   **{f'block{i+1}_ms':v for i,v in enumerate(blocks)}))
                print('BENCH',h,mid,batch,round(np.median(blocks),6),flush=True)
    assert len(rows)==52
    table(OUT/'results/forward_benchmark.csv',rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['check','train','evaluate','benchmark','all'],default='all')
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args()
    assert torch.cuda.is_available()
    torch.cuda.set_device(args.device);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True);(OUT/'evidence').mkdir(exist_ok=True)
    for name in ['DLinear_实验报告.md','DLinear_项目现有贡献.md']:
        dest=OUT/'evidence'/('before_'+name)
        if not dest.exists():shutil.copyfile(ROOT.parent/name,dest)
    manifest=OUT/'evidence/execution_manifest.json'
    if not manifest.exists():
        dump(manifest,dict(started_at=now(),command=vars(args),config=CONFIG,source_sha256=hashes(),
            python=os.sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(args.device),
            cyclenet_commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/CycleNet'),'rev-parse','HEAD'],text=True).strip()))
    else:assert read(manifest)['source_sha256']==hashes()
    datasets={name:Data(name,args.device) for name in ['ETTh1','ETTh2']}
    if args.phase in ['check','all']:implementation_checks(args.device)
    if args.phase in ['train','all']:
        replay(datasets['ETTh1'])
        rcf=train_rcf(datasets)
        ridge=fit_ridges(datasets)
        rows=rcf+ridge
        assert len(rows)==72
        path=OUT/'results/frozen_evaluation.json'
        if not path.exists():
            dump(path,dict(frozen_at=now(),config=CONFIG,checkpoints=rows,source_sha256=hashes(),
                  test_used_for_selection=False,rcf_new_fits=60,ridge_candidates=48,selected_ridge=8,naive=4))
        else:assert read(path)['source_sha256']==hashes()
        print('ALL NEW CHOICES FROZEN; STARTING TEST ONLY NOW',flush=True)
    if args.phase in ['evaluate','all']:evaluate_all(datasets)
    if args.phase in ['benchmark','all']:benchmark(datasets['ETTh1'])
    dump(OUT/'evidence'/f'phase_{args.phase}_completion.json',dict(status='COMPLETE',finished_at=now()))
    print('ROUND3 PHASE COMPLETE',args.phase,flush=True)

if __name__=='__main__':main()
