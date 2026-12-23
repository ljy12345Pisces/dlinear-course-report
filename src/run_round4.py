"""Evaluate all previously frozen models on the unused chronological tail."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import ROOT, roughness
from round2_models import build as build2
from run_round3 import load_model as load3
from run_experiments import COLS, dump, table, now

OUT = ROOT / 'round4'
MODELS = ['C0','C1','C2','C3','N','S','R0','R1','RN','CY','CV','LZ','LP','P24']
COMPARISONS = [('LZ','N'),('LZ','S'),('LP','LZ'),('R1','C1'),('RN','N'),('C3','C1')]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def key(r):
    return (r['dataset'], int(r['horizon']), r['model_id'],
            None if pd.isna(r.get('seed')) else int(r['seed']))


def freeze():
    paths = ['src/run_round4.py', 'round4/protocol.md', 'src/models.py',
             'src/round2_models.py', 'src/round3_models.py', 'src/run_round3.py',
             'src/run_experiments.py', 'src/run_round2.py',
             'vendor/LTSF-Linear/models/Linear.py', 'vendor/LTSF-Linear/models/NLinear.py',
             'vendor/LTSF-Linear/models/DLinear.py', 'vendor/SparseTSF/models/SparseTSF.py',
             'vendor/CycleNet/models/CycleNet.py',
             'round2/results/frozen_evaluation.json', 'round3/results/frozen_evaluation.json',
             'round3/results/comparison_per_run.csv',
             'round2/results/ETTh1_groups.json', 'round2/results/ETTh2_groups.json',
             'round2/evidence/ETTh1_data_audit.json', 'round2/evidence/ETTh2_data_audit.json',
             'data/ETTh1.csv', 'data/ETTh2.csv']
    for rnd in ['round2','round3']:
        previous = read(ROOT/rnd/'results/frozen_evaluation.json')
        for name, digest in previous['source_sha256'].items():
            p = ROOT/name if name.startswith(('src/','vendor/','round3/')) else ROOT/'src'/name
            assert sha(p) == digest, f'Previous frozen source changed: {p}'
    old = {key(r): r for r in pd.read_csv(ROOT/'round3/results/comparison_per_run.csv').to_dict('records')}
    rows = []
    for rnd in ['round2','round3']:
        for r in read(ROOT/rnd/'results/frozen_evaluation.json')['checkpoints']:
            row = dict(dataset=r['dataset'], horizon=r['horizon'], model_id=r['model_id'],
                       model=r['model'], seed=r['seed'], kind=r.get('kind','sgd'),
                       selected_lambda=r.get('selected_lambda'), checkpoint=r['checkpoint'],
                       checkpoint_sha256=sha(ROOT/r['checkpoint']) if r['checkpoint'] else None,
                       old_prediction_path=old[key(r)]['prediction_path'], source_round=rnd)
            rows.append(row)
    assert len(rows) == 144 and len({key(r) for r in rows}) == 144
    assert set(r['model_id'] for r in rows) == set(MODELS)
    hashes = {p: sha(ROOT/p) for p in paths}
    manifest = OUT/'evidence/frozen_evaluation.json'
    if manifest.exists():
        previous = read(manifest)
        assert previous['source_sha256'] == hashes and previous['checkpoints'] == rows
        return previous
    for name in ['DLinear_实验报告.md','DLinear_项目现有贡献.md']:
        dest = OUT/'evidence'/('before_'+name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(ROOT.parent/name, dest)
    result = dict(frozen_at=now(), source_sha256=hashes, checkpoints=rows,
                  models=MODELS, comparisons=COMPARISONS, target_rows=[14400,17420],
                  expected_forecasts=144, expected_summary_groups=56, new_training_runs=0,
                  tuning_on_tail=False)
    dump(manifest, result)
    print('FROZEN 144 EXISTING ESTIMATORS BEFORE TAIL EVALUATION', flush=True)
    return result


def load(r, device):
    if r['source_round'] == 'round3':
        return load3(r, device)
    model = build2(r['model_id'], int(r['horizon']), int(r['seed'])).to(device)
    state = torch.load(ROOT/r['checkpoint'], map_location=device, weights_only=False)
    model.load_state_dict(state['state_dict'])
    return model.eval()


def forward(model, r, x, t):
    return model(x, t) if r['source_round'] == 'round3' else model(x)


def tag(r):
    return r['model_id'] if r['seed'] is None else f"{r['model_id']}_seed{r['seed']}"


@torch.inference_mode()
def evaluate(manifest, device):
    tests, channels, horizons, groups, replays = [], [], [], [], []
    start = time.perf_counter()
    for dataset in ['ETTh1','ETTh2']:
        df = pd.read_csv(ROOT/'data'/f'{dataset}.csv')
        dates = pd.to_datetime(df.date)
        assert len(df) == 17420 and dates.is_unique
        assert (dates.diff().iloc[1:] == pd.Timedelta(hours=1)).all()
        values = df[COLS].to_numpy(np.float64)
        assert np.isfinite(values).all()
        mean, std = values[:8640].mean(0), values[:8640].std(0)
        old_audit = read(ROOT/'round2/evidence'/f'{dataset}_data_audit.json')
        assert old_audit['mean'] == mean.tolist() and old_audit['std_ddof0'] == std.tolist()
        assert old_audit['sha256'] == manifest['source_sha256'][f'data/{dataset}.csv']
        z = torch.from_numpy(((values-mean)/std).astype(np.float32)).to(device)
        xview = z.unfold(0,336,1).permute(0,2,1)
        thresholds = np.array(read(ROOT/'round2/results'/f'{dataset}_groups.json')['thresholds'])
        dump(OUT/'evidence'/f'{dataset}_data_audit.json', dict(
            sha256=old_audit['sha256'], rows=len(values), mean=mean.tolist(), std_ddof0=std.tolist(),
            fit_rows=[0,8640], target_rows=[14400,17420],
            start_date=str(dates.iloc[14400]), end_date=str(dates.iloc[-1]),
            first_history_start=str(dates.iloc[14064]), group_thresholds=thresholds.tolist()))
        for h in [336,96]:
            t = torch.arange(14400,17420-h+1,device=device)
            x = xview.index_select(0,t-336).contiguous()
            y = z.unfold(0,h,1).permute(0,2,1).index_select(0,t).contiguous()
            target, origins = y.cpu().numpy(), t.cpu().numpy()
            assert len(t) == {96:2925,336:2685}[h] and int(t[-1])+h == 17420
            assert np.array_equal(target[0], z[14400:14400+h].cpu().numpy())
            q = np.concatenate([roughness(x[s:s+64]).mean(-1).cpu().numpy()
                                for s in range(0,len(x),64)])
            gids = np.searchsorted(thresholds,q,side='left')
            out = OUT/'predictions'/dataset/f'H{h}'
            out.mkdir(parents=True,exist_ok=True)
            for name, arr in [('targets',target),('origins',origins),('group_ids',gids),('roughness',q)]:
                np.save(out/f'{name}.npy', arr)
            old_t = torch.arange(11520,11552,device=device)
            old_x = xview.index_select(0,old_t-336).contiguous()
            for r in [r for r in manifest['checkpoints'] if r['dataset']==dataset and r['horizon']==h]:
                model = load(r,device)
                replay = forward(model,r,old_x,old_t).cpu().numpy()
                old_pred = np.load(ROOT/r['old_prediction_path'],mmap_mode='r')[:32]
                assert np.array_equal(replay,old_pred), f'Old predictions changed: {key(r)}'
                replays.append(dict(dataset=dataset,horizon=h,model_id=r['model_id'],seed=r['seed'],
                                    old_test_windows=32,bitwise_equal=True))
                folder = out/tag(r)
                folder.mkdir(exist_ok=True)
                pp = folder/'predictions.npy'
                mp = folder/'metrics.json'
                if pp.exists() and mp.exists():
                    pred = np.load(pp,mmap_mode='r')
                    print('RESUME',dataset,h,tag(r),flush=True)
                else:
                    pred = np.concatenate([forward(model,r,x[s:s+32],t[s:s+32]).cpu().numpy()
                                           for s in range(0,len(x),32)])
                    assert pred.dtype == np.float32 and pred.shape == target.shape and np.isfinite(pred).all()
                    np.save(pp,pred)
                assert pred.dtype == np.float32 and pred.shape == target.shape and np.isfinite(pred).all()
                e = (pred-target).astype(np.float64)
                sq, ab = e*e, np.abs(e)
                wmse, wmae = sq.mean((1,2)), ab.mean((1,2))
                result = dict(r,test_mse=float(wmse.mean()),test_mae=float(wmae.mean()),
                              n_windows=len(x),prediction_path=str(pp.relative_to(ROOT)))
                dump(mp,result)
                tests.append(result)
                table(folder/'window_metrics.csv',[dict(origin=int(o),group=int(g),mse=float(a),mae=float(b))
                      for o,g,a,b in zip(origins,gids,wmse,wmae)])
                ident = dict(dataset=dataset,horizon=h,model_id=r['model_id'],seed=r['seed'],kind=r['kind'])
                for g in range(3):
                    mask = gids==g
                    groups.append(dict(ident,group=g,n=int(mask.sum()),
                                       mse=float(wmse[mask].mean()) if mask.any() else None,
                                       mae=float(wmae[mask].mean()) if mask.any() else None))
                for c, name in enumerate(COLS):
                    channels.append(dict(ident,channel=name,mse=float(sq[:,:,c].mean()),mae=float(ab[:,:,c].mean())))
                for step,(a,b) in enumerate(zip(sq.mean((0,2)),ab.mean((0,2)))):
                    horizons.append(dict(ident,step=step+1,mse=float(a),mae=float(b)))
                print(f'TAIL {dataset} H{h} {tag(r)} MSE={result["test_mse"]:.6f} MAE={result["test_mae"]:.6f}',flush=True)
                del model, e, sq, ab, pred
            del x,y
    assert len(tests)==144 and len(replays)==144
    for name, rows in [('test_per_run',tests),('channel_per_run',channels),('horizon_per_run',horizons),
                       ('group_per_run',groups),('old_test_replay',replays)]:
        table(OUT/'results'/f'{name}.csv',rows)
    dump(OUT/'evidence/evaluation_completion.json',dict(status='COMPLETE',finished_at=now(),
         forecast_runs=len(tests),new_training_runs=0,seconds=time.perf_counter()-start))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--freeze-only',action='store_true')
    args = p.parse_args()
    manifest = freeze()
    if args.freeze_only:
        return
    assert torch.cuda.is_available()
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dump(OUT/'evidence/execution_environment.json',dict(started_at=now(),device=args.device,
         gpu=torch.cuda.get_device_name(args.device),torch=torch.__version__,python=os.sys.version))
    evaluate(manifest,args.device)


if __name__=='__main__':
    main()
