"""Predeclared second-round factorization; no changes to round-one models."""
from copy import deepcopy
import importlib.util
import sys
from types import SimpleNamespace
import torch
from torch import nn
from models import ROOT, DLINEAR, make_model, seed_all, parameter_count

SPARSE_ROOT=ROOT/'vendor'/'SparseTSF'
# SparseTSF imports layers.Embed (unused in its linear forward), so expose its
# own original dependencies. No vendored file is patched.
sys.path.insert(0,str(SPARSE_ROOT))
spec=importlib.util.spec_from_file_location('official_sparse_tsf',SPARSE_ROOT/'models'/'SparseTSF.py')
SPARSE=importlib.util.module_from_spec(spec)
spec.loader.exec_module(SPARSE)

IDS=['C0','C1','C2','C3','N','S']
NAMES={'C0':'DLinear-25','C1':'DLinear + last-value centering',
       'C2':'PeriodicSparseDLinear','C3':'AnchoredPeriodicSparseDLinear',
       'N':'NLinear','S':'Official SparseTSF/Linear'}

class Anchored(nn.Module):
    def __init__(self,core):
        super().__init__()
        self.core=core

    def forward(self,x):
        v=x[:,-1:,:].detach()
        return self.core(x-v)+v

class PeriodicSparse(nn.Module):
    def __init__(self,base,horizon,anchored):
        super().__init__()
        self.period=24
        self.length=336
        self.horizon=horizon
        self.anchored=anchored
        assert self.length%self.period==0 and horizon%self.period==0
        self.decompsition=DLINEAR.series_decomp(25)
        self.Linear_Trend=deepcopy(base.Linear_Trend)
        # Shared across all 24 phases and all seven variables, with bias.
        self.Linear_Seasonal=nn.Linear(14,horizon//24)

    def predict_remainder(self,r):
        b,l,c=r.shape
        phase=r.transpose(1,2).reshape(b,c,14,24).transpose(2,3)
        out=self.Linear_Seasonal(phase)
        return out.transpose(2,3).reshape(b,c,self.horizon).transpose(1,2)

    def forward(self,x):
        v=x[:,-1:,:].detach() if self.anchored else 0
        r,t=self.decompsition(x-v)
        return self.Linear_Trend(t.transpose(1,2)).transpose(1,2)+self.predict_remainder(r)+v

def build(mid,horizon,seed):
    if mid=='N':return make_model('B2',horizon,seed)
    if mid=='S':
        seed_all(seed)
        return SPARSE.Model(SimpleNamespace(seq_len=336,pred_len=horizon,enc_in=7,
                    period_len=24,d_model=128,model_type='linear'))
    base=make_model('B3',horizon,seed)
    if mid=='C0':return base
    if mid=='C1':return Anchored(base)
    return PeriodicSparse(base,horizon,anchored=(mid=='C3'))
