"""RCF adaptations and unmodified official CycleNet controls."""
from pathlib import Path
import importlib.util
from types import SimpleNamespace
import torch
from torch import nn
from models import ROOT, make_model, seed_all, parameter_count

spec=importlib.util.spec_from_file_location('official_cyclenet',ROOT/'vendor/CycleNet/models/CycleNet.py')
CYCLE=importlib.util.module_from_spec(spec)
spec.loader.exec_module(CYCLE)
IDS=['R0','R1','RN','CY','CV']
NAMES={'R0':'RCF + DLinear','R1':'RCF + anchored DLinear','RN':'RCF + NLinear',
       'CY':'Official CycleNet/Linear','CV':'Official CycleNet/Linear + RevIN',
       'LZ':'Zero-prior ridge','LP':'Daily-prior ridge','P24':'Last-day repeat'}

class RCF(nn.Module):
    def __init__(self,horizon,seed,mid):
        super().__init__()
        self.horizon=horizon
        self.core=make_model('B2' if mid=='RN' else 'B3',horizon,seed)
        self.anchor=(mid=='R1')
        self.Q=nn.Parameter(torch.zeros(24,7))
    def template(self):return self.Q-self.Q.mean(0,keepdim=True)
    def forward(self,x,origins):
        q=self.template()
        past=(origins[:,None]-336+torch.arange(336,device=x.device)[None,:])%24
        future=(origins[:,None]+torch.arange(self.horizon,device=x.device)[None,:])%24
        e=x-q[past]
        v=e[:,-1:,:].detach() if self.anchor else 0
        return self.core(e-v)+v+q[future]

class Official(nn.Module):
    def __init__(self,horizon,seed,revin):
        super().__init__()
        seed_all(seed)
        self.core=CYCLE.Model(SimpleNamespace(seq_len=336,pred_len=horizon,enc_in=7,
                    cycle=24,model_type='linear',d_model=128,use_revin=revin))
        self.core.model.load_state_dict(make_model('B1',horizon,seed).Linear.state_dict())
    def forward(self,x,origins):return self.core(x,(origins-336)%24)
    def template(self):return self.core.cycleQueue.data

class Ridge(nn.Module):
    def __init__(self,B,b):
        super().__init__()
        self.register_buffer('B',B)
        self.register_buffer('b',b)
    def forward(self,x,origins=None):
        xx=x.double()
        v=xx[:,-1:,:]
        return (torch.einsum('blc,lh->bhc',xx-v,self.B)+self.b[None,:,None]+v).float()

class RepeatDay(nn.Module):
    def __init__(self,horizon):
        super().__init__()
        self.register_buffer('idx',312+torch.arange(horizon)%24)
    def forward(self,x,origins=None):return x[:,self.idx,:]

def build(mid,horizon,seed=2021):
    return RCF(horizon,seed,mid) if mid in ['R0','R1','RN'] else Official(horizon,seed,mid=='CV')
