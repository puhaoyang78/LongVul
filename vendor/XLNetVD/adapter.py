"""LongVul adaptation of XLNetVD for function-level classification."""
import math
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import XLNetModel

from benchmark.data import BASELINE_WEIGHTS
from vendor.rgcl.config import BATCH_SIZE

UPSTREAM_REVISION = Path(__file__).parent / "upstream" / "revision.txt"
SYMBOLS = re.compile(r'([(){}*/+\-=;\[\]><,"])')


def loading_model(name,load):
    model,audit = load(output_loading_info=True)
    if audit.get("missing_keys") or audit.get("mismatched_keys") or audit.get("error_msgs"):
        raise ValueError(f"{name}: official pretrained tensors were not fully loaded: {audit}")
    return model,audit


class XLNetDetector(nn.Module):
    def __init__(self,prior):
        super().__init__()
        self.encoder,self.audit = loading_model("xlnetvd",lambda **kw:XLNetModel.from_pretrained(
            BASELINE_WEIGHTS/"xlnetvd",local_files_only=True,**kw))
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(self.encoder.config.hidden_size,1)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.constant_(self.head.bias,math.log(prior/(1-prior)))
        self.rank_weight = .25

    def forward(self,batch,*,details=False):
        x,mask = batch["input_ids"],batch["attention_mask"]
        out = self.encoder(input_ids=x,attention_mask=mask.float(),use_mems=False)
        last = mask.sum(1)-1
        representation = out.last_hidden_state[torch.arange(len(x),device=x.device),last]
        logits = self.head(self.dropout(representation).float()).flatten().float()
        result = dict(logits=logits,probability=logits.sigmoid())
        labels = batch.get("labels")
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits,labels.float())
            positive,negative = logits[labels==1],logits[labels==0]
            if positive.numel() and negative.numel():
                margin = .5-positive.topk(min(3,len(positive))).values[:,None]+negative.topk(min(22,len(negative))).values
                loss = loss+self.rank_weight*F.softplus(margin).mean()
            result["loss"] = loss
        return result


class RatioBatches:
    """Stratified in-batch mixing at the RGCL Train prevalence, with one visit per member."""
    batch_size = BATCH_SIZE

    def __init__(self,labels):
        self.positive = torch.where(labels==1)[0]
        self.negative = torch.where(labels==0)[0]

    def __len__(self):
        return math.ceil((len(self.positive)+len(self.negative))/self.batch_size)

    def __iter__(self):
        p,n = (idx[torch.randperm(len(idx))] for idx in (self.positive,self.negative))
        length = len(p)+len(n)
        for start in range(0,length,self.batch_size):
            end = min(start+self.batch_size,length)
            a,b = round(start*len(p)/length),round(end*len(p)/length)
            pool = torch.cat((p[a:b],n[start-a:end-b]))
            yield pool[torch.randperm(len(pool))].tolist()


def xlnet_optimizer(model):
    return torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=2e-5,weight_decay=.01),
                              dict(params=model.head.parameters(),lr=6e-4,weight_decay=0.)],eps=1e-6)
