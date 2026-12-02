"""C/C++ function-classification adaptation of LeanCode with Train-only token weights."""
from bisect import bisect_left, bisect_right
from collections import defaultdict

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from context_selection import source_parser
from window_inputs import BASE
from rgcl.model import build_model


def categories(code,offsets,parser):
    """Map CodeBERT token offsets to their innermost C/C++ statement category."""
    byte_at = [0]
    for char in code:
        byte_at.append(byte_at[-1]+len(char.encode("utf-8")))
    starts,ends = zip(*[(byte_at[a],byte_at[b]) for a,b in offsets])
    result = ["other"]*len(offsets)
    stack = [parser.parse(code.encode("utf-8")).root_node]
    while stack:
        node = stack.pop()
        kind = node.type
        span = None
        if kind=="function_definition":
            body = node.child_by_field_name("body")
            span = (node.start_byte,body.start_byte) if body is not None else None
            kind = "function_signature"
        elif kind.endswith("_statement") or kind in ("declaration","field_declaration","comment"):
            if kind!="compound_statement":
                span = node.start_byte,node.end_byte
        if span is not None:
            a,b = bisect_right(ends,span[0]),bisect_left(starts,span[1])
            result[a:b] = [kind]*(b-a)
        stack.extend(reversed(node.named_children))
    return result


class LeanDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = build_model("codebert","plm_classifier",model_source=BASE)

    @property
    def encoder(self):
        return self.model.encoder

    def forward(self,batch,*,details=False):
        return self.model(batch["input_ids"],batch["attention_mask"],None,None,labels=batch.get("labels"))


def train_only_lexicon(teacher,rows,tokenizer):
    """Last-layer CLS attention averages by (statement category, token), on Train only."""
    parser = source_parser()
    totals,counts = defaultdict(float),defaultdict(int)
    teacher.eval()
    windows = []
    with torch.inference_mode():
        def record(chunks):
            inputs = [torch.tensor([tokenizer.cls_token_id,*ids,tokenizer.sep_token_id]) for ids,_ in chunks]
            tensor = pad_sequence(inputs,batch_first=True,padding_value=tokenizer.pad_token_id).cuda()
            mask = torch.arange(tensor.shape[1],device=tensor.device)[None,:]<torch.tensor(
                [len(a) for a in inputs],device=tensor.device)[:,None]
            attention = teacher.encoder(input_ids=tensor,attention_mask=mask,output_attentions=True).attentions[-1]
            scores = attention[:,:,0,:].float().mean(1).cpu().numpy()
            for (ids,kinds),p in zip(chunks,scores,strict=True):
                for i,(tok,kind) in enumerate(zip(ids,kinds,strict=True),1):
                    key = kind,tok
                    totals[key] += float(p[i])
                    totals["all",tok] += float(p[i])
                    counts[key] += 1
                    counts["all",tok] += 1

        for start in range(0,len(rows),48):
            texts = [r["func"] for r in rows[start:start+48]]
            encoded = tokenizer(texts,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            for code,ids,offsets in zip(texts,encoded["input_ids"],encoded["offset_mapping"],strict=True):
                if not ids:
                    continue
                kinds = categories(code,offsets,parser)
                for start in range(0,len(ids),510):
                    windows.append((ids[start:start+510],kinds[start:start+510]))
                    if len(windows)==8:
                        record(windows)
                        windows.clear()
        if windows:
            record(windows)
    return {key:total/counts[key] for key,total in totals.items()}


def select_tokens(code, ids, offsets, parser, lexicon, budget):
    kinds = categories(code, offsets, parser)
    importance = [lexicon.get((kind, token), lexicon.get(("all", token), 0.))
                  for token, kind in zip(ids, kinds, strict=True)]
    keep = sorted(sorted(range(len(ids)), key=lambda i: -importance[i])[:budget])
    return [ids[i] for i in keep]
