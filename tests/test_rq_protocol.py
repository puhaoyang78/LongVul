import unittest

import numpy as np
import torch

from context_selection import source_parser
from predicted_diff import compact_source
from rq_baselines import RatioBatches, categories, collate
from rq_evaluation import outcomes
from rq_longvul import reliable_annotations


class MainProtocolTest(unittest.TestCase):
    def test_repair_pairs_do_not_filter_classification_members(self):
        rows = [dict(sample_key="before",target=1,diff_reliable=True,repair_key="after"),
                dict(sample_key="unpaired",target=1,diff_reliable=False),
                dict(sample_key="after",target=0,diff_reliable=False)]
        report = outcomes(rows,[30,70,60],[.8,.4,.3])["overall"]
        self.assertEqual(report["samples"],3)
        self.assertEqual(report["repair_annotated"],1)
        self.assertEqual(report["pairs"]["pairs"],1)
        self.assertEqual(report["pairs"]["p_c"],1.)
        self.assertEqual(report["recall"],.5)

    def test_unannotated_sources_produce_no_repair_targets(self):
        codes = ("int f() {\nreturn 1;\n}", "int f() {\nreturn 2;\n}", "int g() {\nreturn 1;\n}")
        sources = [compact_source(code,np.arange(len(code)),[(i,i+1) for i in range(len(code))]) for code in codes]
        rows = [dict(sample_key="before",target=1,diff_reliable=True,repair_key="after"),
                dict(sample_key="after",target=0,diff_reliable=True,repair_key="before"),
                dict(sample_key="ordinary",target=0,diff_reliable=False)]
        first,second,ordinary = reliable_annotations(rows,sources,rows)
        self.assertTrue(first["replace"])
        self.assertTrue(second["replace"])
        self.assertFalse(any(ordinary.values()))

    def test_xlnet_ratio_batches_visit_all_rgcl_members_once(self):
        labels = torch.tensor([0]*23+[1]*17)
        batches = list(RatioBatches(labels))
        self.assertEqual(sorted(i for batch in batches for i in batch),list(range(len(labels))))
        self.assertTrue(all(labels[batch].sum() in (3,4) for batch in batches))

    def test_lean_categories_cover_unicode_offsets(self):
        code = "int f() {\n // ☺\n return 1;\n}"
        offsets = [(i,i+1) for i in range(len(code))]
        parser = source_parser()
        groups = categories(code,offsets,parser)
        self.assertEqual(groups[code.index("☺")],"comment")
        self.assertEqual(groups[code.index("return")],"return_statement")

    def test_modernbert_padding_aligns_length_and_masks_only_padding(self):
        batch = collate([(torch.tensor([2,4,3]),torch.tensor(1)),(torch.tensor([2,3]),torch.tensor(0))],
                        pad=0,pad_multiple=8)
        self.assertEqual(batch["input_ids"].shape,(2,8))
        self.assertEqual(batch["attention_mask"].sum(1).tolist(),[3,2])
        self.assertEqual(batch["labels"].tolist(),[1,0])


class RepairGuidedTest(unittest.TestCase):
    def test_conditioned_head_combination_and_zero_task_query(self):
        from coarse_encoding import ContextIndexer
        index = ContextIndexer(8,task_conditioned=True)
        self.assertEqual(index.task_query.count_nonzero().item(),0)
        heads = torch.tensor([[[.1,.9,0.],[.6,.4,0.],[.6,.4,0.],[.6,.4,0.]]])
        expected = (.5*(heads.mean(1)+torch.tensor([[.4,.6,0.]])))
        torch.testing.assert_close(index.combine_heads(heads),expected)
        torch.testing.assert_close(index.combine_heads(heads).sum(-1),torch.ones(1))

    def test_relative_margin_excludes_missing_background_or_repair(self):
        from rgcl.model import Detector
        scores = torch.tensor([[.4,.6,0.],[.1,.9,0.],[.2,.8,0.]],requires_grad=True)
        valid = torch.tensor([[1.,1.,0.]]*3)
        repairs = torch.tensor([[1,0,0],[0,0,0],[1,1,0]])
        loss,count = Detector.soft_regional_loss(scores,valid,repairs)
        torch.testing.assert_close(loss,torch.log(torch.tensor(3.)))
        self.assertEqual(count.item(),1)
        loss.backward()
        self.assertEqual(scores.grad[1:].count_nonzero().item(),0)

    def test_equal_per_function_bce_and_predicted_evaluation(self):
        from types import SimpleNamespace
        from torch import nn
        from torch.nn import functional as F
        from coarse_encoding import FusionClassifier
        fine = nn.Module()
        fine.config = SimpleNamespace(hidden_size=1)
        fine.classifier = nn.Flatten(1)
        model = FusionClassifier(fine,"global")
        model.representations = lambda batch: (batch["logits"][:,None],torch.zeros_like(batch["logits"][:,None]))
        logits = torch.tensor([.7,.3,-.8],requires_grad=True)
        pairs = torch.tensor([0])
        output = model(dict(logits=logits,labels=torch.tensor([1,0]),repair_owners=pairs))
        bce = F.binary_cross_entropy_with_logits(logits,torch.tensor([1.,0.,1.]),reduction="none")
        torch.testing.assert_close(output["loss"],(.5*(bce[0]+bce[2])+bce[1])*.5)
        output["loss"].backward()
        self.assertTrue(logits.grad.ne(0).all().item())
        self.assertEqual(model(dict(logits=logits[:2]))["probability"].shape,(2,))

    def test_equal_token_sequences_are_deduplicated_even_at_distinct_offsets(self):
        from types import SimpleNamespace
        from rq_longvul import attached_repair_views
        def example(ids,positions):
            return dict(fixed=torch.tensor([ids,positions]))
        a = [example([1,2],[0,1]),example([1,3],[0,2]),example([1,2],[2,3])]
        b = [example([1,2],[3,4]),example([1,4],[0,1]),example([1,5],[0,1])]
        seen = attached_repair_views(SimpleNamespace(examples=a),SimpleNamespace(examples=b),
                                     [np.ones(1),np.ones(1),np.zeros(1)])
        self.assertTrue("repair_view" not in a[0] and "repair_view" not in a[2])
        self.assertIs(a[1]["repair_view"],b[1])
        self.assertIs(seen[0],a[0])
