import unittest

import numpy as np
import torch

from vendor.LongVul.syntax import source_parser
from vendor.sequence_classifiers import RatioBatches, categories, collate
from benchmark.evaluation import outcomes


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

    def test_external_repair_annotation_does_not_create_a_test_member(self):
        rows = [dict(sample_key="megavul:1", target=1, normal_kind="vulnerable", diff_reliable=True, repair_key=None),
                dict(sample_key="megavul:2", target=0, normal_kind="ordinary", diff_reliable=False, repair_key=None)]
        group = outcomes(rows, [700, 800], [.6, .4])["long"]
        self.assertEqual(group["pairs"]["pairs"], 0)
        self.assertEqual(group["samples"], 2)
        self.assertIsNone(group["pairs"]["p_c"])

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
