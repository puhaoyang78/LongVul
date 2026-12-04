import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from vendor.LongVul.syntax import source_parser
from vendor.sequence_classifiers import RatioBatches, categories, collate
from benchmark.evaluation import (ABLATION_METHODS, METHOD, outcomes, read_scores, repair_tables, repair_visibility,
                                  summarize_ablation, write_scores)
from vendor.rgcl.artifacts import write_json


class MainProtocolTest(unittest.TestCase):
    def test_ablation_table_groups_all_methods_by_unixcoder_only(self):
        rows = [dict(sample_key=str(i),target=i%2) for i in range(4)]
        predictions = [dict(row, original_bpe=2200 if i>=2 else 200,
                            codebert_bpe=2200 if i<2 else 200, probability=p, prediction=int(p>.5))
                       for i,(row,p) in enumerate(zip(rows,[.8,.1,.2,.9],strict=True))]
        with TemporaryDirectory() as folder:
            base = Path(folder)
            comparison = base/"primevul_paired"/"comparison"
            comparison.mkdir(parents=True)
            for method in ABLATION_METHODS:
                run = base/method
                run.mkdir()
                write_scores(run/"test.csv.gz", predictions)
                write_scores(run/"valid.csv.gz", predictions)
                write_json(run/"metrics.json", {"selected_epoch":1})
                write_json(run/"epochs.json", [{"epoch":1, "validation":{"mcc":0.}}])
            with (patch("benchmark.evaluation.RESULTS",base), patch("benchmark.evaluation.dataset_rows",return_value=rows),
                  patch("benchmark.evaluation.area", side_effect=lambda dataset,method,seed:base/method)):
                summarize_ablation("primevul_paired")
            with (comparison/"rq3.csv").open() as script:
                output = list(csv.DictReader(script))
        self.assertEqual(len(output),len(ABLATION_METHODS))
        self.assertTrue(all(row["reference"]=="unixcoder" and row["long_samples"]=="2" and
                            row["long_mcc"]=="1.0" and row["2041+_mcc"]=="1.0" for row in output))
        self.assertEqual(output[-1]["bce_attention_minus_mean_long_mcc"],"0.0")

    def test_repair_visibility_uses_token_union_and_integer_prefix_boundary(self):
        code = "x"*509 + "\ny\nz\n"
        offsets = [(i,i+1) for i in range(509)] + [(509,511), (511,512), (512,514)]
        row = dict(sample_key="v", target=1, diff_reliable=True, func=code)
        for lines, n, retained, group in (
                ([0], 510, 510, "Fully Retained"),
                ([1, 1, 2], 3, 1, "Partially Retained"),
                ([0, 1, 1], 511, 510, "Partially Retained"),
                ([2], 1, 0, "Fully Truncated")):
            result = repair_visibility(dict(row, lines_ground_truth=lines), offsets)
            self.assertEqual((result["repair_bpe"], result["retained_repair_bpe"], result["truncation_group"]),
                             (n, retained, group))
        for reliable, lines, available, reason in (
                (False, [0], offsets, "no_reliable_diff"),
                (True, [], offsets, "no_modified_lines_on_this_side"),
                (True, [2], [(0,1)], "no_mappable_repair_bpe")):
            result = repair_visibility(dict(row, diff_reliable=reliable, lines_ground_truth=lines), available)
            self.assertEqual(result["exclusion_reason"], reason)
            self.assertEqual(result["truncation_group"], "")
            self.assertIsNone(result["repair_retention"])

    def test_repair_tables_share_members_and_keep_complete_pairs(self):
        rows = [dict(sample_key="before", target=1, diff_reliable=True, repair_key="after"),
                dict(sample_key="after", target=0, diff_reliable=True)]
        member = dict(codebert_bpe=520, repair_bpe=2, retained_repair_bpe=0,
                      truncation_group="Fully Truncated", exclusion_reason="")
        members = [dict(row, **member) for row in rows]
        members[1].update(truncation_group="", repair_bpe=0,
                          exclusion_reason="no_modified_lines_on_this_side")
        values = {METHOD:[.6,.4], "baseline":[.4,.6]}
        functions, pairs, _ = repair_tables("sample", rows, members, values)
        actual = [r for r in functions if r["scope"]=="long" and r["truncation_group"]=="Fully Truncated"]
        self.assertEqual([r["samples"] for r in actual], [1,1])
        self.assertEqual([r["fnr"] for r in actual], [0.,1.])
        self.assertTrue(all(r["mcc"] is None and r["auc"] is None and r["auprc"] is None for r in actual))
        actual_pairs = [r for r in pairs if r["scope"]=="long" and r["vulnerable_truncation_group"]=="Fully Truncated"]
        self.assertEqual([r["pairs"] for r in actual_pairs], [1,1])
        self.assertEqual([r["p_c"] for r in actual_pairs], [1.,0.])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.csv.gz"
            predicted = [dict(sample_key=row["sample_key"], target=row["target"], probability=p, prediction=int(p>.5))
                         for row,p in zip(rows, values[METHOD], strict=True)]
            write_scores(path, predicted[::-1])
            with self.assertRaisesRegex(ValueError, "identity or label"):
                read_scores(path, rows)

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
