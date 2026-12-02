import unittest

from benchmark.prepare import balanced_members, megavul_members
from vendor.rgcl.data import modified_lines, split_rgcl_groups


class MegaVulProtocolTest(unittest.TestCase):
    def test_repair_is_a_training_annotation_only(self):
        native = dict(is_vul=True, func_before="int f() {\n return p;\n}", func="int f() {\n return q;\n}",
                      repo_name="one", commit_hash="abc", cve_id="CVE-001", func_name="f", file_path="f.c")
        ordinary = dict(native, is_vul=False, func="int g() {return 0;}", func_name="g")
        rows, repairs = megavul_members([native, ordinary])
        self.assertEqual([r["target"] for r in rows], [1, 0])
        self.assertEqual([r["func"] for r in rows], [native["func_before"], ordinary["func"]])
        self.assertEqual(repairs, {"megavul:1": native["func"]})
        self.assertIsNone(rows[0]["repair_key"])
        self.assertEqual(modified_lines(rows[0]["func"], repairs["megavul:1"]), [1])

    def test_groups_precede_balancing_and_all_positives_survive(self):
        native = []
        for n in range(20):
            for j in range(3):
                native.append(dict(is_vul=j==0, func_before=f"before {n}", func=f"after {n} {j}",
                                   repo_name="one", commit_hash=f"commit{n}", cve_id=f"CVE-{n}",
                                   func_name=f"f{j}", file_path="f.cpp"))
        native[4]["func"] = "after   0  0"  # Same normalized source as another CVE's repair.
        rows, repairs = megavul_members(native)
        split_rgcl_groups(rows, repairs)
        self.assertEqual(rows[4]["group_key"], rows[0]["group_key"])
        selected = balanced_members(rows)
        self.assertEqual({r["sample_key"] for r in selected if r["target"]},
                         {r["sample_key"] for r in rows if r["target"]})
        for split in ("train", "valid", "test"):
            labels = [r["target"] for r in selected if r["split"] == split]
            self.assertGreater(len(labels), 0)
            self.assertEqual(labels.count(1), labels.count(0))
