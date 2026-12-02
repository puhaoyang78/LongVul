import json
import unittest

from diagnostics.motivation import line_spans, verified_statements, visibility, window_extent


class MotivationTest(unittest.TestCase):
    def test_head_visibility_and_boundary(self):
        self.assertEqual(visibility([(505,510)]), ("complete",5))
        self.assertEqual(visibility([(503,514),(800,803)]), ("partial",7))
        self.assertEqual(visibility([(510,511)]), ("omitted",0))
        self.assertEqual(visibility([]), (None,0))
        self.assertEqual(window_extent((501,511), [510,1020]), (0,1))
        self.assertEqual(line_spans([0,1], [0,3,5], [0,2,4], [2,4,5]), [(0,3)])

    def test_statement_mapping_requires_unique_source_anchor_and_matching_text(self):
        source = ["int f() {\n", "  int a = 1;\n", "  return a;\n", "}\n"]
        source_patch = dict(changed_statements=json.dumps([[102,"return a;"]]),
                            changed_lines=json.dumps([[102,"  return a;\n"]]))
        self.assertEqual(verified_statements(source,source_patch), ("verified",1,1,{2}))
        stale = dict(source_patch,changed_statements=json.dumps([[102,"return b;"]]))
        self.assertEqual(verified_statements(source,stale), ("incomplete",1,0,set()))
        ambiguous = dict(changed_statements=json.dumps([[102,"}"]]),changed_lines=json.dumps([[102,"}\n"]]))
        self.assertEqual(verified_statements([*source,"}\n"],ambiguous), ("unanchored",1,0,set()))
