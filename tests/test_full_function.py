import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from vendor.LongVul.model import (ABLATIONS, PROBE_MASS, FullFunctionClassifier, RelationAttention,
                                  collate, encode_source, physical_lines, window_ends)
from vendor.LongVul.syntax import source_parser
from vendor.LongVul.train import masked_attention_logits, position_matched_background
from diagnostics.mechanisms import (METHOD, NO_CONTEXT, REPAIR_RELATIONS, edge_attributes, match_edges,
                                    readout_contribution, relation_group, repair_attention_ranking,
                                    repair_relation_edges, sparsity_group, subgroup_results, verify_replay)
from diagnostics.probe_utility import epoch_probes, fractions

class EmbeddingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embed = nn.Embedding(8, 8)

    def forward(self, ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embed(ids) * attention_mask[:, :, None])


class FullFunctionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tokenizer = SimpleNamespace(cls_token_id=1, sep_token_id=2, pad_token_id=0)

    def feature(self, code, *, target=1, repair=False):
        ids = [3 + i % 4 for i in range(len(code))]
        offsets = [(i,i+1) for i in range(len(code))]
        source = encode_source(code, ids, offsets, self.tokenizer, source_parser())
        source["target"] = target
        if repair:
            source["repair"] = torch.from_numpy(source["line_numbers"] == 0)
        return source, ids

    def test_line_boundary_and_overlong_line(self):
        self.assertEqual(list(window_ends(1120,[30,1100,1120])), [30,540,1050,1120])
        self.assertEqual(list(window_ends(8,[2,4,8])), [8])
        tokens, lines, weights, mass, *_ = physical_lines("x\ny\n", [(0,1),(1,3),(3,4)])
        self.assertEqual(tokens.tolist(), [0,1,1,2])
        self.assertEqual(lines.tolist(), [0,0,1,1])
        self.assertEqual(weights.tolist(), [1,.5,.5,1])
        self.assertEqual(mass.tolist(), [1.5,1.5])

    def test_line_mean_and_full_backward(self):
        code = "x\n" + "a" * (510 * 9 + 2) + "\ny\n"
        first, ids = self.feature(code, repair=True)
        second, _ = self.feature("x\ny\n",target=0)
        batch = collate([dict(first, repair=torch.zeros_like(first["repair"])), dict(second, repair=torch.zeros(len(second["mass"]), dtype=torch.bool))])
        model = FullFunctionClassifier(EmbeddingEncoder(),1.).train()
        model.window_gradients = []
        mean = model.encode_lines(batch)
        expected = model.encoder.embed(torch.tensor(ids[2:-2])).mean(0)
        torch.testing.assert_close(mean[1],expected)
        model(batch)["loss"].backward()
        seen = torch.cat(model.window_gradients)
        self.assertEqual(len(seen),len(first["lengths"])+len(second["lengths"]))
        self.assertTrue((seen > 0).all().item())
        self.assertGreater(model.encoder.embed.weight.grad.norm().item(),0)

    def test_relation_only_changes_destination_and_uses_cross_window_edges(self):
        code = "int f(int n) {\nint value = 0;\nif (n) {\n" + "// padding\n"*65 + "value = 2;\nreturn value;\n}\nreturn 0;\n}\n"
        source, _ = self.feature(code)
        self.assertGreater(len(source["edges"]),0)
        self.assertGreater(source["relations"]["condition"][2],0)
        self.assertGreater(source["relations"]["declaration"][2],0)
        lines = torch.randn(4,8,requires_grad=True)
        relation = RelationAttention(8)
        spans = torch.tensor([[0,1],[1,2]])
        edges = torch.tensor([[2,0],[2,1]])
        result = relation(lines,spans,edges)
        torch.testing.assert_close(result[[0,1,3]],lines[[0,1,3]],rtol=0,atol=0)
        self.assertFalse(torch.equal(result[2],lines[2]))
        result[2].square().sum().backward()
        self.assertGreater(lines.grad[:2].norm().item(),0)
        self.assertGreater(relation.query.weight.grad.norm().item(),0)

    def test_repair_probe_updates_only_importance_with_both_label_directions(self):
        model = FullFunctionClassifier(EmbeddingEncoder(), 1.3).train()
        with torch.no_grad():
            model.importance.weight.zero_()
        h = torch.randn(16, 8, requires_grad=True)
        region = torch.arange(16) == 0
        actual = h.mean(0)
        probe = PROBE_MASS * h[0] + (1-PROBE_MASS) * h[1:].mean(0)
        with torch.no_grad():
            x = torch.stack((actual, probe))
            for layer in model.head:
                if not isinstance(layer, nn.Dropout):
                    x = layer(x)
            labels = (x[1] > x[0]).float()
            expected_gain = ((2*labels-1) * x[1]).sigmoid() - ((2*labels-1) * x[0]).sigmoid()
        batch = dict(labels=labels, repair=region)
        out = model.attention_readout(h, [16], batch)
        weak = out["loss_components"]["repair_attention_loss"]
        torch.testing.assert_close(weak, expected_gain.squeeze() * torch.tensor(4.).log())
        parameters = (model.importance.weight, h, *model.head.parameters())
        grads = torch.autograd.grad(weak, parameters, allow_unused=True, retain_graph=True)
        self.assertGreater(grads[0].norm().item(), 0)
        self.assertTrue(all(g is None for g in grads[1:]))
        bce_grads = torch.autograd.grad(out["loss_components"]["function_bce"], parameters)
        self.assertTrue(all(g.norm().item() > 0 for g in bce_grads))
        batch["labels"] = 1-labels
        self.assertEqual(model.attention_readout(h,[16],batch)["loss_components"]["repair_attention_loss"].item(),0)
        ungated = FullFunctionClassifier(EmbeddingEncoder(), 1.3, ablation="without_utility_gating").train()
        ungated.load_state_dict(model.state_dict())
        out = ungated.attention_readout(h, [16], batch)
        loss = out["loss_components"]["repair_attention_loss"]
        self.assertEqual(out["batch_counts"]["positive_probe_count"].item(), 0)
        self.assertEqual(out["batch_counts"]["negative_probe_count"].item(), 1)
        torch.testing.assert_close(loss, expected_gain.squeeze() * torch.tensor(4.).log())
        grads = torch.autograd.grad(loss, (ungated.importance.weight, h, *ungated.head.parameters()),
                                    allow_unused=True)
        self.assertGreater(grads[0].norm().item(), 0)
        self.assertTrue(all(g is None for g in grads[1:]))
        # The extra unsupervised function still counts in the batch denominator.
        mixed = dict(labels=torch.cat((labels, 1-labels)), repair=torch.cat((region,torch.zeros_like(region))))
        twice = model.attention_readout(torch.cat((h,h)), [16,16], mixed)
        torch.testing.assert_close(twice["loss_components"]["repair_attention_loss"], weak/2)
        for mask in (torch.zeros_like(region), torch.ones_like(region), torch.arange(16)<5):
            out = model.attention_readout(h,[16],dict(labels=labels,repair=mask))
            torch.testing.assert_close(out["loss"],out["loss_components"]["function_bce"])

    def test_autonomous_attention_excludes_repair_and_pairs(self):
        sample,_ = self.feature("x\ny\nz\n", repair=True)
        a = collate([{k: v for k,v in sample.items() if k != "repair"}])
        b = collate([sample])
        b["repair"] = ~b["repair"]
        for ablation in (None, *ABLATIONS):
            with self.subTest(ablation=ablation):
                model = FullFunctionClassifier(EmbeddingEncoder(), 1., ablation=ablation).eval()
                first, second = model(a,details=True), model(b,details=True)
                torch.testing.assert_close(first["logits"], second["logits"],rtol=0,atol=0)
                torch.testing.assert_close(first["attention"][0].sum(),torch.tensor(1.))
                torch.testing.assert_close(first["representations"][0], first["attention"][0] @ first["line_states"][0])
                if ablation == "mean_pooling":
                    self.assertIsNone(model.importance)
                    torch.testing.assert_close(first["attention"][0], torch.full((1,3), 1/3))
                    torch.testing.assert_close(first["representations"][0], first["line_states"][0].mean(0, keepdim=True))

    def test_no_context_keeps_all_windows_and_uses_unfused_lines(self):
        feature, ids = self.feature("x\n" + "a" * 520 + "\ny\n", repair=True)
        model = FullFunctionClassifier(EmbeddingEncoder(), 1., ablation="without_context").eval()
        batch = collate([feature])
        with patch.object(RelationAttention, "forward", side_effect=AssertionError("context was executed")):
            lines = model.encode_lines(batch)
            result = model(batch, details=True)
        self.assertEqual(int(batch["lengths"].sum())-2*len(batch["lengths"]), len(ids))
        self.assertTrue(model.repair_training)
        torch.testing.assert_close(result["line_states"][0], lines)

    def test_bce_only_ablation_still_trains_attention(self):
        model = FullFunctionClassifier(EmbeddingEncoder(), 1.3, ablation="without_repair_guidance").train()
        feature, _ = self.feature("x\ny\nz\n", repair=True)
        result = model(collate([feature]))
        self.assertEqual(set(result["loss_components"]), {"function_bce"})
        self.assertIsNotNone(model.context)
        self.assertIs(result["loss"], result["loss_components"]["function_bce"])
        result["loss"].backward()
        self.assertGreater(model.importance.weight.grad.norm().item(), 0)

    def test_all_ablations_start_with_the_same_shared_parameters_and_rng(self):
        torch.manual_seed(42)
        full = FullFunctionClassifier(EmbeddingEncoder(), 1.)
        reference_rng = torch.get_rng_state()
        for ablation in ABLATIONS:
            torch.manual_seed(42)
            model = FullFunctionClassifier(EmbeddingEncoder(), 1., ablation=ablation)
            self.assertTrue(torch.equal(torch.get_rng_state(), reference_rng))
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, full.state_dict()[name], rtol=0, atol=0)

    def test_mechanism_groups_keep_parse_uncertainty_and_exact_five_percent(self):
        self.assertEqual(relation_group(0, True), "Indeterminate")
        self.assertEqual(relation_group(0, False), "No Cross-window Relations")
        self.assertEqual(relation_group(1, True), "With Cross-window Relations")
        self.assertEqual(sparsity_group(0, 1020), "")
        self.assertEqual(sparsity_group(51, 1020), "Sparse")
        self.assertEqual(sparsity_group(52, 1020), "Non-sparse")

    def test_repair_edges_use_destination_or_actual_source_span(self):
        source = dict(line_numbers=np.array([9,12,13,14,21,25]),spans=torch.tensor([[0,2],[2,4],[4,5]]),
                      edges=torch.tensor([[0,2],[1,1],[4,1],[5,0],[5,2]]))
        related = repair_relation_edges(source,[12,14])
        np.testing.assert_array_equal(related,[False,True,True,True,False])
        geometry = edge_attributes(source)
        np.testing.assert_array_equal(geometry[3],[2,13,2])
        a,b = match_edges(related,geometry,np.random.default_rng(42))
        for lhs,rhs in zip((a,b),match_edges(related,geometry,np.random.default_rng(42)),strict=True):
            np.testing.assert_array_equal(lhs,rhs)
        self.assertEqual(len(set(a)),len(set(b)))
        self.assertEqual(len(a),2)
        self.assertTrue(related[a].all())
        self.assertFalse(related[b].any())

    def test_repair_relation_pair_uses_the_vulnerable_side_cohort(self):
        members = [
            dict(target=1,original_bpe=600,group=REPAIR_RELATIONS[0],parse_warning=False),
            dict(target=0,original_bpe=150,group="",parse_warning=False),
        ]
        for row,p,q in zip(members,[.8,.3],[.4,.3],strict=True):
            row[METHOD+"_probability"] = p
            row[NO_CONTEXT+"_probability"] = q
        table = subgroup_results(members,"group",REPAIR_RELATIONS,NO_CONTEXT,[(0,1)])
        record = next(r for r in table if r["method"]==METHOD and r["group"]==REPAIR_RELATIONS[0])
        self.assertEqual((record["samples"],record["pairs"],record["p_c"],record["pair_ranking_accuracy"]),(1,1,1,1))
        self.assertGreater(record["pair_logit_margin_median"],0)

    def test_probe_counts_keep_zero_separate_from_missing_negative(self):
        row = dict(optimizer_steps=3,eligible_probes_per_batch=float(np.float32(10/3)),
                   positive_probes_per_batch=float(np.float32(4/3)))
        gated = epoch_probes(row,3)
        self.assertEqual((gated["positive"],gated["negative"],gated["zero"],gated["nonpositive_unresolved"]),
                         (4,None,None,6))
        ungated = epoch_probes(dict(row,positive_probe_count=4,negative_probe_count=5),3)
        self.assertEqual(ungated["zero"],1)
        self.assertAlmostEqual(fractions(ungated)["negative_among_nonzero"],5/9)
        with self.assertRaises(ValueError):
            epoch_probes(dict(row,positive_probe_count=3,negative_probe_count=5),3)

    def test_attention_rank_counts_ties_as_half(self):
        self.assertEqual(repair_attention_ranking([.1,.4],[.1,.2]),.625)
        self.assertEqual(repair_attention_ranking([.2,.2],[.2,.2]),.5)

    def test_replay_rejects_even_tiny_fixed_threshold_disagreement(self):
        sample = {"example_probability": .5}
        with self.assertRaisesRegex(ValueError, "fixed threshold"):
            verify_replay(None,None,"example",{"probability":torch.tensor([.500001])},[sample])

    @torch.no_grad()
    def test_matched_readout_renormalizes_and_uses_correct_label_margin(self):
        model = FullFunctionClassifier(EmbeddingEncoder(),1.).eval()
        states = torch.randn(20,8)
        repair = np.isin(np.arange(20),[1,9])
        background = position_matched_background(repair,np.random.default_rng(42))
        np.testing.assert_array_equal(background,position_matched_background(repair,np.random.default_rng(42)))
        self.assertEqual(len(background),2)
        self.assertFalse(repair[background].any())
        masks = torch.from_numpy(np.stack((repair,np.isin(np.arange(20),background))))
        report = model.attention_readout(states,[len(states)],{},details=True)
        logits, weights = masked_attention_logits(model,states,masks)
        torch.testing.assert_close(weights.sum(1),torch.ones(2))
        self.assertEqual(weights[masks].abs().sum().item(),0)
        for i,mask in enumerate(masks):
            expected = model.attention_readout(states[~mask],[int((~mask).sum())],{})
            torch.testing.assert_close(logits[i],expected["logits"][0])
        result = readout_contribution(model,states,report["attention"][0][0],report["logits"][0],0,masks)
        self.assertAlmostEqual(result["repair_drop"],(logits[0]-report["logits"][0]).item())
        self.assertAlmostEqual(result["contribution_gap"],(logits[0]-logits[1]).item())
