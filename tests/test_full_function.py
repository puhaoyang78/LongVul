import unittest
from types import SimpleNamespace

import torch
from torch import nn

from vendor.LongVul.model import (PROBE_MASS, FullFunctionClassifier, RelationAttention,
                                  collate, encode_source, physical_lines, window_ends)
from vendor.LongVul.syntax import source_parser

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
        # The extra unsupervised function still counts in the batch denominator.
        mixed = dict(labels=torch.cat((labels, 1-labels)), repair=torch.cat((region,torch.zeros_like(region))))
        twice = model.attention_readout(torch.cat((h,h)), [16,16], mixed)
        torch.testing.assert_close(twice["loss_components"]["repair_attention_loss"], weak/2)
        for mask in (torch.zeros_like(region), torch.ones_like(region), torch.arange(16)<5):
            out = model.attention_readout(h,[16],dict(labels=labels,repair=mask))
            torch.testing.assert_close(out["loss"],out["loss_components"]["function_bce"])

    def test_autonomous_attention_excludes_repair_and_pairs(self):
        model = FullFunctionClassifier(EmbeddingEncoder(), 1.).eval()
        sample,_ = self.feature("x\ny\nz\n", repair=True)
        a = collate([{k: v for k,v in sample.items() if k != "repair"}])
        b = collate([sample])
        b["repair"] = ~b["repair"]
        first, second = model(a,details=True), model(b,details=True)
        torch.testing.assert_close(first["logits"], second["logits"],rtol=0,atol=0)
        torch.testing.assert_close(first["attention"][0].sum(),torch.tensor(1.))
        torch.testing.assert_close(first["representations"][0], first["attention"][0] @ first["line_states"][0])
