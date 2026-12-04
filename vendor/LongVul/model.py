"""End-to-end full-function UniXcoder with cross-window relations and function readouts."""
import math
from bisect import bisect_right
from itertools import accumulate
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from benchmark.data import tokenized_batches, dataset_rows
from vendor.LongVul.syntax import related_statements, source_parser
from vendor.rgcl.config import MAX_LENGTH

BODY_LENGTH = MAX_LENGTH - 2
WINDOW_BATCH = 8
MATCH_WIDTH = 128
RELATION_TYPES = ("condition", "declaration", "assignment")
PROBE_MASS = .25
METHOD = "repair_guided_attention"
ABLATIONS = ("without_context", "without_repair_guidance", "without_utility_gating", "mean_pooling")
ABLATION_DATASETS = ("primevul_paired", "secvuleval")


def window_ends(length, line_cuts):
    """End a window at the last complete line, or split an oversized line."""
    cuts = sorted(set(line_cuts))
    start = 0
    while start < length:
        limit = min(start + BODY_LENGTH, length)
        i = bisect_right(cuts, limit) - 1
        start = cuts[i] if i >= 0 and cuts[i] > start else limit
        yield start


def physical_lines(code, offsets):
    """Map all source positions to physical lines, conserving cross-line token mass."""
    ends = np.fromiter(accumulate(map(len, code.splitlines(keepends=True))), dtype=np.int64)
    starts, stops = np.asarray(offsets, dtype=np.int64).T
    first = np.minimum(np.searchsorted(ends, starts, side="right"), len(ends) - 1)
    last = np.minimum(np.searchsorted(ends, np.maximum(starts, stops - 1), side="right"), len(ends) - 1)
    widths = last - first + 1
    tokens = np.repeat(np.arange(len(starts)), widths)
    indices = first[tokens] + np.arange(len(tokens)) - (np.cumsum(widths) - widths)[tokens]
    line_numbers, indices = np.unique(indices, return_inverse=True)
    weights = np.reciprocal(widths[tokens].astype(np.float32))
    mass = np.bincount(indices, weights=weights, minlength=len(line_numbers)).astype(np.float32)
    first = np.searchsorted(line_numbers, first)
    last = np.searchsorted(line_numbers, last)
    return tokens, indices, weights, mass, first, last, line_numbers, np.searchsorted(starts, ends)


def cross_window_relations(links, first, last, token_windows):
    """Map each cross-window syntax relation to a statement line and context line span."""
    first_window = np.full(last.max() + 1, token_windows[-1], dtype=np.int64)
    last_window = np.zeros_like(first_window)
    np.minimum.at(first_window, first, token_windows)
    np.maximum.at(last_window, last, token_windows)
    # Overlapping BPE offsets can put a token on multiple lines. Propagate its
    # window to intermediate lines too, including blank lines in multiline tokens.
    for token in np.flatnonzero(last > first):
        span = slice(first[token], last[token] + 1)
        first_window[span] = np.minimum(first_window[span], token_windows[token])
        last_window[span] = np.maximum(last_window[span], token_windows[token])

    edges = set()
    counts = {kind: [0, 0, 0] for kind in RELATION_TYPES}
    distance = 0
    for kind, (a, b), (c, d) in links:
        if kind not in counts or a >= b or c >= d:
            continue
        counts[kind][0] += 1
        lo, hi = token_windows[c], token_windows[d - 1]
        if token_windows[a] == token_windows[b - 1] == lo == hi:
            continue
        counts[kind][1] += 1
        context = (first[c], last[d - 1] + 1)
        mapped = False
        for line in range(first[a], last[b - 1] + 1):
            if context == (line, line + 1) or first_window[line] == last_window[line] == lo == hi:
                continue
            edges.add((line, context))
            mapped = True
        if mapped:
            counts[kind][2] += 1
            distance = max(distance, a - d, c - b)
    spans = sorted({span for _, span in edges})
    index = {span: i for i, span in enumerate(spans)}
    pairs = [(line, index[span]) for line, span in sorted(edges)]
    return (torch.tensor(spans, dtype=torch.long).reshape(-1, 2),
            torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), counts, distance)


def encode_source(code, ids, offsets, tokenizer, parser):
    if not ids or not code:
        raise ValueError("A full-function sample has no source BPE")
    tokens, lines, weights, mass, first, last, numbers, cuts = physical_lines(code, offsets)
    ends = list(window_ends(len(ids), cuts))
    starts = [0, *ends[:-1]]
    token_windows = np.repeat(np.arange(len(ends)), np.subtract(ends, starts))
    positions = token_windows * MAX_LENGTH + 1 + np.arange(len(ids)) - np.asarray(starts)[token_windows]
    inputs = np.full((len(ends), MAX_LENGTH), tokenizer.pad_token_id, dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        inputs[i, :b - a + 2] = [tokenizer.cls_token_id, *ids[a:b], tokenizer.sep_token_id]
    feature = dict(input_ids=torch.from_numpy(inputs), lengths=torch.tensor(np.subtract(ends, starts) + 2),
                   positions=torch.tensor(positions[tokens]), line_ids=torch.from_numpy(lines),
                   membership=torch.from_numpy(weights), mass=torch.from_numpy(mass), line_numbers=numbers,
                   original_bpe=len(ids))
    if parser is not None:
        links, error = related_statements(code, offsets, parser)
        spans, edges, count, distance = cross_window_relations(links, first, last, token_windows)
        feature.update(spans=spans, edges=edges, relations=count, max_relation_distance=distance, parse_error=error)
    return feature


class FullFunctionData:
    def __init__(self, dataset, split, tokenizer, *, repair_training=True):
        start = perf_counter()
        with_repair = split == "train" and repair_training
        rows = dataset_rows(dataset, split, with_diff=with_repair)
        parser = source_parser()
        self.split = split
        self.features = []
        for batch, texts, encoded in tokenized_batches(rows, tokenizer):
            for row, code, ids, offsets in zip(batch, texts, encoded["input_ids"], encoded["offset_mapping"], strict=True):
                feature = encode_source(code, ids, offsets, tokenizer, parser)
                feature.update(sample_key=row["sample_key"], target=row["target"])
                if with_repair:
                    edits = row["lines_ground_truth"] if row["diff_reliable"] else []
                    feature["repair"] = torch.tensor(np.isin(feature["line_numbers"], edits))
                self.features.append(feature)
        self.targets = torch.tensor([row["target"] for row in rows])
        self.preparation_seconds = perf_counter() - start

    def __getitem__(self, index):
        return self.features[index]

    def __len__(self):
        return len(self.features)


def collate(features):
    counts = [len(f["mass"]) for f in features]
    line_starts = list(accumulate(counts, initial=0))
    window_starts = list(accumulate((len(f["lengths"]) for f in features), initial=0))
    line_ids = torch.cat([f["line_ids"] + offset for f, offset in zip(features, line_starts)])
    positions = torch.cat([f["positions"] + offset * MAX_LENGTH for f, offset in zip(features, window_starts)])
    lengths = torch.cat([f["lengths"] for f in features])
    chunks = []
    start_entry = 0
    for a in range(0, len(lengths), WINDOW_BATCH):
        b = min(a + WINDOW_BATCH, len(lengths))
        end_entry = int(torch.searchsorted(positions, b * MAX_LENGTH))
        segment = line_ids[start_entry:end_entry]
        lo, hi = torch.aminmax(segment)
        chunks.append((a, b, start_entry, end_entry, int(lo), int(hi) + 1, int(lengths[a:b].max())))
        start_entry = end_entry
    batch = dict(input_ids=torch.cat([f["input_ids"] for f in features]), lengths=lengths,
                 positions=positions, line_ids=line_ids, counts=torch.tensor(counts), chunks=torch.tensor(chunks),
                 membership=torch.cat([f["membership"] for f in features]), mass=torch.cat([f["mass"] for f in features]),
                 labels=torch.tensor([f["target"] for f in features]))
    span_starts = accumulate((len(f["spans"]) for f in features), initial=0)
    batch["spans"] = torch.cat([f["spans"] + i for f, i in zip(features, line_starts)])
    batch["edges"] = torch.cat([f["edges"] + torch.tensor([i, j])
                                for f, i, j in zip(features, line_starts, span_starts)])
    if "repair" in features[0]:
        batch["repair"] = torch.cat([f["repair"] for f in features])
    return batch


class RelationAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, MATCH_WIDTH, bias=False)
        self.key = nn.Linear(width, MATCH_WIDTH, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, lines, spans, edges):
        if not edges.numel():
            return lines
        starts, ends = spans.unbind(1)
        prefix = F.pad(lines.cumsum(0), (0, 0, 1, 0))
        contexts = (prefix.index_select(0, ends) - prefix.index_select(0, starts)) / (ends - starts)[:, None]
        to_line, from_span = edges.unbind(1)
        query = self.query(lines).index_select(0, to_line)
        key = self.key(contexts).index_select(0, from_span)
        logits = (query * key).sum(-1).float() / math.sqrt(MATCH_WIDTH)
        maxima = logits.new_full((len(lines),), -torch.inf).scatter_reduce_(0, to_line, logits.detach(), reduce="amax")
        weights = (logits - maxima.index_select(0, to_line)).exp()
        normalizer = logits.new_zeros(len(lines)).index_add_(0, to_line, weights)
        weights = weights / normalizer.index_select(0, to_line)
        values = self.value(contexts).index_select(0, from_span) * weights[:, None]
        return lines + torch.zeros_like(lines).index_add_(0, to_line, values)


class FullFunctionClassifier(nn.Module):
    def __init__(self, encoder, positive_weight, *, ablation=None):
        super().__init__()
        if ablation is not None and ablation not in ABLATIONS:
            raise ValueError(f"Unknown LongVul ablation: {ablation}")
        self.encoder = encoder
        self.positive_weight = positive_weight
        self.repair_training = ablation not in ("without_repair_guidance", "mean_pooling")
        self.utility_gating = ablation != "without_utility_gating"
        width = encoder.config.hidden_size
        self.importance = nn.Linear(width, 1, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, MATCH_WIDTH),
                                  nn.GELU(), nn.Dropout(.1), nn.Linear(MATCH_WIDTH, 1))
        self.context = RelationAttention(width)
        # Match the initialization and RNG state of shared modules across runs.
        if ablation == "without_context":
            self.context = None
        if ablation == "mean_pooling":
            self.importance = None
        self.window_gradients = None

    def attention_readout(self, lines, counts, batch, details=False):
        """Use the value of a repair probe to supervise the autonomous attention."""
        with torch.autocast(device_type=lines.device.type, enabled=False):
            lines = lines.float()
            states = lines.split(counts)
            if self.importance is None:
                pooled = torch.stack([h.mean(0) for h in states])
                attention = [h.new_full((len(h),), 1 / len(h)) for h in states] if details else None
            else:
                scores = self.importance(lines).flatten().split(counts)
                attention = [s.softmax(0) for s in scores]
                pooled = torch.stack([a @ h for a, h in zip(attention, states, strict=True)])
            logits = self.head(pooled).flatten()
            result = dict(logits=logits, probability=logits.sigmoid())
            if details:
                result.update(attention=[a[None, :] for a in attention],
                              representations=[z[None, :] for z in pooled], line_states=states)
            if "labels" not in batch:
                return result
            labels = batch["labels"].float()
            bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=logits.new_tensor(self.positive_weight))
            result.update(loss=bce, loss_components=dict(function_bce=bce))
            if not self.training or not self.repair_training or "repair" not in batch:
                return result
            owners, probes, gaps = [], [], []
            for i, (h, mask) in enumerate(zip(states, batch["repair"].split(counts), strict=True)):
                if not mask.any() or mask.all():
                    continue
                h = h.detach()
                # Only the importance layer receives the auxiliary gradient.
                u = self.importance(h).flatten()
                log_mass = u[mask].logsumexp(0) - u.logsumexp(0)
                gap = (math.log(PROBE_MASS) - log_mass).relu()
                with torch.no_grad():
                    regional = u[mask].softmax(0) @ h[mask]
                    background = u[~mask].softmax(0) @ h[~mask]
                    probes.append(torch.where(gap > 0, PROBE_MASS * regional + (1-PROBE_MASS) * background,
                                              pooled[i].detach()))
                gaps.append(gap)
                owners.append(i)
            zero = logits.new_zeros(())
            auxiliary, gain_sum = zero, zero
            positive_count = negative_count = logits.new_zeros((), dtype=torch.long)
            if owners:
                with torch.no_grad():
                    # Both scores use exactly the same head with classifier dropout disabled.
                    compared = torch.cat((pooled[owners], torch.stack(probes)))
                    for layer in self.head:
                        if not isinstance(layer, nn.Dropout):
                            compared = layer(compared)
                    base, probe = compared.flatten().chunk(2)
                    sign = 2 * labels[owners] - 1
                    gains = (sign * probe).sigmoid() - (sign * base).sigmoid()
                    weights = gains.clamp_min(0) if self.utility_gating else gains.abs()
                    gain_sum, positive_count = weights.sum(), (gains > 0).sum()
                    if not self.utility_gating:
                        negative_count = (gains < 0).sum()
                auxiliary = (weights * torch.stack(gaps)).sum() / len(counts)
            result["loss"] = bce + auxiliary
            result["loss_components"].update(repair_attention_loss=auxiliary, probe_gain_per_function=gain_sum/len(counts),
                    positive_probes_per_batch=positive_count.float(), eligible_probes_per_batch=zero + len(owners))
            if not self.utility_gating:
                result["batch_counts"] = dict(positive_probe_count=positive_count,
                                             negative_probe_count=negative_count)
            return result

    def encode_chunk(self, ids, lengths, positions, line_ids, membership, line_count):
        mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
        states = self.encoder(ids, attention_mask=mask).last_hidden_state
        if self.window_gradients is not None and states.requires_grad:
            def record(grad):
                self.window_gradients.append(grad.detach().float().square().sum((1, 2)).sqrt().cpu())
            states.register_hook(record)
        width = states.shape[-1]
        states = states.reshape(-1, width).index_select(0, positions).float() * membership[:, None]
        return states.new_zeros((line_count, width)).index_add_(0, line_ids, states)

    def encode_lines(self, batch):
        pieces, indices = [], []
        for a, b, p, q, lo, hi, width in batch["chunks"].tolist():
            ids = batch["input_ids"][a:b, :width]
            positions = batch["positions"][p:q]
            positions = ((positions // MAX_LENGTH - a) * width) + positions % MAX_LENGTH
            args = (ids, batch["lengths"][a:b], positions, batch["line_ids"][p:q] - lo,
                    batch["membership"][p:q], hi - lo)
            if self.training:
                pooled = checkpoint(self.encode_chunk, *args, use_reentrant=False)
            else:
                pooled = self.encode_chunk(*args)
            pieces.append(pooled)
            indices.append(torch.arange(lo, hi, device=pooled.device))
        sums = pooled.new_zeros((len(batch["mass"]), pooled.shape[-1]))
        sums = sums.index_add_(0, torch.cat(indices), torch.cat(pieces))
        return sums / batch["mass"][:, None]

    def forward(self, batch, *, details=False):
        lines = self.encode_lines(batch)
        if self.context is not None:
            lines = self.context(lines, batch["spans"], batch["edges"])
        return self.attention_readout(lines, batch["counts"].tolist(), batch, details)
