"""Measure repair visibility, sparsity, and syntax-link distances on fixed Train/Valid splits."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import gzip
from itertools import accumulate, pairwise
import json

import numpy as np
from scipy.stats import spearmanr

from benchmark.data import tokenized_batches
from vendor.LongVul.syntax import intersects, merge, related_statements, source_parser
from vendor.LongVul.model import BODY_LENGTH, RELATION_TYPES, window_ends
from vendor.rgcl.model import load_tokenizer
from benchmark.data import DATA, DATASETS, GROUPS, ROOT, UNIX_BASE, dataset_rows
from vendor.rgcl.artifacts import write_json
from vendor.rgcl.data import read_secvuleval

OUTPUT = ROOT / "results/motivation"
SPLITS = ("train", "valid")
QUANTILES = (.10, .25, .50, .75, .90, .95)


def line_spans(numbers, line_ends, starts, ends):
    regions = merge((n, n + 1) for n in numbers)
    return merge((bisect_right(ends, line_ends[a]), bisect_left(starts, line_ends[b])) for a, b in regions)


def length(regions):
    return sum(b - a for a, b in regions)


def window_extent(span, cuts):
    a, b = span
    return bisect_right(cuts, a), bisect_right(cuts, b - 1)


def visibility(spans):
    total = length(spans)
    visible = sum(max(0, min(b, BODY_LENGTH) - a) for a, b in spans)
    if not total:
        return None, 0
    return ("complete" if visible == total else "omitted" if not visible else "partial"), visible


def native_entries(value):
    if value is None:
        return []
    try:
        entries = json.loads(value)
    except (ValueError, TypeError):
        return None
    if not isinstance(entries, list) or any(not isinstance(e, list) or len(e) != 2 or
                                            not isinstance(e[0], int) or not isinstance(e[1], str) for e in entries):
        return None
    return [(line, code) for line, code in entries if code.strip()]


def verified_statements(lines, record):
    """Align absolute patch lines, then verify every statement against the source."""
    statements, changed = (native_entries(record[name]) for name in ("changed_statements", "changed_lines"))
    if statements is None or changed is None:
        return "format", 0, 0, set()
    if not statements:
        return "empty", 0, 0, set()
    by_text = defaultdict(list)
    for i, line in enumerate(lines):
        by_text[line.strip()].append(i)
    # A single file-to-function coordinate shift must agree with every exact
    # line anchor. Repeated identical lines cannot define a shift by themselves.
    votes = [{local - absolute for local in by_text[text.strip()]} for absolute, text in changed
             if by_text[text.strip()]]
    shifts = set.intersection(*votes) if votes else set()
    if len(shifts) != 1:
        return "unanchored", len(statements), 0, set()
    shift = next(iter(shifts))
    matched, mapped = 0, set()
    for absolute, snippet in statements:
        first = absolute + shift
        count = len(snippet.strip("\r\n").splitlines())
        if not (0 <= first < first + count <= len(lines)):
            continue
        expected = " ".join(snippet.split())
        actual = " ".join("".join(lines[first:first+count]).split())
        if expected in actual:
            matched += 1
            mapped.update(range(first, first+count))
    return "verified" if matched == len(statements) else "incomplete", len(statements), matched, mapped


def analyze_row(row, code, ids, offsets, parser, native=None):
    if not ids or not row["sample_key"]:
        raise ValueError("No BPE or fixed-split sample identity")
    lines = code.splitlines(keepends=True)
    line_ends = list(accumulate(map(len, lines), initial=0))
    starts, ends = zip(*offsets)
    cuts = list(window_ends(len(ids), [bisect_left(starts, end) for end in line_ends[1:]]))
    fixed = list(range(BODY_LENGTH, len(ids), BODY_LENGTH)) + [len(ids)]
    reliably_paired = row["diff_reliable"]
    changed = set(row["lines_ground_truth"]) if reliably_paired else set()
    if changed and (min(changed) < 0 or max(changed) >= len(lines)):
        raise ValueError(f"Changed line outside function {row['sample_key']}")
    edits = line_spans(changed, line_ends, starts, ends)
    mode, visible = visibility(edits)
    relation_rows, warning = [], None
    if edits:
        links, warning = related_statements(code, offsets, parser)
        for kind, source, dest in sorted(links):
            if kind not in RELATION_TYPES or not (0 <= source[0] < source[1] <= len(ids)):
                continue
            statement, context = intersects(source, edits), intersects(dest, edits)
            if statement or context:
                a, b = window_extent(source, cuts)
                c, d = window_extent(dest, cuts)
                fa, fb = window_extent(source, fixed)
                fc, fd = window_extent(dest, fixed)
                gap = max(0, dest[0] - source[1], source[0] - dest[1])
                relation_rows.append((kind, gap, a != b or a != c or a != d, b < c or d < a,
                                      fa != fb or fa != fc or fa != fd, statement, context))
    result = dict(sample_key=row["sample_key"], target=row["target"], reliable_pair=reliably_paired, bpe=len(ids),
                  windows=len(cuts), edit_lines=len(changed), edit_regions=edits, edit_bpe=length(edits),
                  head=mode, head_edit_bpe=visible, edit_windows=[window_extent(span,cuts) for span in edits],
                  fixed_edit_windows=[window_extent(span,fixed) for span in edits], parse_warning=warning,
                  relations=relation_rows)
    if native is not None and row["target"] == 1:
        status, available, mapped, statement_lines = verified_statements(lines, native[row["source_row"]])
        spans = line_spans(statement_lines, line_ends, starts, ends) if status == "verified" else []
        native_head, _ = visibility(spans)
        overlap = len(changed & statement_lines) if edits and spans else None
        result["native"] = dict(status=status, available=available, mapped=mapped, bpe=length(spans), head=native_head,
                                exact_line_set=changed == statement_lines if overlap is not None else None,
                                line_jaccard=overlap/len(changed | statement_lines) if overlap is not None else None,
                                line_recall=overlap/len(changed) if overlap is not None else None)
    return result


def quantile(values):
    return ({f"p{round(100*q)}":float(x) for q,x in zip(QUANTILES,np.quantile(values,QUANTILES),strict=True)}
            if len(values) else {})


def across(extents):
    return bool(extents and extents[0][0] != extents[-1][1])


def relation_stats(rows):
    relations = [e for row in rows for e in row["relations"]]
    result = {}
    for kind in ("all", *RELATION_TYPES):
        edges = relations if kind == "all" else [e for e in relations if e[0] == kind]
        result[kind] = dict(links=len(edges), edited_statement=sum(e[5] for e in edges), edited_context=sum(e[6] for e in edges),
                            cross_window=sum(e[2] for e in edges), disjoint_windows=sum(e[3] for e in edges),
                            cross_fixed_window=sum(e[4] for e in edges), bpe_gap=quantile([e[1] for e in edges]),
                            gap_at_least_510=sum(e[1] >= BODY_LENGTH for e in edges))
    return result


def summarize(rows):
    repaired = [r for r in rows if r["edit_bpe"]]
    multiregion = [r for r in repaired if len(r["edit_regions"]) > 1]
    ratios = [r["edit_bpe"] / r["bpe"] for r in repaired]
    sizes = [r["bpe"] for r in repaired]
    rho = float(spearmanr(sizes,ratios).statistic) if len(set(sizes))>1 and len(set(ratios))>1 else None
    native = [(r,r["native"]) for r in rows if "native" in r]
    compared = [(r,a) for r,a in native if a["line_jaccard"] is not None]
    return dict(
        functions=len(rows), vulnerable=sum(r["target"] for r in rows),
        reliable_pairs=sum(r["reliable_pair"] for r in rows), with_direct_edits=len(repaired),
        long=sum(r["bpe"]>BODY_LENGTH for r in rows), function_bpe=quantile([r["bpe"] for r in rows]),
        head={k:sum(r["head"]==k for r in repaired) for k in ("complete","partial","omitted")},
        head_edit_bpe=sum(r["head_edit_bpe"] for r in repaired), total_edit_bpe=sum(r["edit_bpe"] for r in repaired),
        edit_bpe=quantile([r["edit_bpe"] for r in repaired]), edit_fraction=quantile(ratios),
        edit_fraction_le_1pct=sum(x <= .01 for x in ratios), edit_fraction_le_5pct=sum(x <= .05 for x in ratios),
        length_fraction_spearman=rho, repair_regions=quantile([len(r["edit_regions"]) for r in repaired]),
        multiregion_functions=len(multiregion), edit_hunks=sum(len(r["edit_regions"]) for r in repaired),
        cross_window_hunks=sum(a!=b for r in repaired for a,b in r["edit_windows"]),
        functions_with_edits_across_windows=sum(across(r["edit_windows"]) for r in repaired),
        multiregion_edits_across_windows=sum(across(r["edit_windows"]) for r in multiregion),
        functions_with_edits_across_fixed_windows=sum(across(r["fixed_edit_windows"]) for r in repaired),
        first_last_edit_span=quantile([r["edit_regions"][-1][1]-r["edit_regions"][0][0] for r in multiregion]),
        consecutive_edit_gap=quantile([b-c for r in multiregion for (_,c),(b,_) in pairwise(r["edit_regions"])]),
        parse_warning_functions=sum(bool(r["parse_warning"]) for r in repaired),
        edit_functions_with_any_relation=sum(bool(r["relations"]) for r in repaired),
        edit_functions_with_cross_relation=sum(any(e[2] for e in r["relations"]) for r in repaired),
        edit_functions_with_disjoint_relation=sum(any(e[3] for e in r["relations"]) for r in repaired),
        edited_statement_relation_functions=sum(any(e[5] for e in r["relations"]) for r in repaired),
        edited_statement_cross_relation_functions=sum(any(e[2] and e[5] for e in r["relations"]) for r in repaired),
        relations=relation_stats(repaired),
        native=dict(status={state:sum(a["status"]==state for _,a in native) for state in
                            ("format","empty","unanchored","incomplete","verified")},
                    comparable=len(compared), exact_line_sets=sum(a["exact_line_set"] for _,a in compared),
                    line_jaccard=quantile([a["line_jaccard"] for _,a in compared]),
                    line_recall=quantile([a["line_recall"] for _,a in compared]),
                    head_agreement=sum(a["head"]==r["head"] for r,a in compared),
                    head={k:sum(a["head"]==k for _,a in native) for k in ("complete","partial","omitted")}) if native else None)


def analyze(dataset, split, tokenizer, native):
    rows = dataset_rows(dataset,split,with_diff=True)
    parser = source_parser()
    observations = []
    for batch, texts, encoding in tokenized_batches(rows,tokenizer):
        observations.extend(analyze_row(row, code, ids, offsets, parser, native) for row,code,ids,offsets in
                            zip(batch,texts,encoding["input_ids"],encoding["offset_mapping"],strict=True))
    result = {group:summarize([r for r in observations if lo <= r["bpe"] <= hi]) for group,(lo,hi) in GROUPS.items()}
    result["by_label"] = {str(y):summarize([r for r in observations if r["target"]==y]) for y in (0,1)}
    with gzip.open(OUTPUT/f"{dataset}_{split}.jsonl.gz","wt",encoding="utf-8") as stream:
        for r in observations:
            short = dict(r, relations=len(r["relations"]), cross_relations=sum(e[2] for e in r["relations"]),
                         longest_relation_gap=max((e[1] for e in r["relations"]),default=None))
            stream.write(json.dumps(short,separators=(",",":"),allow_nan=False)+"\n")
    print(dataset,split,len(observations),result["overall"]["with_direct_edits"],flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",choices=tuple(DATASETS),default=tuple(DATASETS))
    cli = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    tokenizer = load_tokenizer("unixcoder",UNIX_BASE)
    for dataset in cli.datasets:
        native = ({r["idx"]:r for r in read_secvuleval(DATA,["idx","changed_lines","changed_statements"])}
                  if dataset == "secvuleval" else None)
        result = {split:analyze(dataset,split,tokenizer,native) for split in SPLITS}
        write_json(OUTPUT/f"{dataset}.json",result)


if __name__=="__main__":
    main()
