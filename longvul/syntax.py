"""Map C/C++ syntax and lexical relationships to source-token intervals."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import accumulate
CONTROL = {"if_statement", "for_statement", "for_range_loop", "while_statement", "do_statement", "switch_statement"}
STATEMENT = {"declaration", "expression_statement", "return_statement", "break_statement", "continue_statement",
             "goto_statement", "throw_statement", "co_return_statement"}


def source_parser():
    from tree_sitter import Language, Parser
    from tree_sitter_cpp import language

    return Parser(Language(language()))


def intersects(span, spans):
    return any(span[0] < end and start < span[1] for start, end in spans)


def contains(span, spans):
    return any(start <= span[0] and span[1] <= end for start, end in spans)


def merge(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        elif start < end:
            merged.append((start, end))
    return merged


def declarator_name(node):
    while node is not None and node.type != "identifier":
        if node.type == "reference_declarator" and node.named_child_count == 1:
            node = node.named_children[0]
        else:
            node = node.child_by_field_name("declarator")
    return node


def control_header(node):
    body = node.child_by_field_name("body") or node.child_by_field_name("consequence")
    if body is None or body.is_missing:
        return None
    if node.type == "do_statement":
        marker = next((part for part in node.children if part.type == "while"), None)
        if marker is not None and not node.has_error:
            return (marker.start_byte, node.end_byte), (body.start_byte, body.end_byte)
        return None
    prefix = [part for part in node.children if part.end_byte <= body.start_byte]
    condition = next((part for part in reversed(prefix) if part.type in {"condition_clause", ")"}), None)
    if condition is not None and not condition.is_missing and not any(part.has_error for part in prefix):
        return (node.start_byte, condition.end_byte), (body.start_byte, node.end_byte)
    return None


def related_statements(code, offsets, parser):
    """Find enclosing conditions, in-scope declarations and preceding assignments."""
    source = code.encode("utf-8")
    root = parser.parse(source).root_node
    if len(source) == len(code):
        starts, ends = zip(*offsets)
    else:
        byte_at = list(accumulate((len(c.encode("utf-8")) for c in code), initial=0))
        starts, ends = zip(*((byte_at[a], byte_at[b]) for a, b in offsets))

    def bpe(start, end):
        return bisect_right(ends, start), bisect_left(starts, end)

    scopes = [(None, None)]
    definitions, statements, named_sites = defaultdict(list), [], set()
    stack = [(root, 0, None)]
    while stack:
        node, scope, statement = stack.pop()
        kind = node.type
        if kind in CONTROL or kind in {"compound_statement", "else_clause", "lambda_expression"}:
            header = control_header(node) if kind in CONTROL else None
            outer = scope
            scope = len(scopes)
            scopes.append((outer, header))
            statement = None
        if kind in STATEMENT:
            statement = None
            if not node.has_error:
                span = bpe(node.start_byte, node.end_byte)
                if span[0] < span[1]:
                    statement = (span, scope, {})
                    statements.append(statement)
                if kind == "declaration":
                    names = [declarator_name(d) for d in node.children_by_field_name("declarator")]
                    for name in (d for d in names if d is not None):
                        named_sites.add(name.start_byte)
                        definitions[scope, name.text, "declaration"].append(span)
                elif kind == "expression_statement" and node.named_child_count:
                    expr = node.named_children[0]
                    lhs = expr.child_by_field_name("left") if expr.type == "assignment_expression" else None
                    if lhs is not None and lhs.type == "identifier":
                        definitions[scope, lhs.text, "assignment"].append(span)
        if kind == "identifier" and statement is not None and node.start_byte not in named_sites:
            span = bpe(node.start_byte, node.end_byte)
            if contains(span, [statement[0]]):
                statement[2].setdefault(node.text, span[0])
        stack.extend((child, scope, statement) for child in reversed(node.named_children))

    links = set()
    for statement, scope, names in statements:
        cursor = scope
        while cursor is not None:
            cursor, header = scopes[cursor]
            if header and contains(statement, [bpe(*header[1])]):
                links.add(("condition", statement, bpe(*header[0])))
        for name, use in names.items():
            cursor, assignment = scope, None
            while cursor is not None:
                decls = definitions.get((cursor, name, "declaration"), ())
                writes = definitions.get((cursor, name, "assignment"), ())
                di = bisect_right(decls, (statement[0], -1)) - 1
                wi = bisect_right(writes, (statement[0], -1)) - 1
                if assignment is None and wi >= 0 and writes[wi][1] <= use:
                    assignment = writes[wi]
                if di >= 0 and decls[di][1] <= use:
                    decl = decls[di]
                    links.add(("declaration", statement, decl))
                    if assignment is not None and assignment[0] < decl[1]:
                        assignment = None
                    break
                cursor = scopes[cursor][0]
            if assignment is not None:
                links.add(("assignment", statement, assignment))

    return {link for link in links if link[2][0] < link[2][1]}, root.has_error
