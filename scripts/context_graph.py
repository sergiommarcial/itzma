#!/usr/bin/env python3
"""Measures which module of itzma-core names which, grouped by the contexts of
docs/architecture/contexts.toml, and writes the import graph.

A text scan: it follows `crate::` and `super::` paths and the root re-exports,
with comments, strings and `#[cfg(test)]` items removed. It cannot see a method
call on a value whose type is never named.

    python3 scripts/context_graph.py            # write the report
    python3 scripts/context_graph.py --stdout
    python3 scripts/context_graph.py --check    # fail on a new boundary violation
    python3 scripts/context_graph.py --update   # take fixed violations off the list
    python3 scripts/context_graph.py --rename OLD=NEW ..  # a module moved

The violations that exist are listed in docs/architecture/boundaries-allowed.txt,
one `from -> to count` per line. The list may only shrink: `--check` fails on a
new or grown entry and on a stale one, and `--update` never adds or raises one
(it only writes the list from scratch when there is none). `--rename` carries
entries over to a module's new name; the total never grows.
"""

import collections
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "crates/itzma-core/src"
MAP = ROOT / "docs/architecture/contexts.toml"
REPORT = ROOT / "docs/architecture/import-graph.md"
ALLOWED = ROOT / "docs/architecture/boundaries-allowed.txt"

# Directories that group contexts and belong to none.
LAYERS = {("domain",)}

LITERAL = re.compile(
    r"""//[^\n]*            |
        /\*.*?\*/           |
        b?r(\#*)".*?"\1     |
        b?"(?:\\.|[^"\\])*" |
        b?'(?:\\.[^']*|[^'\\])'
    """,
    re.VERBOSE | re.DOTALL,
)
TOKEN = re.compile(r"::|\w+|\S")


def strip_literals(text):
    return LITERAL.sub(" ", text)


def strip_tests(text):
    """Removes every item marked `#[cfg(test)]` or `#[cfg(all(test, ..))]`."""
    attr = re.compile(r"#\[cfg\((?:all\()?\s*test\b[^\]]*\]")
    while found := attr.search(text):
        depth, i = 0, found.end()
        while i < len(text):
            char = text[i]
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
                if depth == 0 and char == "}":
                    break
            elif char == ";" and depth == 0:
                break
            i += 1
        text = text[: found.start()] + text[i + 1 :]
    return text


def tree(tokens, i, prefix):
    """Reads a path or a `{..}` group at `tokens[i]`; returns (paths, next index)."""
    if i < len(tokens) and tokens[i] == "{":
        paths, i = [], i + 1
        while i < len(tokens) and tokens[i] != "}":
            found, i = tree(tokens, i, prefix)
            paths += found
            while i < len(tokens) and tokens[i] not in (",", "}"):
                i += 1
            if i < len(tokens) and tokens[i] == ",":
                i += 1
        return paths, i + 1
    if i >= len(tokens) or not (tokens[i] == "*" or tokens[i][0].isalnum() or tokens[i][0] == "_"):
        return [prefix], i
    path = prefix + [tokens[i]]
    if i + 1 < len(tokens) and tokens[i + 1] == "::":
        return tree(tokens, i + 2, path)
    return [path], i + 1


def references(text, module):
    """Every absolute path `text`, the file of `module`, names with `crate::` or `super::`."""
    tokens = TOKEN.findall(strip_tests(strip_literals(text)))
    paths = []
    for i, token in enumerate(tokens):
        if token not in ("crate", "super") or tokens[i + 1 : i + 2] != ["::"]:
            continue
        if i and tokens[i - 1] == "::":
            continue
        base, j = [], i + 2
        if token == "super":
            base = module[:-1]
            while tokens[j : j + 2] == ["super", "::"]:
                base, j = base[:-1], j + 2
        found, _ = tree(tokens, j, base)
        paths += found
    return paths


def module_of(file):
    parts = list(file.relative_to(SRC).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "mod" else parts


def reexports(lib):
    """Name re-exported at the crate root -> the path it stands for."""
    names = {}
    for body in re.findall(r"^pub(?:\(crate\))? use ([^;]+);", strip_literals(lib), re.MULTILINE):
        paths, _ = tree(TOKEN.findall(body), 0, [])
        for path in paths:
            names[path[-1]] = path
    return names


def resolve(path, modules, roots):
    """The module a path points into, or None for something `lib.rs` itself holds."""
    seen = set()
    # `pub use log::Entry` where `log` is itself re-exported from `d`.
    while path and tuple(path[:1]) not in modules and path[0] in roots and path[0] not in seen:
        seen.add(path[0])
        path = roots[path[0]] + path[1:]
    end = 0
    while end < len(path) and tuple(path[: end + 1]) in modules:
        end += 1
    return tuple(path[:end]) or None


def unit_of(module, units):
    """The longest entry of the map that is `module` or a parent of it."""
    for end in range(len(module), 0, -1):
        name = "/".join(module[:end])
        if name in units:
            return name
    return None


def cycles(edges):
    """Strongly connected groups of more than one node."""
    reach = collections.defaultdict(set)
    for a, b in edges:
        reach[a].add(b)

    def reachable(start):
        seen, todo = set(), [start]
        while todo:
            for n in reach.get(todo.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen

    nodes = sorted({n for edge in edges for n in edge})
    closure = {n: reachable(n) for n in nodes}
    groups = {
        tuple(sorted({m for m in closure[n] if n in closure[m]} | {n}))
        for n in nodes
    }
    return sorted(g for g in groups if len(g) > 1)


def verdict(contexts, a, b):
    """What the map says about context `a` naming context `b`."""
    if a == b or contexts[a].get("facade") or contexts[b].get("foundation"):
        return "allowed"
    if contexts[b].get("facade"):
        return "up to facade"
    return "allowed" if b in contexts[a]["uses"] else "against map"


def map_problems(contexts):
    """Why the declared map itself is not a map: unknown names or a cycle."""
    unknown = [f"{a} uses unknown context {b}" for a, c in contexts.items() for b in c["uses"] if b not in contexts]
    if unknown:
        return unknown
    edges = {(a, b) for a, c in contexts.items() for b in c["uses"]}
    return [f"the map has a cycle: {', '.join(g)}" for g in cycles(edges)]


def internal_references(sealed, refs):
    """Each path that reaches inside a sealed module from outside it. A sealed
    module has one entry, itself; `refs` is (naming module, named module)."""
    problems = set()
    for source, target in refs:
        for name in sealed:
            inside = tuple(name.split("/"))
            deeper = len(target) > len(inside) and target[: len(inside)] == inside
            if deeper and source[: len(inside)] != inside:
                problems.add(
                    f"{'/'.join(source)} names {'/'.join(target)}, inside the sealed {name}: use its entry"
                )
    return sorted(problems)


def format_allowed(allowed):
    return "".join(f"{a} -> {b} {n}\n" for (a, b), n in sorted(allowed.items()))


def parse_allowed(text):
    allowed = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            a, _, b, n = line.split()
            allowed[(a, b)] = int(n)
    return allowed


def ratchet(found, allowed):
    """Each way `found` differs from the list it must equal."""
    problems = []
    for a, b in sorted(set(found) | set(allowed)):
        now, was = found.get((a, b), 0), allowed.get((a, b), 0)
        if now > was:
            problems.append(f"new boundary violation: {a} -> {b}, {now} references, {was} allowed")
        elif now < was:
            problems.append(f"{a} -> {b} fell from {was} to {now}: run `make boundaries-update`")
    return problems


def shrink(found, allowed):
    return {edge: min(n, found[edge]) for edge, n in allowed.items() if edge in found}


def rename(allowed, renames):
    """The list after modules were renamed or folded into one another. A pair
    that ends up naming itself is gone; no count is created."""
    moved = collections.Counter()
    for (a, b), n in allowed.items():
        a, b = renames.get(a, a), renames.get(b, b)
        if a != b:
            moved[(a, b)] += n
    return dict(moved)


def violations():
    contexts, owner, edges, _, _, _ = scan()
    return contexts, {
        (a, b): n for (a, b), n in edges.items() if verdict(contexts, owner[a], owner[b]) != "allowed"
    }


def scan():
    contexts = tomllib.loads(MAP.read_text())
    owner = {m: key for key, c in contexts.items() for m in c["modules"]}
    files = {tuple(module_of(f)) or ("lib",): f for f in sorted(SRC.rglob("*.rs"))}
    units = {m: unit_of(m, owner) for m in files}
    unmapped = sorted("/".join(m) for m, u in units.items() if u is None and m not in LAYERS)
    if unmapped:
        sys.exit(f"modules in no context: {', '.join(unmapped)}")
    roots = reexports(files[("lib",)].read_text())
    edges = collections.Counter()
    raw = collections.Counter()
    lines = {}
    refs = set()
    for module, file in files.items():
        text = file.read_text()
        raw["use"] += len(re.findall(r"^\s*(?:pub(?:\(crate\))? )?use crate::", text, re.MULTILINE))
        raw["path"] += len(re.findall(r"\bcrate::", text))
        unit = units[module]
        lines[module] = (len(text.splitlines()), len(strip_tests(text).splitlines()))
        if module == ("lib",) or module in LAYERS:
            continue
        for path in references(text, list(module)):
            target = resolve(path, files, roots)
            if target:
                refs.add((module, target))
            if target and units[target] and units[target] != unit:
                edges[(unit, units[target])] += 1
    sized = collections.defaultdict(lambda: [0, 0, 0])
    for module, (total, code) in lines.items():
        if module in LAYERS:
            continue
        size = sized[units[module]]
        size[0], size[1], size[2] = size[0] + 1, size[1] + total, size[2] + code
    return contexts, owner, edges, raw, sized, refs


def report():
    contexts, owner, edges, raw, size, _ = scan()
    name = {key: c["name"] for key, c in contexts.items()}
    pairs = collections.defaultdict(collections.Counter)
    for (a, b), n in edges.items():
        if owner[a] != owner[b]:
            pairs[(owner[a], owner[b])][f"{a} -> {b}"] += n

    out = [
        "# Import graph of itzma-core",
        "",
        "Generated by `make context-graph` from the code and",
        "[contexts.toml](contexts.toml); do not edit. A text scan: test items are",
        "left out, and a method call on a value whose type is never named is not seen.",
        "",
        f"`use crate::` lines: {raw['use']}. `crate::` paths: {raw['path']} (both with test code).",
        "",
        "## Context to context",
        "",
        "| From | To | References | Verdict |",
        "|---|---|---|---|",
    ]
    order = list(contexts)
    for a, b in sorted(pairs, key=lambda p: (order.index(p[0]), order.index(p[1]))):
        out.append(f"| {name[a]} | {name[b]} | {sum(pairs[(a, b)].values())} | {verdict(contexts, a, b)} |")
    out += ["", "## Against the map, by module", ""]
    for a, b in sorted(pairs, key=lambda p: -sum(pairs[p].values())):
        if verdict(contexts, a, b) == "allowed":
            continue
        detail = ", ".join(f"`{m}` ({n})" for m, n in sorted(pairs[(a, b)].items(), key=lambda x: (-x[1], x[0])))
        out.append(f"- **{name[a]} -> {name[b]}**: {detail}")
    real = {(owner[a], owner[b]) for a, b in edges if owner[a] != owner[b]}
    real = {(a, b) for a, b in real if not contexts[a].get("facade")}
    out += ["", "## Cycles", "", "Between contexts:", ""]
    out += [f"- {', '.join(name[c] for c in g)}" for g in cycles(real)] or ["- none"]
    out += ["", "Between modules of the map:", ""]
    out += [f"- {len(g)} modules: {', '.join(f'`{m}`' for m in g)}" for g in cycles(set(edges))] or ["- none"]
    fan_in = collections.Counter(b for _, b in set(edges))
    fan_out = collections.Counter(a for a, _ in set(edges))
    out += [
        "",
        "## Modules",
        "",
        "An entry covers its submodules unless they are listed themselves. Fan in and fan out count other entries.",
        "",
        "| Module | Context | Files | Lines | Without tests | Used by | Uses |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in sorted(size, key=lambda m: (order.index(owner[m]), -size[m][1])):
        f, total, code = size[m]
        out.append(f"| `{m}` | {name[owner[m]]} | {f} | {total} | {code} | {fan_in[m]} | {fan_out[m]} |")
    return "\n".join(out) + "\n"


def check():
    contexts, found = violations()
    allowed = parse_allowed(ALLOWED.read_text())
    sealed = [m for c in contexts.values() for m in c.get("sealed", [])]
    internal = internal_references(sealed, scan()[5])
    return map_problems(contexts) + internal + ratchet(found, allowed)


def main(args):
    if "--check" in args:
        problems = check()
        print("\n".join(problems) or "boundaries: ok")
        return 1 if problems else 0
    if "--rename" in args:
        renames = dict(a.split("=", 1) for a in args[args.index("--rename") + 1 :])
        owner = {m for c in tomllib.loads(MAP.read_text()).values() for m in c["modules"]}
        if stale := [new for new in renames.values() if new not in owner]:
            sys.exit(f"not in the map: {', '.join(stale)}")
        if kept := [old for old in renames if old in owner]:
            sys.exit(f"still in the map, so not renamed: {', '.join(kept)}")
        ALLOWED.write_text(format_allowed(rename(parse_allowed(ALLOWED.read_text()), renames)))
        return 0
    if "--update" in args:
        _, found = violations()
        kept = shrink(found, parse_allowed(ALLOWED.read_text())) if ALLOWED.exists() else found
        ALLOWED.write_text(format_allowed(kept))
        return 0
    if "--stdout" in args:
        print(report(), end="")
    else:
        REPORT.write_text(report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
