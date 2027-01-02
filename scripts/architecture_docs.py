#!/usr/bin/env python3
"""Checks that the diagrams and patterns say what is there.

    python3 scripts/architecture_docs.py diagrams
    python3 scripts/architecture_docs.py patterns
"""

import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
KINDS = re.compile(r"^(flowchart|sequenceDiagram|erDiagram|stateDiagram-v2|classDiagram|journey)\b")
LINKED = ("diagrams", "patterns", "architecture")


def blocks(text):
    return re.findall(r"```mermaid\n(.*?)```", text, re.DOTALL)


def links(file):
    """The files a document links to, addresses and anchors aside."""
    return [
        (target, file.parent / target)
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", file.read_text())
        if not re.match(r"[a-z]+:", target)
    ]


def map_of_contexts(contexts):
    return {k: c for k, c in contexts.items() if not c.get("foundation") and not c.get("facade")}


def diagram_problems(root, contexts):
    docs = root / "docs"
    folder = docs / "diagrams/contexts"
    mapped = map_of_contexts(contexts)
    problems = []
    for key, context in contexts.items():
        if context.get("facade"):
            continue
        file = folder / f"{key}.md"
        if not file.exists() or not blocks(file.read_text()):
            problems.append(f"contexts/{key}.md is missing or has no diagram")
            continue
        for use in mapped.get(key, {}).get("uses", []):
            if not re.search(rf"\b{key}(\[[^\]\n]*\])?\s*-->\s*{use}\b", file.read_text()):
                problems.append(f"contexts/{key}.md does not draw {key} --> {use}")
    overview = folder / "overview.md"
    drawn = set(re.findall(r"^\s*(\w+) --> (\w+)\s*$", (blocks(overview.read_text()) or [""])[0], re.MULTILINE))
    declared = {(a, b) for a, c in mapped.items() for b in c["uses"]}
    if drawn != declared:
        problems.append(f"contexts/overview.md draws other arrows than the map: {sorted(drawn ^ declared)}")
    indexed = set()
    for file in sorted((docs / "diagrams").rglob("*.md")):
        for block in blocks(file.read_text()):
            if not KINDS.match(block.strip()):
                problems.append(f"{file.relative_to(root)}: unknown diagram kind")
        if file.name == "README.md":
            indexed |= {target.resolve() for _, target in links(file)}
    for file in sorted((docs / "diagrams").rglob("*.md")):
        if file.name not in ("README.md", "overview.md") and file.resolve() not in indexed:
            problems.append(f"{file.relative_to(root)} is in no index")
    for part in LINKED:
        for file in sorted((docs / part).rglob("*.md")):
            for target, path in links(file):
                if not path.exists():
                    problems.append(f"{file.relative_to(root)} links to missing {target}")
    return problems


def pattern_problems(root):
    """Each `code:` and `test:` line of a pattern that points at nothing."""
    problems = []
    for file in sorted((root / "docs/patterns").glob("*.md")):
        if file.name == "README.md":
            continue
        text = file.read_text()
        for key in ("code", "test"):
            found = re.findall(rf"^{key}: (\S+)$", text, re.MULTILINE)
            if not found:
                problems.append(f"{file.name} has no {key}: line")
            for pointer in found:
                path, _, name = pointer.partition("::")
                target = root / path
                if not target.exists() or (name and not re.search(rf"\bfn {name}\b|\bdef {name}\b", target.read_text())):
                    problems.append(f"{file.name}: {key}: {pointer} does not exist")
    return problems


def main(args):
    if args == ["patterns"]:
        problems = pattern_problems(ROOT)
    elif args == ["diagrams"]:
        contexts = tomllib.loads((ROOT / "docs/architecture/contexts.toml").read_text())
        problems = diagram_problems(ROOT, contexts)
    else:
        sys.exit(__doc__)
    print("\n".join(problems) or f"{args[0]}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
