import pathlib
import tempfile
import unittest

import architecture_docs as docs

MAP = {
    "a": {"name": "A", "uses": ["b"]},
    "b": {"name": "B", "uses": []},
    "infra": {"name": "I", "uses": [], "foundation": True},
    "facade": {"name": "F", "uses": [], "facade": True},
}


def block(body):
    return f"```mermaid\n{body}\n```\n"


class ArchitectureDocsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        links = "[a](contexts/a.md) [b](contexts/b.md) [i](contexts/infra.md)"
        self.write("docs/diagrams/README.md", links)
        self.write("docs/diagrams/contexts/overview.md", block("flowchart BT\n  a --> b"))
        self.write("docs/diagrams/contexts/a.md", block("flowchart LR\n  a[A] --> b[B]"))
        self.write("docs/diagrams/contexts/b.md", block("flowchart LR\n  a[A] --> b[B]"))
        self.write("docs/diagrams/contexts/infra.md", block("stateDiagram-v2\n  x --> y"))

    def write(self, path, text):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def problems(self):
        return " | ".join(docs.diagram_problems(self.root, MAP))

    def test_a_true_set_has_no_problem(self):
        self.assertEqual(self.problems(), "")

    def test_notices_a_missing_file_and_a_drifted_map(self):
        (self.root / "docs/diagrams/contexts/b.md").unlink()
        self.write("docs/diagrams/contexts/overview.md", block("flowchart BT\n  b --> a"))
        self.assertIn("contexts/b.md is missing", self.problems())
        self.assertIn("overview.md draws", self.problems())

    def test_notices_a_missing_arrow_a_broken_link_and_an_unknown_kind(self):
        self.write("docs/diagrams/contexts/a.md", block("pie\n  x") + "[no](gone.md)")
        for text in ("does not draw a --> b", "gone.md", "unknown diagram"):
            self.assertIn(text, self.problems())

    def test_patterns_point_at_things_that_exist(self):
        self.write("src/x.rs", "fn real_test() {}")
        self.write("docs/patterns/p.md", "code: src/x.rs\n\ntest: src/x.rs::real_test\n")
        self.assertEqual(docs.pattern_problems(self.root), [])
        self.write("docs/patterns/q.md", "code: src/none.rs\n\ntest: src/x.rs::other\n")
        self.assertEqual(len(docs.pattern_problems(self.root)), 2)
        self.write("docs/patterns/r.md", "no pointers")
        self.assertEqual(len(docs.pattern_problems(self.root)), 4)


if __name__ == "__main__":
    unittest.main()
