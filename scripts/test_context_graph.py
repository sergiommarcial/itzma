import unittest

import context_graph as graph


class ContextGraphTest(unittest.TestCase):
    def test_reads_groups_and_super_paths(self):
        text = "use crate::{a::{b, C}, d};\nfn f() { super::e::g(); }"
        self.assertEqual(
            graph.references(text, ["x", "y"]),
            [["a", "b"], ["a", "C"], ["d"], ["x", "e", "g"]],
        )

    def test_ignores_comments_strings_and_test_items(self):
        text = """
        // crate::comment
        const S: &str = "crate::string { ";
        #[cfg(test)]
        use crate::one_test_use;
        #[cfg(test)]
        mod tests { use crate::inside; fn f() {} }
        use crate::kept;
        """
        self.assertEqual(graph.references(text, ["x"]), [["kept"]])

    def test_resolves_root_reexports_and_nested_modules(self):
        modules = {("a",), ("a", "b")}
        roots = graph.reexports("pub use a::{Thing, b::Other};")
        self.assertEqual(graph.resolve(["a", "b", "f"], modules, roots), ("a", "b"))
        self.assertEqual(graph.resolve(["Thing"], modules, roots), ("a",))
        self.assertIsNone(graph.resolve(["unknown"], modules, roots))

    def test_follows_a_module_reexported_at_the_root_and_names_under_it(self):
        lib = "pub use d::{log, book};\npub(crate) use d::codec;\npub use log::Entry;"
        roots = graph.reexports(lib)
        modules = {("d",), ("d", "log"), ("d", "book"), ("d", "codec")}
        self.assertEqual(graph.resolve(["log", "append"], modules, roots), ("d", "log"))
        self.assertEqual(graph.resolve(["codec", "encode"], modules, roots), ("d", "codec"))
        self.assertEqual(graph.resolve(["Entry"], modules, roots), ("d", "log"))

    def test_an_alias_into_a_layer_directory_keeps_the_nested_module(self):
        lib = "pub(crate) use domain::dense;\npub use domain::durability::{wal};\npub use dense::Kind;"
        roots = graph.reexports(lib)
        modules = {("domain",), ("domain", "dense"), ("domain", "durability"), ("domain", "durability", "wal")}
        self.assertEqual(graph.resolve(["dense", "run"], modules, roots), ("domain", "dense"))
        self.assertEqual(graph.resolve(["wal", "append"], modules, roots), ("domain", "durability", "wal"))
        self.assertEqual(graph.resolve(["Kind"], modules, roots), ("domain", "dense"))

    def test_longest_map_entry_owns_a_module(self):
        units = {"index", "index/sq8"}
        self.assertEqual(graph.unit_of(("index", "sq8"), units), "index/sq8")
        self.assertEqual(graph.unit_of(("index", "hnsw"), units), "index")
        self.assertIsNone(graph.unit_of(("other",), units))

    def test_finds_cycles(self):
        edges = {("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")}
        self.assertEqual(graph.cycles(edges), [("a", "b", "c")])

    def test_ratchet_refuses_new_grown_and_stale_entries(self):
        allowed = {("a", "b"): 2, ("a", "c"): 1, ("d", "e"): 1}
        found = {("a", "b"): 3, ("a", "c"): 1, ("x", "y"): 1}
        problems = graph.ratchet(found, allowed)
        self.assertEqual(len(problems), 3)
        self.assertIn("x -> y", " ".join(problems))
        self.assertIn("d -> e", " ".join(problems))
        self.assertEqual(graph.ratchet(allowed, allowed), [])

    def test_allowlist_round_trips(self):
        allowed = {("retrieval/get", "segment"): 3, ("a", "b"): 1}
        self.assertEqual(graph.parse_allowed(graph.format_allowed(allowed)), allowed)

    def test_shrinking_never_adds_or_raises(self):
        allowed = {("a", "b"): 2, ("d", "e"): 1}
        found = {("a", "b"): 5, ("x", "y"): 1}
        self.assertEqual(graph.shrink(found, allowed), {("a", "b"): 2})

    def test_finds_a_map_that_is_not_acyclic(self):
        contexts = {"a": {"uses": ["b"]}, "b": {"uses": ["a"]}}
        self.assertTrue(graph.map_problems(contexts))
        self.assertTrue(graph.map_problems({"a": {"uses": ["nope"]}}))
        self.assertEqual(graph.map_problems({"a": {"uses": []}}), [])

    def test_a_path_into_a_sealed_module_is_refused_from_outside_only(self):
        refs = [
            (("gc",), ("sparse", "index")),
            (("namespace",), ("sparse",)),
            (("sparse", "query"), ("sparse", "index")),
            (("sparse",), ("sparse", "indexer")),
            (("gc",), ("segment", "ranged")),
        ]
        self.assertEqual(
            graph.internal_references(["sparse"], refs),
            ["gc names sparse/index, inside the sealed sparse: use its entry"],
        )

    def test_renaming_a_module_moves_its_debt_and_adds_none(self):
        allowed = {
            ("sparse_query", "query"): 2,
            ("sparse_query", "sparse_index"): 3,
            ("gc", "sparse_index"): 1,
            ("gc", "sparse"): 1,
        }
        renames = {"sparse_query": "sparse", "sparse_index": "sparse"}
        moved = graph.rename(allowed, renames)
        self.assertEqual(moved, {("sparse", "query"): 2, ("gc", "sparse"): 2})


if __name__ == "__main__":
    unittest.main()
