import unittest
from pathlib import Path

from app import _readme_workflow_guide_items, _read_packaged_text_file, app
from services import knowledge_base
from services.paths import resource_path


class KnowledgeBaseTests(unittest.TestCase):
    def articles(self):
        return knowledge_base.build_articles(
            _readme_workflow_guide_items(), _read_packaged_text_file, resource_path
        )

    def test_all_sources_and_links_are_available(self):
        articles = self.articles()
        ids = {item["id"] for item in articles}
        self.assertEqual(len(ids), len(articles))
        self.assertFalse([item["id"] for item in articles if item["missing"]])
        self.assertEqual(
            {item["id"] for item in articles if item["category"] == "Tool Reference"},
            set(knowledge_base.TOOL_INFO),
        )
        for item in articles:
            self.assertTrue(set(item["related"]) <= ids, item["id"])

    def test_section_extraction_preserves_fences(self):
        sample = "# Title\n## A\n~~~text\n## inside fence\n~~~\n### Child\nwords\n## B\nhidden"
        section = knowledge_base.extract_section(sample, "A")
        self.assertIn("## inside fence", section)
        self.assertIn("### Child", section)
        self.assertNotIn("hidden", section)
        self.assertEqual(knowledge_base.markdown_blocks(section)[0]["kind"], "code")

    def test_source_changes_and_missing_sections(self):
        source = "## Your first BatchBench dataset\n1. Fresh guidance\n"
        articles = knowledge_base.build_articles([], lambda path: source, Path)
        first = next(a for a in articles if a["id"] == "first-dataset")
        missing = next(a for a in articles if a["id"] == "folder-roles")
        self.assertEqual(first["blocks"][0]["items"], ["Fresh guidance"])
        self.assertTrue(missing["missing"])

    def test_rendered_reader_and_legacy_tab(self):
        response = app.test_client().get("/?tab=guide&article=merge")
        self.assertEqual(response.status_code, 200)
        for text in (b"Knowledge Base", b"kb-home-search", b"kb-context-help",
                     b'data-kb-id="health"', b'data-kb-id="home"',
                     b'data-kb-tool="merge"', b"Bulk Tag CRUD"):
            self.assertIn(text, response.data)


if __name__ == "__main__":
    unittest.main()
