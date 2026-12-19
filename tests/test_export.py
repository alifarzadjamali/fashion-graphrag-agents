from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.export import to_mermaid, write_document


def test_neighbourhood_lists_only_rules_about_the_entity():
    text = to_mermaid(build_graph(), "Colour:navy")
    assert text.startswith("flowchart LR")
    assert 'Colour_navy --x|"R04 clashes_with"| Colour_black' in text
    assert '"R05 complements when evening/smart_casual"' in text
    assert "R06" not in text  # black and white, navy not involved


def test_document_is_written(tmp_path):
    path = tmp_path / "graph.md"
    write_document(build_graph(), "navy", path)
    text = path.read_text(encoding="utf-8")
    assert text.count("```mermaid") == 2
    assert "52 rules" in text
