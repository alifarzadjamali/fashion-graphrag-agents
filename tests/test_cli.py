import sys

from src import main as cli


def test_cli_answers_with_the_template_stylist(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fashion-assistant",
            "--no-image",
            "--embedder", "hashing",
            "--memory", str(tmp_path / "prefs.sqlite"),
            "--request", "Navy blazer with chinos for a smart casual lunch",
            "--show-trace",
        ],
    )
    cli.main()
    output = capsys.readouterr().out
    assert "[R34]" in output
    assert "Trace" in output and "supervisor: next=finish" in output


def test_cli_defaults():
    sys_argv = sys.argv
    try:
        sys.argv = ["fashion-assistant"]
        args = cli.parse_args()
    finally:
        sys.argv = sys_argv
    assert args.stylist == "template"
    assert args.graph_tool == "mcp"
