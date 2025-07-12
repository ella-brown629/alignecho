from alignecho.benchmark import format_markdown_table


def test_markdown_table_basic():
    rows = [
        {"direction": "a2t", "R@1": 24.3, "R@5": 53.1, "MedR": 5},
        {"direction": "t2a", "R@1": 23.8, "R@5": 52.0, "MedR": 5},
    ]
    md = format_markdown_table(rows)
    lines = md.splitlines()
    assert lines[0].startswith("| direction")
    # header + separator + one row per direction
    assert len(lines) == 4
    assert "a2t" in md and "t2a" in md


def test_markdown_table_empty():
    assert format_markdown_table([]) == "(no results)"
