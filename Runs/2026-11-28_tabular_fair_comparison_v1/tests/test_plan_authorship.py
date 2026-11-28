"""outputs/PLAN.md carries the authorship block immediately below its title, in the order and with the fields of README.md."""
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parents[1]
FIELDS = ["Authoring agent/tool:", "Model / reasoning effort:", "Date:", "Source chat/session:", "Contributors and roles:", "Independence:",
          "Attribution evidence:", "Revision history:"]


def test_plan_has_the_authorship_block_immediately_below_the_title():
    lines = (RUN_DIR / "outputs/PLAN.md").read_text().splitlines()
    assert lines[0].startswith("# PLAN") and lines[1] == ""
    for i, f in enumerate(FIELDS):
        assert lines[2 + i].startswith(f), (i, lines[2 + i][:60])
    assert lines[2 + len(FIELDS)] == ""
    assert "370456ee-1698-4ac0-bca7-58d32681e106" in lines[5] and "2026-11-28" in lines[4]
    assert "NOT an independent check" in lines[7] and "not verified" in lines[3]


def test_plan_and_readme_blocks_name_the_same_session_and_model():
    plan = (RUN_DIR / "outputs/PLAN.md").read_text().splitlines()[2:10]
    readme = (RUN_DIR / "README.md").read_text().splitlines()[2:10]
    for field in (0, 1, 2, 3):                               # tool, model / effort, date, session are the same agent and session
        assert plan[field].split(":", 1)[0] == readme[field].split(":", 1)[0]
    assert plan[3] == readme[3] and plan[2] == readme[2]
