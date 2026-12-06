from src.config import load_config
from src.reporting.data_card import generate_reports


def test_report_outputs_follow_configured_paths_and_are_deterministic(tmp_path):
    cfg = load_config("configs/params.sample.yaml")
    cfg["reporting"] = {
        "data_card": str(tmp_path / "card.md"),
        "stats": str(tmp_path / "stats.json"),
        "quality_html": str(tmp_path / "quality.html"),
    }
    fixed_time = "déterministe"

    generate_reports(cfg, {}, "success", generated_at=fixed_time)
    first_card = (tmp_path / "card.md").read_bytes()
    first_stats = (tmp_path / "stats.json").read_bytes()
    generate_reports(cfg, {}, "success", generated_at=fixed_time)

    assert (tmp_path / "card.md").read_bytes() == first_card
    assert (tmp_path / "stats.json").read_bytes() == first_stats
    assert (tmp_path / "quality.html").is_file()
    assert fixed_time.encode() in first_card
