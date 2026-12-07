"""experiments/check_test_range_fresh.py on synthetic repositories: what counts against a candidate test range."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import check_test_range_fresh as fresh  # noqa: E402

FIRST, LAST = 1300, 3299


def repo(tmp_path: Path) -> Path:
    (tmp_path / "runs").mkdir()
    (tmp_path / "preregistrations").mkdir()
    (tmp_path / "pending").mkdir()
    (tmp_path / "seeds.yaml").write_text("dev:  [0, 99]\nval:  [100, 199]\ntest: [1000, 1299]\n", encoding="utf-8")
    (tmp_path / "runs" / "ledger.txt").write_text("2026-11-30T10:19:46|test|old-test\n2026-12-01T00:00:00|dev|\n", encoding="utf-8")
    (tmp_path / "preregistrations" / "old-test.yaml").write_text("seeds: 1000 1001 1002\n", encoding="utf-8")
    return tmp_path


def put(root: Path, relative: str, obj) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")


def test_an_untouched_range_is_fresh(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/train/a.json", {"tier": "test", "args": {"seeds": [1000, 1009], "episodes": 10}, "evaluation_episode_seeds": [11000, 11009]})
    result = fresh.check(root, FIRST, LAST, [])
    assert result["fresh"] and not result["json_hits"]


def test_a_training_seed_or_an_evaluation_episode_seed_in_the_range_counts(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/train/a.json", {"args": {"seeds": [5, 1400]}})
    put(root, "runs/train/b.json", {"evaluation_episode_seeds": [11299, 11300]})
    result = fresh.check(root, FIRST, LAST, [])
    kinds = {(h["file"], h["kind"]) for h in result["json_hits"]}
    assert ("runs/train/a.json", "training seed") in kinds
    assert ("runs/train/b.json", "evaluation episode seed") in kinds
    assert not result["fresh"]


def test_fields_that_count_seeds_are_not_seeds(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/dev_protocol/s.json", {"cells": [{"seeds_at_observed": 1500, "crossed_seeds_at_m": 2000, "n_seeds": 1400}]})
    assert fresh.check(root, FIRST, LAST, [])["fresh"]


def test_episode_windows_and_tier_starts_count(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/phase/x.json", {"args": {"tier": "test", "first_episode": 1250, "episodes": 100}})
    put(root, "runs/train/y.json", {"args": {"tier": "test", "episodes": 400}})  # indices 1000-1399 from the tier's start
    result = fresh.check(root, FIRST, LAST, [])
    keys = {(h["file"], h["key"]) for h in result["json_hits"]}
    assert ("runs/phase/x.json", "first_episode+episodes") in keys
    assert ("runs/train/y.json", "tier+episodes") in keys
    put(root, "runs/phase/x.json", {"args": {"tier": "test", "first_episode": 1100, "episodes": 200}})
    put(root, "runs/train/y.json", {"args": {"tier": "test", "episodes": 300}})
    assert fresh.check(root, FIRST, LAST, [])["fresh"]


def test_blinded_paths_and_own_printouts_are_not_opened(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/claim_a/t.json", "not json, and 1400 outside strings")
    put(root, "runs/test_prep/fresh_range_1300_3299_x.json", {"candidate": {"training_seeds": [1300, 3299]}})
    result = fresh.check(root, FIRST, LAST, [])
    assert result["fresh"] and result["blind_paths_not_opened"] == 1 and not result["unreadable_json"]


def test_an_unparsed_file_counts_only_for_numbers_outside_strings(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/sampling/cut.json", '{"written": "2026-12-07", "sha": "ab2071cd", "seeds": [1, 2')
    result = fresh.check(root, FIRST, LAST, [])
    assert result["fresh"] and result["unreadable_json"][0]["integers_in_range"] == 0
    put(root, "runs/sampling/cut.json", '{"written": "2026-12-07", "seeds": [1500, 2')
    assert not fresh.check(root, FIRST, LAST, [])["fresh"]


def test_declarations_and_ledger_slugs(tmp_path):
    root = repo(tmp_path)
    (root / "pending" / "draft.yaml").write_text("seeds: 1400 1401\n", encoding="utf-8")
    result = fresh.check(root, FIRST, LAST, [])
    assert not result["fresh"] and result["declarations"][0]["file"] == "pending/draft.yaml"
    assert fresh.check(root, FIRST, LAST, ["pending/draft.yaml"])["fresh"]
    (root / "preregistrations" / "old-test.yaml").write_text("seeds: 1300 1301\n", encoding="utf-8")
    result = fresh.check(root, FIRST, LAST, [])
    assert result["ledger_hits"] == [{"slug": "old-test", "problem": "its seeds line meets the range"}]


def test_a_range_overlapping_another_tier_is_not_fresh(tmp_path):
    root = repo(tmp_path)
    result = fresh.check(root, 150, 3299, [])
    assert result["overlaps_other_tiers"] == ["val"] and not result["fresh"]


def test_a_start_inside_the_candidate_is_the_change_under_check(tmp_path):
    root = repo(tmp_path)
    (root / "seeds.yaml").write_text("dev:  [0, 99]\nval:  [100, 199]\ntest: [1300, 3299]\n", encoding="utf-8")
    put(root, "runs/train/old.json", {"args": {"tier": "test", "episodes": 10}})  # a spent test run, the reports' layout
    assert fresh.check(root, FIRST, LAST, [])["fresh"]
    put(root, "runs/train/old.json", {"args": {"tier": "test", "episodes": 10}})
    (root / "seeds.yaml").write_text("dev:  [0, 99]\nval:  [100, 199]\ntest: [1295, 3299]\n", encoding="utf-8")
    assert not fresh.check(root, FIRST, LAST, [])["fresh"]  # a start outside the candidate still implies indices


def test_two_integers_under_a_seed_key_are_also_read_as_a_range(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/x/a.json", {"seed_range": [1000, 1500]})
    assert not fresh.check(root, FIRST, LAST, [])["fresh"]
    put(root, "runs/x/a.json", {"seed_range": [1000, 1200]})
    assert fresh.check(root, FIRST, LAST, [])["fresh"]


def test_a_window_is_checked_apart_from_its_seed_block(tmp_path):
    root = repo(tmp_path)
    put(root, "runs/train/first_test.json", {"args": {"seeds": list(range(1700, 1710)), "tier": "test", "first_episode": 1300, "episodes": 20}})
    (root / "preregistrations" / "first-test.yaml").write_text("seeds: 1700 1701\nfirst_episode: 1300\nepisodes: 20\n", encoding="utf-8")
    assert fresh.check(root, 1710, 1749, [], 1320, 1359)["fresh"]  # the next test's own block and window
    assert not fresh.check(root, 1705, 1749, [], 1320, 1359)["fresh"]  # its block meets the first test's seeds
    result = fresh.check(root, 1710, 1749, [], 1310, 1359)  # its window meets the first test's episodes 1300-1319
    assert not result["fresh"] and any(h["key"] == "first_episode+episodes" for h in result["json_hits"])
    assert [d["line"] for d in result["declarations"]] == ["first_episode: 1300"]  # read with its episodes line


def test_a_declared_first_episode_spans_its_declared_episodes(tmp_path):
    root = repo(tmp_path)
    (root / "preregistrations" / "frozen.yaml").write_text("seeds: 1700 1701\nfirst_episode: 1300\nepisodes: 20\n", encoding="utf-8")
    assert not fresh.check(root, 1710, 1749, [], 1310, 1359)["fresh"]  # 1300-1319 meets the window
    assert fresh.check(root, 1710, 1749, [], 1320, 1359)["fresh"]


def test_a_declared_first_episode_without_a_readable_span_fails_closed(tmp_path):
    root = repo(tmp_path)
    (root / "preregistrations" / "frozen.yaml").write_text("first_episode: 1300\n", encoding="utf-8")
    assert not fresh.check(root, 1710, 1749, [], 1320, 1359)["fresh"]
    (root / "preregistrations" / "frozen.yaml").write_text("first_episode: 1300\n  episodes: 20  # per policy\n", encoding="utf-8")
    assert fresh.check(root, 1710, 1749, [], 1320, 1359)["fresh"]
