"""Unit tests for offline evaluation scoring helpers."""

from evals.run_eval import check_keywords_hit, check_refusal, check_retrieval_topk, percentile


def test_check_keywords_hit_ignores_whitespace_and_case():
    assert check_keywords_hit("合同号 HT-2026-088 享有 7x24 驻场", ["ht-2026-088", "7x24"]) is True
    assert check_keywords_hit("仅提供 5 天年假", ["5天"]) is True
    assert check_keywords_hit("仅提供 5 天年假", ["10天"]) is False
    assert check_keywords_hit("任何内容", []) is False


def test_check_retrieval_topk_combines_slices():
    results = [
        {"content": "第一章 年假 5 天"},
        {"content": "第二章 合同 HT-2026-088"},
        {"content": "第三章 7x24 小时驻场"},
    ]
    assert check_retrieval_topk(results, ["HT-2026-088", "7x24"], k=1) is False
    assert check_retrieval_topk(results, ["HT-2026-088", "7x24"], k=3) is True


def test_check_refusal_markers():
    assert check_refusal("当前知识库中未找到相关依据。") is True
    assert check_refusal("食堂中午 12 点开饭。") is False


def test_percentile():
    assert percentile([], 95) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95) == 100.0
