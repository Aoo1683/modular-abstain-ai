from pathlib import Path

from hangul_core.box_data import load_box_benchmark
from hangul_core.box_task import BoxKnowledgePack
from hangul_core.bracket_data import load_bracket_benchmark
from hangul_core.branch_data import load_branch_benchmark
from hangul_core.cli import main as cli_main
from hangul_core.data import load_color_benchmark
from hangul_core.knowledge import KoreanKnowledgePack
from hangul_core.number_data import load_number_benchmark
from hangul_core.task_registry import (
    TASKS,
    evaluate_system,
    load_task_knowledge,
    system_from_checkpoint,
    task_from_knowledge_path,
)


ROOT = Path(__file__).resolve().parents[1]


def test_registry_detects_all_three_tasks_and_knowledge_classes():
    expected = {
        "color_rewrite": ("knowledge/ko_color_v1.json", KoreanKnowledgePack),
        "box_move": ("knowledge/ko_box_v1.json", BoxKnowledgePack),
        "color_branch": ("knowledge/ko_branch_v1.json", KoreanKnowledgePack),
        "number_mod10": ("knowledge/ko_number_v1.json", KoreanKnowledgePack),
        "bracket_depth": ("knowledge/ko_bracket_v1.json", KoreanKnowledgePack),
    }
    for task, (rel, cls) in expected.items():
        path = ROOT / rel
        assert task_from_knowledge_path(path) == task
        assert isinstance(load_task_knowledge(path), cls)
        assert task in TASKS


def test_registry_rebuilds_checkpoints_for_all_tasks_and_evaluates():
    cases = [
        (
            "color_rewrite", "results/hangul_core/e1_modular/gru_seed0.pt",
            load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval[:4],
        ),
        (
            "box_move", "results/hangul_core/e2_box_modular/gru_seed0.pt",
            load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval[:4],
        ),
        (
            "color_branch", "results/hangul_core/e7_branch/gru_seed0.pt",
            load_branch_benchmark(style="compact").ood_eval[:4],
        ),
        (
            "number_mod10", "results/hangul_core/e9_number/gru_seed0.pt",
            load_number_benchmark(style="compact").ood_eval[:4],
        ),
        (
            "bracket_depth", "results/hangul_core/e12_bracket/gru_seed0.pt",
            load_bracket_benchmark(style="compact").ood_eval[:4],
        ),
    ]
    for task, checkpoint, examples in cases:
        detected, system = system_from_checkpoint(ROOT / checkpoint)
        assert detected == task
        assert system.answer(examples[0].prompt).ok
        result = evaluate_system(system, examples)
        assert result["overall"]["n"] == 4
        assert result["overall"]["verified_rate"] == 1.0


def test_cli_dispatches_branch_checkpoint(capsys):
    example = load_branch_benchmark(style="compact").ood_eval[0]
    rc = cli_main([
        "--checkpoint", str(ROOT / "results/hangul_core/e7_branch/gru_seed0.pt"),
        "--prompt", example.prompt, "--device", "cpu",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "생각:" in captured.out and "검증: 통과" in captured.out
