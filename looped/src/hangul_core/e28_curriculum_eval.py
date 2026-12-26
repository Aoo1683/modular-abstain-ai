"""E28: clean D7-subset pretraining -> affine fine-tuning / rehearsal evaluation."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .affine_induction import affine_split, build_affine_episodes
from .dihedral_induction import dihedral_functions
from .permutation_induction import InContextPermutationCore


def _acc(model, episodes) -> float:
    if not episodes:
        return 0.0
    model.eval()
    ok = 0
    with torch.inference_mode():
        for i in range(0, len(episodes), 512):
            c = episodes[i : i + 512]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            ok += int((model(x).argmax(-1) == y).sum())
    return ok / len(episodes)


def _train(model, episodes, *, steps: int, lr: float, seed: int, rehearsal=None) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(episodes), (128,), generator=gen).tolist()
        batch = [episodes[i] for i in idx]
        if rehearsal is not None and rehearsal[0] > 0:
            k = int(128 * rehearsal[0])
            idx2 = torch.randint(0, len(rehearsal[1]), (k,), generator=gen).tolist()
            batch = batch[: 128 - k] + [rehearsal[1][i] for i in idx2]
        x = torch.tensor([e.tokens for e in batch])
        y = torch.tensor([e.target for e in batch])
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main() -> None:
    torch.set_num_threads(1)
    p = 7
    affine_train_funcs, affine_test_funcs = affine_split(p=p, train_count=37)
    affine_train = build_affine_episodes(affine_train_funcs, p=p)
    affine_test = build_affine_episodes(affine_test_funcs, p=p)
    d7_all = set(dihedral_functions(p))
    d7_train_funcs = [f for f in affine_train_funcs if f in d7_all]
    assert set(d7_train_funcs).isdisjoint(set(affine_test_funcs))
    assert len(d7_train_funcs) == 9
    d7_pretrain = build_affine_episodes(d7_train_funcs, p=p)
    assert len(d7_pretrain) == 2646
    test_in_d7 = [e for e in affine_test if e.permutation in d7_all]
    test_not_d7 = [e for e in affine_test if e.permutation not in d7_all]
    out = {
        "experiment": "hangul_core_e28_curriculum_d7_to_affine",
        "design": (
            "pretrain on the 9 D7 functions that belong to the affine-train split "
            "(no affine-test function is in pretraining); then evaluate zero-shot, "
            "standard affine fine-tune, and affine fine-tune with 50% D7 rehearsal."
        ),
        "d7_train_functions": [list(f) for f in d7_train_funcs],
        "n_affine_train_functions": len(affine_train_funcs),
        "n_affine_test_functions": len(affine_test_funcs),
        "n_affine_test_d7_subset_functions": len({e.permutation for e in test_in_d7}),
        "n_affine_test_non_d7_functions": len({e.permutation for e in test_not_d7}),
        "n_episodes_pretrain": len(d7_pretrain),
        "n_episodes_affine_train": len(affine_train),
        "n_episodes_affine_test": len(affine_test),
        "runs": [],
    }
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(n_states=7, max_pos=5)
        _train(model, d7_pretrain, steps=1500, lr=1e-3, seed=seed)
        pre = model.state_dict()
        row = {"seed": seed, "n_parameters": model.n_parameters}
        row["after_pretrain"] = {
            "affine_test": _acc(model, affine_test),
            "affine_test_d7_subset": _acc(model, test_in_d7),
            "affine_test_non_d7": _acc(model, test_not_d7),
        }
        # Standard fine-tune on affine train (same as exploratory seed0).
        ft = copy.deepcopy(model)
        ft.load_state_dict(pre)
        _train(ft, affine_train, steps=2500, lr=3e-4, seed=seed + 100)
        row["standard_finetune"] = {
            "affine_train": _acc(ft, affine_train),
            "affine_test": _acc(ft, affine_test),
            "affine_test_d7_subset": _acc(ft, test_in_d7),
            "affine_test_non_d7": _acc(ft, test_not_d7),
        }
        # Fine-tune with 50% D7 rehearsal.
        rh = copy.deepcopy(model)
        rh.load_state_dict(pre)
        _train(rh, affine_train, steps=1500, lr=3e-4, seed=seed + 200, rehearsal=(0.5, d7_pretrain))
        row["rehearsal50_finetune"] = {
            "affine_train": _acc(rh, affine_train),
            "affine_test": _acc(rh, affine_test),
            "affine_test_d7_subset": _acc(rh, test_in_d7),
            "affine_test_non_d7": _acc(rh, test_not_d7),
        }
        out["runs"].append(row)
        print("seed", seed, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in row.items() if isinstance(v, dict)}, flush=True)
    for key in ("after_pretrain", "standard_finetune", "rehearsal50_finetune"):
        out[f"mean_{key}_affine_test"] = mean(r[key]["affine_test"] for r in out["runs"])
    out["reference_e26_same_split_seed0_test"] = 0.309525
    path = Path("results/hangul_core/e28_curriculum/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({k: out[k] for k in (
        "mean_after_pretrain_affine_test", "mean_standard_finetune_affine_test",
        "mean_rehearsal50_finetune_affine_test",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
