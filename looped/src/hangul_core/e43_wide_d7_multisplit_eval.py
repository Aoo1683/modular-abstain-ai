"""E43: replicate the wide 2-layer D7 core on the remaining E30 splits."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn.functional as F

from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .permutation_induction import InContextPermutationCore


CONFIG = dict(n_states=7, max_pos=5, d_model=128, n_heads=8, d_ff=256, n_layers=2)


def _acc(model, episodes) -> float:
    model.eval()
    ok = 0
    with torch.inference_mode():
        for i in range(0, len(episodes), 512):
            c = episodes[i : i + 512]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            ok += int((model(x).argmax(-1) == y).sum())
    return ok / len(episodes)


def main() -> None:
    torch.set_num_threads(1)
    base_path = Path("results/hangul_core/e30_d7_multisplit/summary.json")
    e30 = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else None
    e42_path = Path("results/hangul_core/e42_wide_d7/summary.json")
    e42 = json.loads(e42_path.read_text(encoding="utf-8"))
    out_dir = Path("results/hangul_core/e43_wide_d7_multisplit")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "experiment": "hangul_core_e43_wide_d7_multisplit",
        "config": CONFIG,
        "by_split": {},
        "base_e30_reference": {},
        "note": "split 20261226 is E42 (reused); splits 20261227/20261228 are new E43 runs at 1500 steps",
    }
    # Reuse E42 split 20261226.
    e42_accs = [r["test_accuracy"] for r in e42["runs"]]
    out["by_split"]["20261226"] = {
        "source": "E42 wide", "individual": e42_accs,
        "mean": mean(e42_accs), "std": pstdev(e42_accs),
    }
    if e30:
        for r in e30["runs"]:
            key = str(r["split_seed"])
            out["base_e30_reference"][key] = {
                "individual": [s["test_accuracy"] for s in r["seeds"]],
                "mean": r["mean_test_accuracy"],
            }
    for split_seed in (20261227, 20261228):
        train_funcs, test_funcs = dihedral_split(p=7, train_count=10, seed=split_seed)
        train = build_dihedral_episodes(train_funcs, p=7)
        test = build_dihedral_episodes(test_funcs, p=7)
        accs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            random.seed(seed)
            model = InContextPermutationCore(**CONFIG)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            gen = torch.Generator().manual_seed(seed)
            for _ in range(1500):
                idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
                c = [train[i] for i in idx]
                bx = torch.tensor([e.tokens for e in c])
                by = torch.tensor([e.target for e in c])
                loss = F.cross_entropy(model(bx), by)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.save(out_dir / f"split{split_seed}_seed{seed}.pt")
            acc = _acc(model, test)
            accs.append(acc)
            print("split", split_seed, "seed", seed, round(acc, 4), flush=True)
        out["by_split"][str(split_seed)] = {
            "source": "E43 wide", "individual": accs,
            "mean": mean(accs), "std": pstdev(accs),
        }
    for key in ("20261226", "20261227", "20261228"):
        if key in out["base_e30_reference"] and key in out["by_split"]:
            out["by_split"][key]["base_mean"] = out["base_e30_reference"][key]["mean"]
            out["by_split"][key]["delta_pp"] = (
                out["by_split"][key]["mean"] - out["base_e30_reference"][key]["mean"]
            ) * 100
    all_accs = [a for v in out["by_split"].values() for a in v["individual"]]
    out["aggregate"] = {
        "n_runs": len(all_accs),
        "mean_wide_accuracy": mean(all_accs),
        "std_wide_accuracy": pstdev(all_accs),
        "mean_base_1500_accuracy": 0.696428570482466,
        "per_split_mean": {k: v["mean"] for k, v in out["by_split"].items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out_dir / "summary.json")
    print(json.dumps(out["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
