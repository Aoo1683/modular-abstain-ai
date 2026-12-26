"""E22: train a tiny Transformer to induce unseen permutations in context."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .permutation_induction import (
    InContextPermutationCore,
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def _accuracy(model, episodes, *, seen: bool | None = None) -> float:
    if seen is not None:
        episodes = [e for e in episodes if e.query_seen == seen]
    if not episodes:
        return 0.0
    model.eval()
    ok = 0
    with torch.inference_mode():
        for start in range(0, len(episodes), 256):
            chunk = episodes[start : start + 256]
            tokens = torch.tensor([e.tokens for e in chunk], dtype=torch.long)
            target = torch.tensor([e.target for e in chunk], dtype=torch.long)
            ok += int((model(tokens).argmax(dim=-1) == target).sum())
    return ok / len(episodes)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--n-states", type=int, default=4)
    p.add_argument("--train-count", type=int, default=16)
    p.add_argument("--max-pos", type=int, default=0)
    p.add_argument("--orders-per-pair", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e22_permutation_induction"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n_states = int(args.n_states)
    max_pos = int(args.max_pos) if args.max_pos else 2 * (n_states - 1) + 1
    train_perms, test_perms = permutation_split(n_states=n_states, train_count=args.train_count)
    if args.orders_per_pair > 0:
        train_episodes = build_sampled_permutation_episodes(
            train_perms, n_states=n_states,
            orders_per_pair=args.orders_per_pair, seed=101,
        )
        test_episodes = build_sampled_permutation_episodes(
            test_perms, n_states=n_states,
            orders_per_pair=args.orders_per_pair, seed=202,
        )
        per_perm = n_states * n_states * args.orders_per_pair
    else:
        train_episodes = build_permutation_episodes(train_perms, n_states=n_states)
        test_episodes = build_permutation_episodes(test_perms, n_states=n_states)
        per_perm = n_states * n_states * math.factorial(n_states - 1)
    train_tokens = {e.tokens for e in train_episodes}
    test_tokens = {e.tokens for e in test_episodes}
    assert train_tokens.isdisjoint(test_tokens)
    assert len(train_episodes) == len(train_perms) * per_perm
    assert len(test_episodes) == len(test_perms) * per_perm

    seeds = {}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(n_states=n_states, max_pos=max_pos)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        gen = torch.Generator().manual_seed(seed)
        first_zero = None
        history = []
        for step in range(args.steps):
            indices = torch.randint(0, len(train_episodes), (args.batch_size,), generator=gen).tolist()
            batch = [train_episodes[i] for i in indices]
            tokens = torch.tensor([e.tokens for e in batch], dtype=torch.long)
            target = torch.tensor([e.target for e in batch], dtype=torch.long)
            loss = F.cross_entropy(model(tokens), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if first_zero is None and float(loss.detach()) < 1e-4:
                first_zero = step + 1
            if (step + 1) % 200 == 0:
                history.append({
                    "step": step + 1, "loss": float(loss.detach()),
                    "test_accuracy": _accuracy(model, test_episodes),
                })
        path = args.out_dir / f"seed{seed}.pt"
        model.save(path, config={
            "n_parameters": model.n_parameters, "train_count": len(train_perms),
            "test_count": len(test_perms), "episodes_train": len(train_episodes),
            "episodes_test": len(test_episodes),
        })
        row = {
            "seed": seed,
            "n_parameters": model.n_parameters,
            "train_accuracy": _accuracy(model, train_episodes),
            "test_accuracy": _accuracy(model, test_episodes),
            "test_unseen_query_accuracy": _accuracy(model, test_episodes, seen=False),
            "test_seen_query_accuracy": _accuracy(model, test_episodes, seen=True),
            "first_loss_below_1e-4_step": first_zero,
            "history": history,
        }
        # Per held-out permutation accuracy.
        per_perm = defaultdict(list)
        for e in test_episodes:
            per_perm[e.permutation].append(e)
        model.eval()
        with torch.inference_mode():
            perm_acc = {}
            for perm, eps in per_perm.items():
                tokens = torch.tensor([e.tokens for e in eps])
                target = torch.tensor([e.target for e in eps])
                perm_acc[str(perm)] = float((model(tokens).argmax(-1) == target).float().mean())
        row["heldout_permutation_accuracy"] = perm_acc
        seeds[str(seed)] = row
        print("seed", seed, "params", model.n_parameters,
              "train", row["train_accuracy"], "test", row["test_accuracy"],
              "unseenq", row["test_unseen_query_accuracy"], "seenq", row["test_seen_query_accuracy"],
              "firstzero", first_zero, flush=True)

    summary = {
        "experiment": (
            "hangul_core_e22_unseen_permutation_in_context_induction"
            if n_states == 4 else (
                "hangul_core_e23_n5_permutation_induction"
                if n_states == 5 else "hangul_core_e25_n6_permutation_induction"
            )
        ),
        "split": {
            "n_states": n_states, "train_permutations": [list(p) for p in train_perms],
            "test_permutations": [list(p) for p in test_perms],
            "train_episodes": len(train_episodes), "test_episodes": len(test_episodes),
            "max_pos": max_pos,
            "query_seen_fraction_test": sum(e.query_seen for e in test_episodes) / len(test_episodes),
        },
        "task": (
            f"each episode gives {n_states - 1} state→state demonstration pairs and a query state; "
            "target is the unknown permutation's output on the query.  Test uses "
            f"{len(test_perms)} permutations "
            "never present during training; for the unseen-query subset the answer requires "
            "bijection/elimination from the demonstrated mappings."
        ),
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "seeds": seeds,
        "chance_accuracy": 1.0 / n_states,
    }
    path = args.out_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("aggregate", {
        "train": mean(v["train_accuracy"] for v in seeds.values()),
        "test": mean(v["test_accuracy"] for v in seeds.values()),
        "unseenq": mean(v["test_unseen_query_accuracy"] for v in seeds.values()),
        "seenq": mean(v["test_seen_query_accuracy"] for v in seeds.values()),
    })


if __name__ == "__main__":
    main()
