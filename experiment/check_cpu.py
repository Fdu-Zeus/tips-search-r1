"""Offline checks on synthetic tensors. No datasets, Ray, model downloads or optimizer steps."""
import ast
import json
import math
import os
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from tips.credit import assign
from tips.limits import ALPHA, approved
from tips.teacher import freeze, potential, version_for
from tips.rank_metrics import PRE, local, merge
from pin import ROOT, sha


def isolated_grpo():
    # The vendored verl package imports Ray and TensorDict eagerly. Load the exact
    # self-contained function from its AST for this offline check only.
    name = "verl.trainer.ppo.core_algos"
    path = ROOT / "vendor/verl/trainer/ppo/core_algos.py"
    tree = ast.parse(path.read_bytes())
    fn, = (node for node in tree.body if isinstance(node, ast.FunctionDef)
           and node.name == "compute_grpo_outcome_advantage")
    module = ModuleType(name)
    module.torch, module.defaultdict = torch, defaultdict
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), vars(module))
    return patch.dict(sys.modules, {name: module})


class PortableTests(unittest.TestCase):
    def batch(self):
        self.mask = torch.tensor([[1., 1., 0., 0., 1.]] * 5)
        self.reward = torch.zeros_like(self.mask)
        self.reward[:2, -1] = 1.
        self.events = [[dict(action="search", http=True, start=0, end=2, after=4),
                        dict(action="answer", http=False, start=4, end=5, after=5)]
                       for _ in range(5)]
        self.phis = [[-5., float(i - 6)] for i in range(5)]

    def assign(self):
        with isolated_grpo():
            tensors, _ = assign(self.reward, self.mask, ["same"] * 5,
                                self.events, self.phis, ALPHA)
        return tensors

    def test_credit_mask_and_gradient(self):
        self.batch()
        result = self.assign()
        expected = torch.zeros_like(self.mask)
        expected[:, :2] = torch.arange(-2., 3.)[:, None] * ALPHA
        torch.testing.assert_close(result["tips_bonus"], expected)
        scores = self.reward.sum(dim=1)
        outcome = (scores - scores.mean()) / (scores.std() + 1e-6)
        torch.testing.assert_close(result["advantages"], outcome[:, None] * self.mask + expected)
        torch.testing.assert_close(result["token_level_rewards"].sum(1), scores + 5 * ALPHA)
        logits = torch.zeros_like(self.mask, requires_grad=True)
        loss = -(logits.exp() * result["advantages"]).sum() / self.mask.sum()
        loss.backward()
        self.assertEqual(logits.grad[:, 2:4].count_nonzero().item(), 0)
        self.assertGreater(logits.grad[:, :2].abs().sum().item(), 0)

    def test_reject_unmasked_observation(self):
        self.batch()
        self.mask[0, 2] = 1.
        with self.assertRaisesRegex(ValueError, "loss mask"):
            self.assign()

    def test_zero_search_and_single_peer(self):
        self.batch()
        for i in range(1, 5):
            self.mask[i] = torch.tensor([1., 1., 1., 1., 1.])
            self.events[i] = [dict(action="answer", http=False, start=0, end=5, after=5)]
            self.phis[i] = [-5.]
        self.assertEqual(self.assign()["tips_bonus"].count_nonzero().item(), 0)

    def test_alias_probability(self):
        class Uniform(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding.from_pretrained(torch.zeros(4, 4))
                self.lm_head = torch.nn.Identity()

            def model(self, input_ids, use_cache):
                return SimpleNamespace(last_hidden_state=self.table(input_ids))

        teacher = freeze(Uniform())
        value = potential(teacher, [1], [(2, 3), (0,)])
        self.assertAlmostEqual(value, math.log(1/16 + 1/4), places=6)
        self.assertFalse(teacher.training)
        self.assertFalse(any(param.requires_grad for param in teacher.parameters()))

    def test_cross_rank_signal(self):
        rows = [local(608, i, {"actor/" + k: [0.] * 20 for k in PRE}, PRE) for i in range(8)]
        with self.assertRaises(RuntimeError):
            merge(rows, PRE, 608, True)
        rows[7].update(tips_pg_change=.008, tips_changed_tokens_per_micro=1, changed=20,
                       max_change=.004)
        self.assertAlmostEqual(merge(rows, PRE, 608, True)["actor/tips_pg_change"], .001)

    def test_protocol_and_lock(self):
        plan = json.loads((ROOT / "configs/production.json").read_bytes())
        self.assertEqual((plan["prompts"], plan["rollouts"], plan["updates"], plan["alpha"]),
                         (64, 5, 1005, ALPHA))
        self.assertEqual([version_for(i, plan["refresh"]) for i in (1, 200, 201, 600, 601, 1005)],
                         [0, 0, 200, 400, 600, 1000])
        with self.assertRaises(PermissionError):
            approved(ROOT / "runs/portable_test", plan)
        ids = ROOT / "configs/eval480.json"
        self.assertEqual(len(set(json.loads(ids.read_bytes()))), 480)
        self.assertEqual(sha(ids), "bf042d058f27260b4859a9a7d0aab28146cfd7aab9bc6484649161ad43ad2030")


if __name__ == "__main__":
    unittest.main(verbosity=2)
