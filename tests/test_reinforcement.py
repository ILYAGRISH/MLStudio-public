import importlib.util
import unittest

if not importlib.util.find_spec("fastapi"):
    raise unittest.SkipTest("requires the application environment")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import reinforcement as rl


def make_client():
    app = FastAPI()
    app.include_router(rl.router)
    return TestClient(app)


class BanditSimulation(unittest.TestCase):
    def test_contract_and_reproducibility(self):
        report = rl.bandits()
        self.assertEqual(set(report), {"means", "strategies", "steps", "runs"})
        self.assertEqual(report["means"], [0.2, 0.4, 0.6, 0.75])
        self.assertEqual((report["steps"], report["runs"]), (250, 80))
        self.assertEqual([s["id"] for s in report["strategies"]], ["random", "greedy", "epsilon", "softmax"])
        for strategy in report["strategies"]:
            self.assertEqual(set(strategy), {"id", "title", "rewards", "regret", "choices"})
            self.assertTrue(strategy["title"])
            self.assertEqual(len(strategy["rewards"]), 250)
            self.assertEqual(len(strategy["regret"]), 250)
            self.assertEqual(len(strategy["choices"]), 4)
            self.assertEqual(sum(strategy["choices"]), 250 * 80)
            self.assertTrue(all(count >= 0 for count in strategy["choices"]))
            for earlier, later in zip(strategy["rewards"], strategy["rewards"][1:]):
                self.assertLessEqual(earlier, later)
            for earlier, later in zip(strategy["regret"], strategy["regret"][1:]):
                self.assertLessEqual(earlier, later)
            self.assertGreaterEqual(strategy["regret"][0], 0.0)
        # Pure function: identical inputs reproduce identical output; seed matters.
        self.assertEqual(rl.bandits(), report)
        self.assertEqual(rl.bandits(rl.BanditRequest()), report)
        self.assertNotEqual(rl.bandits(seed=43), report)

    def test_pseudo_regret_matches_choices_and_true_means(self):
        report = rl.bandits(steps=400, runs=60, seed=7)
        means = report["means"]
        for strategy in report["strategies"]:
            expected = 400 * max(means) - sum(m * c for m, c in zip(means, strategy["choices"])) / 60
            self.assertAlmostEqual(strategy["regret"][-1], expected, places=5)
            # Cumulative reward can never exceed one reward per step per run on average.
            self.assertLessEqual(strategy["rewards"][-1], 400.0)

    def test_policy_parameters_change_behaviour(self):
        fixed = dict(steps=400, runs=60, seed=11)
        reports = {name: rl.bandits(**fixed, **kwargs) for name, kwargs in {
            "default": {},
            "eps0": {"epsilon": 0.0},
            "eps50": {"epsilon": 0.5},
            "eps100": {"epsilon": 1.0},
            "cold": {"temperature": 0.01},
            "hot": {"temperature": 10.0},
        }.items()}
        final = {
            name: {s["id"]: s for s in report["strategies"]}
            for name, report in reports.items()
        }
        # With a clear best arm, greedy beats random and exploring policies beat plain greedy.
        self.assertLess(final["default"]["greedy"]["regret"][-1], final["default"]["random"]["regret"][-1])
        self.assertLess(final["default"]["epsilon"]["regret"][-1], final["default"]["greedy"]["regret"][-1])
        self.assertLess(final["default"]["softmax"]["regret"][-1], final["default"]["random"]["regret"][-1])
        # Pure exploitation (epsilon = 0) still beats uniform random pulling (epsilon = 1),
        # and the default exploration rate improves on pure exploitation.
        self.assertGreater(final["eps0"]["epsilon"]["regret"][-1], final["default"]["epsilon"]["regret"][-1])
        self.assertGreater(final["eps100"]["epsilon"]["regret"][-1], final["eps0"]["epsilon"]["regret"][-1])
        # epsilon = 1 is a uniform random policy: pulls stay near 25% per arm.
        for count in final["eps100"]["epsilon"]["choices"]:
            self.assertAlmostEqual(count / (400 * 60), 0.25, delta=0.05)
        # Hot softmax is nearly uniform; cold softmax concentrates on the best arm.
        for count in final["hot"]["softmax"]["choices"]:
            self.assertAlmostEqual(count / (400 * 60), 0.25, delta=0.05)
        self.assertGreater(final["cold"]["softmax"]["choices"][3], final["hot"]["softmax"]["choices"][3])
        self.assertGreater(final["cold"]["softmax"]["choices"][3], 400 * 60 // 4)
        self.assertLess(final["cold"]["softmax"]["regret"][-1], final["hot"]["softmax"]["regret"][-1])
        hot_final = reports["hot"]["strategies"][0]["regret"][-1]
        self.assertAlmostEqual(final["hot"]["softmax"]["regret"][-1], hot_final, delta=3.0)

    def test_route_defaults_bounds_and_edges(self):
        client = make_client()
        response = client.post("/api/reinforcement/bandits", json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), rl.bandits())
        edge = client.post("/api/reinforcement/bandits", json={
            "epsilon": 0, "temperature": 10, "steps": 20, "runs": 1, "seed": 0,
        })
        self.assertEqual(edge.status_code, 200)
        body = edge.json()
        self.assertEqual((body["steps"], body["runs"]), (20, 1))
        self.assertTrue(all(len(s["rewards"]) == 20 and sum(s["choices"]) == 20 for s in body["strategies"]))
        for field, value in (
            ("epsilon", -0.01), ("epsilon", 1.01), ("temperature", 0), ("temperature", 10.5),
            ("steps", 19), ("steps", 1001), ("runs", 0), ("runs", 201),
            ("seed", -1), ("seed", 1_000_001),
        ):
            payload = {field: value}
            self.assertEqual(client.post("/api/reinforcement/bandits", json=payload).status_code, 422, payload)


class MDPSimulation(unittest.TestCase):
    def assert_valid_path(self, path):
        self.assertTrue(path)
        self.assertEqual(path[0], rl.START)
        for state in path:
            self.assertTrue(0 <= state < 20)
            self.assertNotIn(state, rl.WALLS)
        for first, second in zip(path, path[1:]):
            r1, c1 = divmod(first, rl.COLS)
            r2, c2 = divmod(second, rl.COLS)
            self.assertEqual(abs(r1 - r2) + abs(c1 - c2), 1)

    def test_grid_contract_and_terminal_semantics(self):
        expected = {"rows": 4, "cols": 5, "walls": [6, 8, 11], "goal": 4, "pit": 14, "start": 15}
        for algorithm in ("value", "policy", "q"):
            report = rl.mdp(iterations=60, algorithm=algorithm)
            for key, value in expected.items():
                self.assertEqual(report[key], value)
            self.assertTrue(1 <= len(report["frames"]) <= 60)
            for frame in report["frames"]:
                self.assertEqual(len(frame["values"]), 20)
                self.assertEqual(len(frame["policy"]), 20)
                self.assertGreaterEqual(frame["delta"], 0.0)
                for state in (rl.GOAL, rl.PIT, *rl.WALLS):
                    self.assertEqual(frame["values"][state], 0.0)
                    self.assertIsNone(frame["policy"][state])
                for state in range(20):
                    if state in (rl.GOAL, rl.PIT, *rl.WALLS):
                        continue
                    self.assertIn(frame["policy"][state], (0, 1, 2, 3))
            self.assert_valid_path(report["path"])
            self.assertIn(report["path"][-1], (rl.GOAL, rl.PIT))
            if algorithm == "q":
                self.assertEqual(len(report["returns"]), 60)
            else:
                self.assertEqual(report["returns"], [])

    def test_gamma_zero_uses_immediate_rewards_only(self):
        report = rl.mdp(gamma=0.0, slip=0.0, iterations=1, algorithm="value")
        values = report["frames"][-1]["values"]
        self.assertEqual(values[rl.GOAL], 0.0)
        self.assertEqual(values[rl.PIT], 0.0)
        self.assertEqual(values[3], 1.0)     # (0,3) can step right into the goal
        self.assertEqual(values[9], 1.0)     # (1,4) has the goal directly above it
        self.assertEqual(values[rl.START], rl.STEP_REWARD)  # (3,0) cannot reach a terminal in one step
        self.assertEqual(values[13], rl.STEP_REWARD)        # (2,3) cannot reach a terminal in one step
        more = rl.mdp(gamma=0.0, slip=0.0, iterations=10, algorithm="value")
        self.assertEqual(more["frames"][-1]["values"], values)

    def test_value_iteration_converges_to_bellman_fixed_point(self):
        report = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="value")
        self.assertEqual(len(report["frames"]), 300)
        self.assertLess(report["frames"][-1]["delta"], 1e-6)
        values = report["frames"][-1]["values"]
        table = rl._transitions(0.1)
        for state in rl._DECISION_STATES:
            bellman = max(rl._action_value(table, values, state, action, 0.95) for action in range(4))
            self.assertAlmostEqual(values[state], bellman, places=4)
        self.assertEqual(report["path"], [15, 10, 5, 0, 1, 2, 3, 4])

    def test_policy_iteration_solves_exact_bellman_equations(self):
        for gamma, slip in ((0.95, 0.1), (0.9, 0.5), (0.99, 0.0)):
            report = rl.mdp(gamma=gamma, slip=slip, iterations=100, algorithm="policy")
            self.assertLess(len(report["frames"]), 100)  # stops once the policy is stable
            last = report["frames"][-1]
            table = rl._transitions(slip)
            for state in rl._DECISION_STATES:
                action = last["policy"][state]
                q_policy = rl._action_value(table, last["values"], state, action, gamma)
                best = max(rl._action_value(table, last["values"], state, a, gamma) for a in range(4))
                self.assertAlmostEqual(q_policy, last["values"][state], places=5)
                self.assertAlmostEqual(best, last["values"][state], places=5)
        optimal = rl.mdp(gamma=0.95, slip=0.1, iterations=100, algorithm="policy")
        self.assertEqual(optimal["path"], [15, 10, 5, 0, 1, 2, 3, 4])
        self.assertEqual(optimal["frames"][-1]["delta"], 0.0)  # last round confirms no change
        capped = rl.mdp(gamma=0.95, slip=0.1, iterations=1, algorithm="policy")
        self.assertEqual(len(capped["frames"]), 1)
        # One round already applies a greedy improvement to the all-up start policy.
        self.assertEqual(capped["path"], rl.simulate_path(capped["frames"][-1]["policy"]))
        self.assertEqual(capped["path"], [15, 16, 17, 12, 7, 2, 3, 4])

    def test_value_and_policy_iteration_agree_but_differ_in_process(self):
        value = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="value")
        policy = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="policy")
        self.assertEqual(len(value["frames"]), 300)
        self.assertLess(len(policy["frames"]), 10)
        self.assertNotEqual(len(value["frames"]), len(policy["frames"]))
        for first, second in zip(value["frames"][-1]["values"], policy["frames"][-1]["values"]):
            self.assertAlmostEqual(first, second, places=5)
        self.assertEqual(value["frames"][-1]["policy"], policy["frames"][-1]["policy"])
        # Value iteration's frames show partial progress; policy iteration jumps to exact values.
        self.assertNotEqual(value["frames"][0]["values"], policy["frames"][0]["values"])
        self.assertGreater(policy["frames"][0]["delta"], 0.5)  # policy evaluation is exact in one solve

    def test_slip_changes_values_and_risk_avoidance(self):
        dry = rl.mdp(gamma=0.95, slip=0.0, iterations=300, algorithm="value")
        slippery = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="value")
        self.assertNotEqual(dry["frames"][-1]["values"], slippery["frames"][-1]["values"])
        # (1,4) borders the pit; slipping makes standing there worse than in the dry grid.
        self.assertLess(slippery["frames"][-1]["values"][9], dry["frames"][-1]["values"][9])
        risky = rl.mdp(gamma=0.95, slip=0.5, iterations=300, algorithm="value")
        self.assertLess(risky["frames"][-1]["values"][9], slippery["frames"][-1]["values"][9])
        self.assertEqual(risky["path"][-1], rl.GOAL)

    def test_q_learning_is_seeded_model_free_and_learns(self):
        first = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="q")
        second = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="q")
        self.assertEqual(first, second)
        frames, returns = first["frames"], first["returns"]
        self.assertEqual(len(frames), 300)
        self.assertEqual(len(returns), 300)
        self.assertTrue(all(frame["delta"] >= 0.0 for frame in frames))
        self.assertGreater(max(frame["delta"] for frame in frames), 0.0)
        # Per-episode returns improve as the agent learns to reach the goal.
        self.assertGreater(sum(returns[-50:]) / 50, sum(returns[:10]) / 10 + 0.2)
        self.assertEqual(first["path"][-1], rl.GOAL)
        self.assertEqual(first["path"], [15, 16, 17, 12, 7, 2, 3, 4])
        # Q-learning values come only from sampled episodes, so they differ from exact planning.
        value = rl.mdp(gamma=0.95, slip=0.1, iterations=300, algorithm="value")
        self.assertNotEqual(frames[-1]["values"], value["frames"][-1]["values"])
        one = rl.mdp(gamma=0.95, slip=0.1, iterations=1, algorithm="q")
        self.assertEqual((len(one["frames"]), len(one["returns"])), (1, 1))

    def test_greedy_path_simulation_handles_goal_pit_and_cycles(self):
        policy = [None] * 20
        for state, action in ((15, 0), (10, 0), (5, 0), (0, 3)):
            policy[state] = action
        self.assertEqual(rl.simulate_path(policy), [15, 10, 5, 0])  # self-loop at (0,0) is cut

        policy = [None] * 20
        for state, action in ((15, 1), (16, 1), (17, 0), (12, 1), (13, 1)):
            policy[state] = action
        self.assertEqual(rl.simulate_path(policy), [15, 16, 17, 12, 13, 14])  # stops in the pit

        policy = [None] * 20
        for state, action in ((15, 0), (10, 0), (5, 0), (0, 1), (1, 1), (2, 1), (3, 1)):
            policy[state] = action
        self.assertEqual(rl.simulate_path(policy), [15, 10, 5, 0, 1, 2, 3, 4])

    def test_route_defaults_bounds_and_errors(self):
        client = make_client()
        response = client.post("/api/reinforcement/mdp", json={})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body, rl.mdp())
        self.assertEqual(
            set(body),
            {"rows", "cols", "walls", "goal", "pit", "start", "frames", "path", "returns"},
        )
        self.assertEqual(set(body["frames"][0]), {"values", "policy", "delta"})
        for algorithm in ("value", "policy", "q"):
            ok = client.post("/api/reinforcement/mdp", json={
                "gamma": 0.0, "slip": 0.0, "iterations": 1, "algorithm": algorithm,
            })
            self.assertEqual(ok.status_code, 200)
        top = client.post("/api/reinforcement/mdp", json={
            "gamma": 0.99, "slip": 0.5, "iterations": 300, "algorithm": "value",
        })
        self.assertEqual(top.status_code, 200)
        for field, value in (
            ("gamma", -0.01), ("gamma", 0.995), ("slip", -0.01), ("slip", 0.51),
            ("iterations", 0), ("iterations", 301), ("algorithm", "sarsa"),
        ):
            payload = {field: value}
            self.assertEqual(client.post("/api/reinforcement/mdp", json=payload).status_code, 422, payload)


if __name__ == "__main__":
    unittest.main()
