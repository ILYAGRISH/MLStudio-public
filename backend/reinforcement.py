"""Reinforcement-learning lab: bandit simulations and a small grid-world MDP.

Every endpoint runs the real algorithms on bounded inputs and returns
JSON-serialisable, fully deterministic results (identical request => identical
response).  FastAPI validates the request bounds declared on the Pydantic
models below; the plain functions are pure and can be unit-tested directly.

Bandits (POST /api/reinforcement/bandits)
    Four Bernoulli arms with fixed true means [0.2, 0.4, 0.6, 0.75].  Each run
    draws one uniform "environment noise" number per step; every strategy sees
    the same noise stream but uses its own independent action RNG, so the
    comparison is matched (common random numbers) yet the policies do not
    share decisions.

MDP (POST /api/reinforcement/mdp)
    4x5 grid, walls [6, 8, 11], goal 4, pit 14, start 15, actions
    up/right/down/left (0..3).  Entering the goal pays +1, the pit -1, any
    other move -0.04; goal and pit are terminal with value 0.  ``slip`` is the
    probability of executing one of the other three actions instead (uniform);
    walls and grid borders simply keep the agent in place.
"""
import hashlib
import math
import random
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/reinforcement", tags=["reinforcement"])


def _derive_seed(seed: int, tag: str) -> int:
    """Stable integer RNG seed for one named stream, independent of the others."""
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# --------------------------------------------------------------------------
# Multi-armed bandits
# --------------------------------------------------------------------------

ARM_MEANS = (0.2, 0.4, 0.6, 0.75)
STRATEGY_IDS = ("random", "greedy", "epsilon", "softmax")
BEST_MEAN = max(ARM_MEANS)


class BanditRequest(BaseModel):
    """Inputs for the Bernoulli bandit comparison (all bounds enforced)."""
    epsilon: float = Field(default=0.15, ge=0.0, le=1.0)
    temperature: float = Field(default=0.15, gt=0.0, le=10.0)
    steps: int = Field(default=250, ge=20, le=1000)
    runs: int = Field(default=80, ge=1, le=200)
    seed: int = Field(default=42, ge=0, le=1_000_000)


class StrategyResult(BaseModel):
    id: str
    title: str
    rewards: list[float]   # cumulative reward, averaged over runs, per step
    regret: list[float]    # cumulative expected pseudo-regret, averaged over runs
    choices: list[int]     # total pulls per arm summed over all runs


class BanditResponse(BaseModel):
    means: list[float]
    strategies: list[StrategyResult]
    steps: int
    runs: int


def _empirical_means(totals, counts):
    """Sample-average estimate of each arm; unpulled arms start optimistic-neutral at 0."""
    return [totals[i] / counts[i] if counts[i] else 0.0 for i in range(len(counts))]


def _argmax_random(rng, values):
    """Greedy action: uniform random tie-break among arms sharing the best estimate."""
    best = max(values)
    return rng.choice([i for i, value in enumerate(values) if value >= best - 1e-12])


def _softmax(rng, values, temperature):
    """Boltzmann exploration: P(a) proportional to exp(Q(a) / temperature)."""
    peak = max(values)
    weights = [math.exp((value - peak) / temperature) for value in values]
    threshold = rng.random() * sum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return index
    return len(values) - 1


def _select_action(strategy, rng, estimates, epsilon, temperature):
    """Pick an arm for one step using the given policy's own RNG stream."""
    if strategy == "random":
        return rng.randrange(len(estimates))
    if strategy == "greedy":
        return _argmax_random(rng, estimates)
    if strategy == "epsilon":
        if rng.random() < epsilon:
            return rng.randrange(len(estimates))
        return _argmax_random(rng, estimates)
    return _softmax(rng, estimates, temperature)


def _strategy_title(strategy, epsilon, temperature):
    if strategy == "random":
        return "Random"
    if strategy == "greedy":
        return "Greedy"
    if strategy == "epsilon":
        return f"ε-greedy (ε = {epsilon:g})"
    return f"Softmax (τ = {temperature:g})"


def bandits(epsilon=0.15, temperature=0.15, steps=250, runs=80, seed=42):
    """Run random, greedy, epsilon-greedy and softmax bandits on shared noise.

    Accepts either a validated :class:`BanditRequest` as the sole positional
    argument or the individual keyword arguments (which are validated through
    the same model).  For each run and step a uniform draw u is pre-generated
    once; pulling arm a then yields Bernoulli(u < ARM_MEANS[a]).  Every
    strategy consumes the same u at the same (run, step), while its action
    choices come from an independent RNG stream keyed by the seed and strategy
    id.

    Returns per-step curves of length ``steps`` (averaged over ``runs``):
    ``rewards[t]`` is the mean cumulative reward through step t, and
    ``regret[t]`` is the mean cumulative *expected* pseudo-regret through step
    t, i.e. sum over steps of (best mean - mean of the pulled arm).  Regret is
    therefore monotone and grows linearly for a policy that never finds the
    best arm.  ``choices[a]`` counts all pulls of arm a across runs.
    """
    request = epsilon if isinstance(epsilon, BanditRequest) else BanditRequest(
        epsilon=epsilon, temperature=temperature, steps=steps, runs=runs, seed=seed
    )
    epsilon, temperature = request.epsilon, request.temperature
    steps, runs, seed = request.steps, request.runs, request.seed
    reward_rng = random.Random(_derive_seed(seed, "bandits:rewards"))
    noise = [[reward_rng.random() for _ in range(steps)] for _ in range(runs)]
    strategies = []
    for strategy in STRATEGY_IDS:
        action_rng = random.Random(_derive_seed(seed, f"bandits:actions:{strategy}"))
        reward_curve = [0.0] * steps
        regret_curve = [0.0] * steps
        choices = [0] * len(ARM_MEANS)
        for run in range(runs):
            counts = [0] * len(ARM_MEANS)
            totals = [0.0] * len(ARM_MEANS)
            cumulative_reward = 0.0
            cumulative_regret = 0.0
            for step in range(steps):
                estimates = _empirical_means(totals, counts)
                arm = _select_action(strategy, action_rng, estimates, epsilon, temperature)
                reward = 1.0 if noise[run][step] < ARM_MEANS[arm] else 0.0
                counts[arm] += 1
                totals[arm] += reward
                choices[arm] += 1
                cumulative_reward += reward
                cumulative_regret += BEST_MEAN - ARM_MEANS[arm]
                reward_curve[step] += cumulative_reward
                regret_curve[step] += cumulative_regret
        strategies.append({
            "id": strategy,
            "title": _strategy_title(strategy, epsilon, temperature),
            "rewards": [round(value / runs, 6) for value in reward_curve],
            "regret": [round(value / runs, 6) for value in regret_curve],
            "choices": choices,
        })
    return {
        "means": list(ARM_MEANS),
        "strategies": strategies,
        "steps": steps,
        "runs": runs,
    }


# --------------------------------------------------------------------------
# Grid-world Markov decision process
# --------------------------------------------------------------------------

ROWS, COLS = 4, 5
N_STATES = ROWS * COLS
WALLS = (6, 8, 11)
GOAL, PIT, START = 4, 14, 15
STEP_REWARD = -0.04
MDP_SEED = 42

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))

_WALL_SET = frozenset(WALLS)
_TERMINAL_SET = frozenset((GOAL, PIT))
_DECISION_STATES = tuple(s for s in range(N_STATES) if s not in _WALL_SET and s not in _TERMINAL_SET)

# Q-learning hyper-parameters (fixed, documented constants of the demo).
Q_ALPHA = 0.2
Q_EPSILON_START = 0.35
Q_EPSILON_END = 0.02
Q_MAX_EPISODE_STEPS = 100


def _move(state, action):
    """Deterministic grid step: borders and walls leave the agent in place."""
    if state in _TERMINAL_SET:
        return state
    row, col = divmod(state, COLS)
    dr, dc = DELTAS[action]
    nr, nc = row + dr, col + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS):
        return state
    nxt = nr * COLS + nc
    return state if nxt in _WALL_SET else nxt


MOVE = tuple(tuple(_move(state, action) for action in range(4)) for state in range(N_STATES))


def _reward(next_state):
    """Reward for entering ``next_state``: +1 goal, -1 pit, -0.04 otherwise."""
    if next_state == GOAL:
        return 1.0
    if next_state == PIT:
        return -1.0
    return STEP_REWARD


def _transitions(slip):
    """Transition model ``table[s][a] = ((prob, next_state), ...)``.

    With probability 1 - slip the intended action is executed; with probability
    slip one of the three other actions is executed instead (slip / 3 each).
    """
    table = []
    for state in range(N_STATES):
        per_action = []
        for action in range(4):
            if slip <= 0.0:
                outcomes = ((1.0, MOVE[state][action]),)
            else:
                outcomes = [(1.0 - slip, MOVE[state][action])]
                outcomes.extend((slip / 3.0, MOVE[state][other]) for other in range(4) if other != action)
                outcomes = tuple(outcomes)
            per_action.append(outcomes)
        table.append(tuple(per_action))
    return tuple(table)


def _round(value, digits=6):
    """Round a float and normalise -0.0 to 0.0 for clean JSON."""
    return round(float(value), digits) + 0.0


def _action_value(table, values, state, action, gamma):
    """One-step Bellman lookahead Q(s, a) from a value vector (V(terminal) = 0)."""
    return sum(prob * (_reward(nxt) + gamma * values[nxt]) for prob, nxt in table[state][action])


def _greedy_from_values(table, values, gamma):
    """Greedy policy w.r.t. a value vector; walls/terminals are null, ties pick the lowest action."""
    policy = [None] * N_STATES
    for state in _DECISION_STATES:
        best_action, best_value = 0, None
        for action in range(4):
            q = _action_value(table, values, state, action, gamma)
            if best_value is None or q > best_value + 1e-12:
                best_action, best_value = action, q
        policy[state] = best_action
    return policy


def _frame(values, policy, delta):
    """One animation frame: full-grid values, greedy actions and the iteration change."""
    return {
        "values": [_round(value) for value in values],
        "policy": list(policy),
        "delta": _round(delta, 8),
    }


def value_iteration(iterations, gamma, slip):
    """Bellman value iteration: synchronously apply V(s) <- max_a Q(s, a) per sweep.

    ``frames[k]`` holds the values after sweep k+1, the greedy policy implied
    by those values and the largest value change during the sweep (``delta``).
    Every sweep is shown, so the frame count equals ``iterations``.  Returns
    ``(frames, final_values)``; walls and terminal states are stored as 0.
    """
    table = _transitions(slip)
    # Optimistic-free start: all non-terminal values are zero.
    values = [0.0] * N_STATES
    frames = []
    for _ in range(iterations):
        updated = [0.0] * N_STATES
        for state in _DECISION_STATES:
            updated[state] = max(_action_value(table, values, state, action, gamma) for action in range(4))
        delta = max(abs(updated[state] - values[state]) for state in _DECISION_STATES)
        values = updated
        frames.append(_frame(values, _greedy_from_values(table, values, gamma), delta))
    return frames, values


def _solve_linear(matrix, rhs):
    """Solve ``matrix @ x = rhs`` by Gaussian elimination with partial pivoting."""
    size = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("policy evaluation system is singular")
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        for row in range(col + 1, size):
            factor = a[row][col] / divisor
            if factor:
                for k in range(col, size + 1):
                    a[row][k] -= factor * a[col][k]
    x = [0.0] * size
    for row in range(size - 1, -1, -1):
        x[row] = (a[row][size] - sum(a[row][k] * x[k] for k in range(row + 1, size))) / a[row][row]
    return x


def _evaluate_policy(table, policy, gamma):
    """Exact policy evaluation: solve (I - gamma P_pi) V = r_pi for V_pi."""
    size = len(_DECISION_STATES)
    index = {state: i for i, state in enumerate(_DECISION_STATES)}
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for i, state in enumerate(_DECISION_STATES):
        matrix[i][i] = 1.0
        for prob, nxt in table[state][policy[state]]:
            rhs[i] += prob * _reward(nxt)
            if nxt in index:
                matrix[i][index[nxt]] -= gamma * prob
    solution = _solve_linear(matrix, rhs)
    values = [0.0] * N_STATES
    for i, state in enumerate(_DECISION_STATES):
        values[state] = solution[i]
    return values


def _improve_policy(table, values, policy, gamma):
    """Policy improvement: switch to the first strictly better action, keep ties."""
    improved = list(policy)
    for state in _DECISION_STATES:
        current = policy[state]
        best_action = current
        best_value = _action_value(table, values, state, current, gamma)
        for action in range(4):
            q = _action_value(table, values, state, action, gamma)
            if q > best_value + 1e-12:
                best_action, best_value = action, q
        improved[state] = best_action
    return improved


def policy_iteration(iterations, gamma, slip):
    """Alternate exact policy evaluation and greedy improvement from an all-up policy.

    Each round evaluates the current policy in closed form (linear system),
    improves it greedily, evaluates the improved policy and records one
    self-consistent frame (values of the improved policy, that policy, and
    ``delta`` = max value change relative to the previous round).  The loop
    stops after the round in which improvement changes nothing (final
    ``delta`` is 0), so ``frames`` holds at most ``iterations`` entries.
    Returns ``(frames, final_values, final_policy)``.
    """
    table = _transitions(slip)
    policy = [0 if state in _DECISION_STATES else None for state in range(N_STATES)]
    previous = [0.0] * N_STATES
    frames, values = [], previous
    for _ in range(iterations):
        evaluated = _evaluate_policy(table, policy, gamma)
        improved = _improve_policy(table, evaluated, policy, gamma)
        converged = improved == policy
        values = evaluated if converged else _evaluate_policy(table, improved, gamma)
        delta = max(abs(values[state] - previous[state]) for state in _DECISION_STATES)
        frames.append(_frame(values, improved, delta))
        previous = values
        policy = improved
        if converged:
            break
    return frames, values, policy


def _greedy_random_ties(rng, row):
    """Argmax row value, breaking exact ties uniformly at random (Q-learning behaviour)."""
    best = max(row)
    tied = [action for action, value in enumerate(row) if value >= best - 1e-12]
    return rng.choice(tied)


def _greedy_from_q(q_values):
    """Greedy policy w.r.t. Q: lowest-index argmax; walls/terminals are null."""
    policy = [None] * N_STATES
    for state in _DECISION_STATES:
        row = q_values[state]
        best = max(row)
        policy[state] = next(action for action, value in enumerate(row) if value >= best - 1e-12)
    return policy


def q_learning(iterations, gamma, slip, seed=MDP_SEED):
    """Model-free Q-learning: ``iterations`` episodes of epsilon-greedy TD updates.

    No transition model or reward table is consulted for learning: each step
    samples a stochastic next state from the environment (fixed internal seed),
    observes the reward, and updates
    ``Q(s, a) += alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))`` with
    ``alpha = 0.2`` and a decaying epsilon from 0.35 to 0.02.  A terminal next
    state contributes zero future value.

    Returns ``(frames, values, policy, returns)``: one frame per episode where
    ``values[s] = max_a Q(s, a)``, ``policy`` is the greedy action, ``delta``
    is the largest single-update change during the episode, and ``returns[k]``
    is the discounted return of episode k (sum of gamma^t * r_t).
    """
    rng = random.Random(_derive_seed(seed, "mdp:q"))
    table = _transitions(slip)
    q_values = [[0.0] * 4 for _ in range(N_STATES)]
    frames, returns = [], []
    values, policy = [0.0] * N_STATES, [None] * N_STATES
    for episode in range(iterations):
        span = max(1, iterations - 1)
        epsilon = Q_EPSILON_START + (Q_EPSILON_END - Q_EPSILON_START) * (episode / span)
        state = START
        total, discount, largest_change = 0.0, 1.0, 0.0
        for _ in range(Q_MAX_EPISODE_STEPS):
            if rng.random() < epsilon:
                action = rng.randrange(4)
            else:
                action = _greedy_random_ties(rng, q_values[state])
            draw, cumulative, nxt = rng.random(), 0.0, table[state][action][-1][1]
            for prob, candidate in table[state][action]:
                cumulative += prob
                if draw < cumulative:
                    nxt = candidate
                    break
            reward = _reward(nxt)
            total += discount * reward
            discount *= gamma
            future = 0.0 if nxt in _TERMINAL_SET else max(q_values[nxt])
            error = reward + gamma * future - q_values[state][action]
            q_values[state][action] += Q_ALPHA * error
            largest_change = max(largest_change, abs(Q_ALPHA * error))
            state = nxt
            if state in _TERMINAL_SET:
                break
        returns.append(_round(total))
        values = [0.0] * N_STATES
        for decision_state in _DECISION_STATES:
            values[decision_state] = max(q_values[decision_state])
        policy = _greedy_from_q(q_values)
        frames.append(_frame(values, policy, largest_change))
    return frames, values, policy, returns


def simulate_path(policy):
    """Follow the greedy policy without slip from the start state until it ends.

    Returns the visited indices including the start.  A path stops at the goal
    or the pit (terminal), or defensively on a repeated state / missing action.
    """
    path = [START]
    state = START
    seen = {state}
    for _ in range(N_STATES * 4):
        if state in _TERMINAL_SET or policy[state] is None:
            break
        nxt = MOVE[state][policy[state]]
        if nxt in seen:
            break
        state = nxt
        path.append(state)
        if state in _TERMINAL_SET:
            break
        seen.add(state)
    return path


class MDPRequest(BaseModel):
    """Inputs for one MDP solver run (bounds enforced)."""
    gamma: float = Field(default=0.95, ge=0.0, le=0.99)
    slip: float = Field(default=0.1, ge=0.0, le=0.5)
    iterations: int = Field(default=100, ge=1, le=300)
    algorithm: Literal["value", "policy", "q"] = "value"


class MDPFrame(BaseModel):
    values: list[float]
    policy: list[int | None]
    delta: float


class MDPResponse(BaseModel):
    rows: int
    cols: int
    walls: list[int]
    goal: int
    pit: int
    start: int
    frames: list[MDPFrame]
    path: list[int]
    returns: list[float]


def mdp(gamma=0.95, slip=0.1, iterations=100, algorithm="value"):
    """Solve the grid world with the chosen algorithm and report its behaviour.

    Accepts either a validated :class:`MDPRequest` as the sole positional
    argument or the individual keyword arguments (validated through the same
    model).  ``value`` runs ``iterations`` Bellman sweeps; ``policy`` runs exact
    policy evaluation/improvement rounds until stable (at most ``iterations``);
    ``q`` runs ``iterations`` seeded Q-learning episodes.  ``frames`` drive the
    visualisation and the last frame is the result.  ``path`` is the no-slip
    greedy rollout from the start state.  ``returns`` lists per-episode
    discounted returns for Q-learning and is empty for the planning methods.
    """
    request = gamma if isinstance(gamma, MDPRequest) else MDPRequest(
        gamma=gamma, slip=slip, iterations=iterations, algorithm=algorithm
    )
    gamma, slip, iterations, algorithm = (
        request.gamma, request.slip, request.iterations, request.algorithm
    )
    if algorithm == "value":
        frames, _ = value_iteration(iterations, gamma, slip)
        policy, returns = frames[-1]["policy"], []
    elif algorithm == "policy":
        frames, _, policy = policy_iteration(iterations, gamma, slip)
        returns = []
    elif algorithm == "q":
        frames, _, policy, returns = q_learning(iterations, gamma, slip)
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")
    return {
        "rows": ROWS,
        "cols": COLS,
        "walls": list(WALLS),
        "goal": GOAL,
        "pit": PIT,
        "start": START,
        "frames": frames,
        "path": simulate_path(policy),
        "returns": returns,
    }


# --------------------------------------------------------------------------
# HTTP routes
# --------------------------------------------------------------------------

@router.post("/bandits", response_model=BanditResponse)
def bandits_route(request: BanditRequest):
    """Compare four bandit policies under matched reward noise."""
    return bandits(request)


@router.post("/mdp", response_model=MDPResponse)
def mdp_route(request: MDPRequest):
    """Run value iteration, policy iteration or Q-learning on the grid world."""
    return mdp(request)


if __name__ == "__main__":
    # Run the exported file with the project's .venv Python.
    for strategy in bandits()["strategies"]:
        print(f'{strategy["title"]}: reward={strategy["rewards"][-1]:.1f}, regret={strategy["regret"][-1]:.1f}')
    for name in ("value", "policy", "q"):
        result = mdp(algorithm=name, iterations=300 if name == "q" else 100)
        print(f'{name}: path={result["path"]}, frames={len(result["frames"])}')
