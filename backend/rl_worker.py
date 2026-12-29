"""L15: обучение с подкреплением в Gymnasium CartPole-v1 (DQN и CEM).

Процесс запускается в .venv-nn из корня проекта:
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.rl_worker <folder>
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.rl_worker <folder> --replay

Обучение читает config.json из папки запуска и атомарно публикует
checkpoint.pt (лучшая политика) и result.json после каждой оценки политики.
Продолжение и финальный тест не предусмотрены: каждый запуск обучает новую
политику с нуля, а качество оценивается на отдельных фиксированных seed.

--replay читает JSON-запрос из stdin и пишет JSON-ответ в stdout, не изменяя
файлы запуска. Для DQN и CEM используется сохранённая лучшая политика; при
"random": true выбираются случайные действия, но траектория остаётся
детерминированной для заданного seed.

Семантика истории:
  * DQN: episode — номер обучающего эпизода; reward — доход эпизода;
    mean — среднее reward по последним 10 эпизодам; loss — средние TD-потери
    эпизода; evaluation — средний доход жадной политики на фиксированных
    оценочных seed.
  * CEM: episodes в конфиге — число итераций поиска; episode — номер итерации;
    reward — доход обновлённой средней политики на отдельном обучающем seed;
    mean — среднее reward по последним 10 итерациям; evaluation — средний
    доход средней политики на тех же фиксированных оценочных seed.
В обоих случаях лучшая политика выбирается по evaluation, а не по reward.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

from .neural_files import atomic_save

try:
    import gymnasium as gym
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:  # pragma: no cover - зависит от окружения
    if exc.name in ("torch", "gymnasium", "numpy"):
        print("Ошибка: для rl_worker нужны PyTorch, NumPy и Gymnasium 1.4.0. "
              "Запустите install-l15.bat (для CPU: install-l15.bat cpu).", file=sys.stderr)
        raise SystemExit(1) from exc
    raise


class WorkerError(ValueError):
    """Ошибка конфигурации, контрольной точки или обучения."""


VERSION = 1
CHECKPOINT = "checkpoint.pt"
RESULT = "result.json"
ENV_ID = "CartPole-v1"
OBS_DIM = 4
ACTIONS = 2
EPISODE_MIN = 10
EPISODE_MAX = 300
SEED_MAX = 1_000_000
ALGORITHMS = ("dqn", "cem")
DEVICES = ("auto", "cpu", "cuda")

# DQN, как в L15: два скрытых слоя 128, Adam 1e-3, gamma 0.99,
# replay 10 000, mini-batch 64, epsilon 1.0 -> 0.01, target network.
DQN_HIDDEN = 128
DQN_BATCH = 64
DQN_CAPACITY = 10_000
DQN_GAMMA = 0.99
DQN_RATE = 1e-3
DQN_EPSILON_START = 1.0
DQN_EPSILON_DECAY = 0.995
DQN_EPSILON_MIN = 0.01
DQN_TARGET_UPDATE = 10

# CEM: поиск весов линейной политики 4 -> 2 логита (как в классическом CEM
# для CartPole; адаптивные mean/std распределения обновляются по элитам).
CEM_POPULATION = 20
CEM_ELITE_FRACTION = 0.2
CEM_SIGMA = 1.0
CEM_MIN_STD = 0.05
CEM_MAX_STD = 2.0

# Фиксированные оценочные seed вне диапазона обучающих seed.
EVALUATION_SEEDS = (1_500_000_001, 1_500_000_002, 1_500_000_003)
MOVING_WINDOW = 10


def validate_config(raw):
    if not isinstance(raw, dict):
        raise WorkerError("config.json должен содержать объект с настройками.")
    if raw.get("architecture") != "rl_cartpole":
        raise WorkerError('Поле architecture должно быть "rl_cartpole".')
    algorithm = raw.get("algorithm")
    if algorithm not in ALGORITHMS:
        raise WorkerError('Поле algorithm должно быть "dqn" или "cem".')
    episodes = raw.get("episodes")
    if (isinstance(episodes, bool) or not isinstance(episodes, int)
            or not EPISODE_MIN <= episodes <= EPISODE_MAX):
        raise WorkerError(
            f"Поле episodes должно быть целым числом от {EPISODE_MIN} до {EPISODE_MAX}.")
    seed = raw.get("seed")
    if (isinstance(seed, bool) or not isinstance(seed, int)
            or not 0 <= seed <= SEED_MAX):
        raise WorkerError(f"Поле seed должно быть целым числом от 0 до {SEED_MAX}.")
    device = raw.get("device", "cpu")
    if device not in DEVICES:
        raise WorkerError('Поле device должно быть "auto", "cpu" или "cuda".')
    return dict(architecture="rl_cartpole", algorithm=algorithm,
                episodes=episodes, seed=seed, device=device)


def load_config(folder):
    path = Path(folder) / "config.json"
    if not path.is_file():
        raise WorkerError(f"Не найден config.json в папке {folder}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    return validate_config(raw)


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise WorkerError('CUDA недоступна. Выберите device="cpu", "auto" или запустите install-l15.bat cpu.')
    return device


def configure(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def training_seed(seed, episode, candidate=0):
    """Детерминированный seed эпизода, не пересекающийся с EVALUATION_SEEDS."""
    value = seed * 1000 + episode * 31 + candidate
    return value % 2_000_000_000 + 1


def state_copy(state_dict):
    return {name: value.detach().cpu().clone() for name, value in state_dict.items()}


def clean_history(history):
    cleaned = []
    for entry in history:
        item = dict(episode=int(entry["episode"]), reward=float(entry["reward"]),
                    mean=float(entry["mean"]), evaluation=float(entry["evaluation"]))
        if "loss" in entry:
            item["loss"] = float(entry["loss"])
        cleaned.append(item)
    return cleaned


def result_payload(history, best_score, best_episode, device):
    result = dict(history=clean_history(history), best_score=float(best_score),
                  best_episode=int(best_episode), device=str(device))
    try:
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise WorkerError(f"Не удалось сформировать result.json: {exc}.") from exc
    return result


def write_result(folder, result):
    try:
        text = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise WorkerError(f"Не удалось сформировать result.json: {exc}.") from exc
    atomic_save(folder / RESULT, lambda stream: stream.write(text.encode("utf8")))


def publish(folder, cfg, history, best_state, best_score, best_episode, device):
    """Атомарно публикует лучшую политику и отчёт (сначала checkpoint, затем JSON)."""
    if best_state is None:
        raise WorkerError("Нет сохранённой политики для контрольной точки.")
    result = result_payload(history, best_score, best_episode, device)
    payload = dict(version=VERSION, architecture="rl_cartpole", config=dict(cfg),
                   algorithm=cfg["algorithm"], device=str(device),
                   best_score=float(best_score), best_episode=int(best_episode),
                   result=result, model=best_state)
    try:
        atomic_save(folder / CHECKPOINT, lambda stream: torch.save(payload, stream))
    except OSError as exc:
        raise WorkerError(f"Не удалось сохранить checkpoint.pt: {exc}.") from exc
    write_result(folder, result)
    return result


def load_checkpoint(folder, cfg):
    path = Path(folder) / CHECKPOINT
    if not path.is_file():
        raise WorkerError(f"Контрольная точка не найдена: {path}. Сначала обучите политику.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}. Файл повреждён.") from exc
    if not isinstance(state, dict) or state.get("version") != VERSION:
        raise WorkerError(f"{path}: неподдерживаемый формат контрольной точки.")
    saved = state.get("config")
    if not isinstance(saved, dict):
        raise WorkerError(f"{path}: не сохранена конфигурация обучения.")
    try:
        saved = validate_config(saved)
    except WorkerError as exc:
        raise WorkerError(f"{path}: повреждена конфигурация ({exc}).") from exc
    if saved != cfg:
        raise WorkerError("Настройки запуска отличаются от сохранённых в checkpoint.pt.")
    if state.get("algorithm") != cfg["algorithm"]:
        raise WorkerError("Алгоритм в checkpoint.pt не совпадает с config.json.")
    model = state.get("model")
    if not isinstance(model, dict) or not model or not all(
            torch.is_tensor(value) for value in model.values()):
        raise WorkerError(f"{path}: не сохранены веса политики.")
    return state


class QNet(nn.Module):
    """Q-сеть DQN: наблюдение CartPole (4) -> два скрытых слоя 128 -> 2 Q-значения."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, DQN_HIDDEN)
        self.fc2 = nn.Linear(DQN_HIDDEN, DQN_HIDDEN)
        self.fc3 = nn.Linear(DQN_HIDDEN, ACTIONS)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class PolicyNet(nn.Module):
    """Линейная политика CEM: 4 наблюдения -> 2 логита действий."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(OBS_DIM, ACTIONS)

    def forward(self, x):
        return self.fc(x)


def build_model(cfg):
    return QNet() if cfg["algorithm"] == "dqn" else PolicyNet()


class ReplayBuffer:
    """Кольцевой буфер опыта DQN без numpy-объектов."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.items = []
        self.position = 0

    def __len__(self):
        return len(self.items)

    def add(self, state, action, reward, next_state, terminated):
        item = (tuple(float(v) for v in state), int(action), float(reward),
                tuple(float(v) for v in next_state), bool(terminated))
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.position] = item
            self.position = (self.position + 1) % self.capacity


def greedy_action(model, obs, device):
    with torch.no_grad():
        state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(model(state).argmax(dim=1).item())


def play_episode(env, model, seed, device):
    obs, _ = env.reset(seed=int(seed))
    total = 0.0
    while True:
        action = greedy_action(model, obs, device)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    return total


def evaluate(env, model, device):
    """Средний доход жадной политики на отдельных фиксированных seed."""
    was_training = model.training
    model.eval()
    try:
        scores = [play_episode(env, model, seed, device) for seed in EVALUATION_SEEDS]
    finally:
        model.train(was_training)
    return float(sum(scores) / len(scores))


def moving_mean(rewards):
    window = rewards[-MOVING_WINDOW:]
    return float(sum(window) / len(window))


def train_dqn(folder, cfg, device):
    env = gym.make(ENV_ID)
    eval_env = gym.make(ENV_ID)
    try:
        q_net = QNet().to(device)
        target = QNet().to(device)
        target.load_state_dict(q_net.state_dict())
        target.eval()
        optimizer = torch.optim.Adam(q_net.parameters(), lr=DQN_RATE)
        buffer = ReplayBuffer(DQN_CAPACITY)
        explore_rng = random.Random(cfg["seed"])
        replay_rng = random.Random(cfg["seed"] + 1)
        epsilon = DQN_EPSILON_START
        updates = 0
        history = []
        rewards = []
        best_state = None
        best_score = None
        best_episode = 0
        for episode in range(1, cfg["episodes"] + 1):
            obs, _ = env.reset(seed=training_seed(cfg["seed"], episode))
            total = 0.0
            losses = []
            while True:
                if explore_rng.random() < epsilon:
                    action = explore_rng.randrange(ACTIONS)
                else:
                    action = greedy_action(q_net, obs, device)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                buffer.add(obs, action, reward, next_obs, terminated)
                obs = next_obs
                total += float(reward)
                if len(buffer) >= DQN_BATCH:
                    batch = replay_rng.sample(buffer.items, DQN_BATCH)
                    states = torch.tensor([item[0] for item in batch],
                                          dtype=torch.float32, device=device)
                    actions = torch.tensor([item[1] for item in batch],
                                           dtype=torch.long, device=device)
                    rewards_t = torch.tensor([item[2] for item in batch],
                                             dtype=torch.float32, device=device)
                    next_states = torch.tensor([item[3] for item in batch],
                                               dtype=torch.float32, device=device)
                    terminals = torch.tensor([item[4] for item in batch],
                                             dtype=torch.float32, device=device)
                    current_q = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        next_q = target(next_states).max(dim=1).values
                        expected_q = rewards_t + DQN_GAMMA * next_q * (1.0 - terminals)
                    loss = F.mse_loss(current_q, expected_q)
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise WorkerError("DQN: функция потерь перестала быть конечной. "
                                          "Начните обучение заново с другим seed.")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(value)
                    updates += 1
                    epsilon = max(DQN_EPSILON_MIN, epsilon * DQN_EPSILON_DECAY)
                    if updates % DQN_TARGET_UPDATE == 0:
                        target.load_state_dict(q_net.state_dict())
                if terminated or truncated:
                    break
            evaluation = evaluate(eval_env, q_net, device)
            rewards.append(float(total))
            entry = dict(episode=int(episode), reward=float(total),
                         mean=moving_mean(rewards), evaluation=float(evaluation),
                         loss=float(sum(losses) / len(losses)) if losses else 0.0)
            history.append(entry)
            if best_score is None or evaluation > best_score:
                best_score = evaluation
                best_episode = episode
                best_state = state_copy(q_net.state_dict())
            publish(folder, cfg, history, best_state, best_score, best_episode, device)
        return result_payload(history, best_score, best_episode, device)
    finally:
        env.close()
        eval_env.close()


def policy_dimensions(model):
    return sum(parameter.numel() for parameter in model.parameters())


def flat_parameters(model):
    return torch.cat([parameter.detach().reshape(-1).cpu()
                      for parameter in model.parameters()]).clone()


def load_flat_parameters(model, vector, device):
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            piece = vector[offset:offset + count].to(device=device, dtype=parameter.dtype)
            parameter.copy_(piece.view_as(parameter))
            offset += count
    if offset != vector.numel():
        raise WorkerError("CEM: размер вектора весов не совпадает с политикой.")


def train_cem(folder, cfg, device):
    """Кросс-энтропийный метод: episodes — число итераций поиска политики."""
    env = gym.make(ENV_ID)
    eval_env = gym.make(ENV_ID)
    try:
        model = PolicyNet().to(device)
        n_params = policy_dimensions(model)
        center = torch.zeros(n_params, dtype=torch.float32)
        scale = torch.full((n_params,), CEM_SIGMA, dtype=torch.float32)
        generator = torch.Generator().manual_seed(cfg["seed"])
        n_elite = max(1, int(CEM_POPULATION * CEM_ELITE_FRACTION))
        history = []
        rewards = []
        best_state = None
        best_score = None
        best_episode = 0
        for iteration in range(1, cfg["episodes"] + 1):
            noise = torch.randn(CEM_POPULATION, n_params, generator=generator)
            candidates = center.unsqueeze(0) + scale.unsqueeze(0) * noise
            scores = []
            model.eval()
            for index in range(CEM_POPULATION):
                load_flat_parameters(model, candidates[index], device)
                seed = training_seed(cfg["seed"], iteration, index)
                scores.append(play_episode(env, model, seed, device))
            order = sorted(range(CEM_POPULATION), key=lambda i: scores[i], reverse=True)
            elite = torch.stack([candidates[i] for i in order[:n_elite]])
            center = elite.mean(dim=0)
            scale = elite.std(dim=0, unbiased=False).clamp(CEM_MIN_STD, CEM_MAX_STD)
            load_flat_parameters(model, center, device)
            model.eval()
            reward = play_episode(env, model,
                                  training_seed(cfg["seed"], iteration, CEM_POPULATION),
                                  device)
            evaluation = evaluate(eval_env, model, device)
            rewards.append(float(reward))
            entry = dict(episode=int(iteration), reward=float(reward),
                         mean=moving_mean(rewards), evaluation=float(evaluation))
            history.append(entry)
            if best_score is None or evaluation > best_score:
                best_score = evaluation
                best_episode = iteration
                best_state = state_copy(model.state_dict())
            publish(folder, cfg, history, best_state, best_score, best_episode, device)
        return result_payload(history, best_score, best_episode, device)
    finally:
        env.close()
        eval_env.close()


def train(folder, cfg=None):
    folder = Path(folder)
    if not folder.is_dir():
        raise WorkerError(f"Папка запуска не найдена: {folder}.")
    if cfg is None:
        cfg = load_config(folder)
    for name in (CHECKPOINT, RESULT):
        path = folder / name
        if path.exists():
            try:
                path.unlink()
            except OSError as exc:
                raise WorkerError(f"Не удалось удалить старый {path}: {exc}.") from exc
    device = resolve_device(cfg["device"])
    configure(cfg["seed"])
    if cfg["algorithm"] == "dqn":
        return train_dqn(folder, cfg, device)
    return train_cem(folder, cfg, device)


def read_request():
    stream = getattr(sys.stdin, "buffer", None)
    raw = stream.read() if stream is not None else sys.stdin.read()
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise WorkerError(f"Входные данные должны быть в кодировке UTF-8: {exc}.") from exc
    else:
        text = raw
    if not text.strip():
        raise WorkerError("Пустой ввод: ожидался JSON с параметрами replay.")
    try:
        return json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"недопустимое число {value}")))
    except ValueError as exc:
        raise WorkerError(f"Некорректный JSON во входных данных: {exc}.") from exc


def write_json_stdout(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    stream = getattr(sys.stdout, "buffer", None)
    if stream is not None:
        stream.write(text.encode("utf8"))
        stream.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def validate_replay_request(raw):
    if not isinstance(raw, dict):
        raise WorkerError("Запрос replay должен быть JSON-объектом.")
    seed = raw.get("seed")
    if (isinstance(seed, bool) or not isinstance(seed, int)
            or not 0 <= seed <= SEED_MAX):
        raise WorkerError(f"Поле seed должно быть целым числом от 0 до {SEED_MAX}.")
    random_actions = raw.get("random", False)
    if not isinstance(random_actions, bool):
        raise WorkerError("Поле random должно быть логическим (true или false).")
    return seed, random_actions


def replay(folder, raw_request):
    """Детерминированно проигрывает политику из checkpoint.pt, не меняя файлы."""
    folder = Path(folder)
    if not folder.is_dir():
        raise WorkerError(f"Папка запуска не найдена: {folder}.")
    cfg = load_config(folder)
    seed, random_actions = validate_replay_request(raw_request)
    state = load_checkpoint(folder, cfg)
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    device = "cpu"
    model = build_model(cfg).to(device)
    try:
        model.load_state_dict(state["model"], strict=True)
    except Exception as exc:
        raise WorkerError(f"Не удалось загрузить веса политики из checkpoint.pt: {exc}.") from exc
    model.eval()
    env = gym.make(ENV_ID)
    try:
        obs, _ = env.reset(seed=seed)
        rng = random.Random(seed)
        frames = [[float(value) for value in obs]]
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            if random_actions:
                action = rng.randrange(ACTIONS)
            else:
                action = greedy_action(model, obs, device)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            frames.append([float(value) for value in obs])
        return dict(frames=frames, reward=float(total),
                    terminated=bool(terminated), truncated=bool(truncated))
    finally:
        env.close()


def run(folder, action="train", request=None):
    """Единая точка входа для тестов и CLI: train или replay."""
    if action in ("resume", "test"):
        raise WorkerError(
            "Для обучения с подкреплением продолжение обучения и финальный тест "
            "не предусмотрены: каждый запуск обучает политику с нуля, а качество "
            "оценивается на фиксированных seed во время обучения.")
    if action == "replay":
        if request is None:
            request = read_request()
        return replay(folder, request)
    if action != "train":
        raise WorkerError(f"Неизвестное действие: {action}. Доступны train и replay.")
    folder = Path(folder)
    return train(folder, load_config(folder))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="L15: обучение DQN/CEM и replay политики CartPole-v1.")
    parser.add_argument("folder", type=Path, help="папка запуска с config.json")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true",
                       help="не поддерживается для обучения с подкреплением")
    modes.add_argument("--test", action="store_true",
                       help="не поддерживается для обучения с подкреплением")
    modes.add_argument("--replay", action="store_true",
                       help="проиграть сохранённую политику; JSON-запрос в stdin")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.resume or args.test:
            run(args.folder, "resume" if args.resume else "test")
        elif args.replay:
            answer = run(args.folder, "replay")
            write_json_stdout(answer)
        else:
            run(args.folder, "train")
    except WorkerError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
