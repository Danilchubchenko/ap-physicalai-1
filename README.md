# ap-physicalai-1: обучение Franka Panda задаче PandaPickCube

Учебный проект по Physical AI (практики 1–2, МГТУ «Станкин»). Манипулятор Franka Emika Panda учится брать куб и переносить его в целевую точку с помощью обучения с подкреплением (алгоритм PPO, библиотека RSL-RL) в симуляторе MuJoCo Playground.

Проект сделан на основе курсового репозитория [Yandex-Practicum/ap-physicalai-1](https://github.com/Yandex-Practicum/ap-physicalai-1). Автор доработок: [Чубченко Данил Викторович], группа [ИДБ-23-11].

## Окружение

- Запуск в Docker-контейнере `mujoco-sim` (Docker Desktop, WSL2), Windows 11
- GPU: NVIDIA GTX 1650 (4 ГБ)
- MuJoCo/MJX 3.5.0, JAX 0.6.2 (CUDA 12), PyTorch 2.14.1, RSL-RL 5.5.2, MuJoCo Playground 0.1.0

## Структура проекта

- `train.py` — запуск обучения
- `inference.py` — запуск обученной политики
- `config.py` — архитектура сетей (`[512, 256, 128]`, активация ELU) и сборка конфига PPO
- `device_utils.py` — выбор устройства и числа параллельных сред
- `environment/`, `scripts/`, `tests/` — окружение, вспомогательные скрипты, тесты
- `reward_curve.png` — график награды

## Запуск

Обучение (значения по умолчанию на GPU):

```bash
python3 train.py --num_envs 4096 --max_iters 1001 --exp_name my_run
```

Проверочный запуск на одну итерацию:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 train.py --exp_name lr2_params_check --max_iters 1 --num_envs 256
```

Запуск обученной политики:

```bash
python3 inference.py --checkpoint logs/<exp_name>/model_<N>.pt
```

Результаты обучения сохраняются в `logs/<exp_name>/`. Эта папка не входит в репозиторий (см. `.gitignore`).

## Параметры обучения (практика 2)

Параметры делятся на три группы: гиперпараметры алгоритма, параметры среды и параметры награды.

| Параметр | Где определён | Значение по умолчанию |
|---|---|---|
| `num_envs` | флаг `--num_envs` в `train.py`; выбор в `default_num_envs()` (`device_utils.py`) | 4096 на GPU, 64 на CPU |
| `max_iters` | флаг `--max_iters` в `train.py` | 1001 |
| `learning_rate` | `mujoco_playground/config/manipulation_params.py`, функция `rsl_rl_config` | 1e-3, `schedule = adaptive`, `desired_kl = 0.01` |
| `gripper_box` | `mujoco_playground/_src/manipulation/franka_emika_panda/pick.py`, `default_config()` | 4.0 |

Остальные параметры PPO: `num_steps_per_env = 40`, `num_learning_epochs = 4`, `num_mini_batches = 8`, `clip_param = 0.2`, `gamma = 0.97`, `lam = 0.95`, `entropy_coef = 0.01`. Параметры среды: `episode_length = 150`, `ctrl_dt = 0.02` с.

Веса награды по умолчанию: `gripper_box` 4.0, `box_target` 8.0, `no_floor_collision` 0.25, `robot_target_qpos` 0.3.

Вес награды можно переопределить в `train.py` до вызова `registry.load(...)`:

```python
env_cfg.reward_config.scales.gripper_box = 8.0   # по умолчанию 4.0
```

В репозитории эта строка не активна, поэтому обучение идёт с весами по умолчанию.

## Результаты

Основной запуск `my_first_run_02`: 1001 итерация PPO, 4096 параллельных сред, 164 003 840 шагов симуляции, около 201,7 мин (3 ч 20 мин) на GTX 1650. К последней итерации средняя награда за эпизод достигла 1410,39 при длине эпизода 150 шагов.

Компоненты награды в конце обучения: близость гриппера к кубу (`gripper_box`) 0,892, близость куба к цели (`box_target`) 0,731, отсутствие касаний пола (`no_floor_collision`) 0,991, выходов за границы нет (`out_of_bounds` = 0). Чекпоинты сохранялись каждые 50 итераций (`model_0.pt` … `model_1000.pt`).

![Кривая награды](reward_curve.png)

*Рисунок: средняя награда за эпизод по итерациям обучения.*