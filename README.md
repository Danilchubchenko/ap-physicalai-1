# ap-physicalai-1: обучение Franka Panda задаче PandaPickCube

Учебный проект по Physical AI (практики 1–2, МГТУ «Станкин»). Манипулятор Franka Emika Panda учится брать куб и переносить его в целевую точку с помощью обучения с подкреплением (алгоритм PPO, библиотека RSL-RL) в симуляторе MuJoCo Playground.

Проект сделан на основе курсового репозитория [Yandex-Practicum/ap-physicalai-1](https://github.com/Yandex-Practicum/ap-physicalai-1). Автор доработок: Чубченко Д.В., группа ИДБ-23-11.

## Окружение

- Запуск в Docker-контейнере `mujoco-sim` (Docker Desktop, WSL2), Windows 11
- GPU: NVIDIA GTX 1650 (4 ГБ)
- MuJoCo/MJX 3.5.0, JAX 0.6.2 (CUDA 12), PyTorch 2.14.1, RSL-RL 5.5.2, MuJoCo Playground 0.1.0

## Структура проекта

- `train.py` — запуск обучения (флаги `--gripper_box`, `--box_target`, `--lr` для экспериментов Практики 2)
- `inference.py` — запуск обученной политики
- `config.py` — архитектура сетей (`[512, 256, 128]`, активация ELU) и сборка конфига PPO
- `device_utils.py` — выбор устройства и числа параллельных сред
- `summarize_runs.py` — средние метрики по последним 10 итерациям из логов обучения
- `results.md` — результаты серии экспериментов Практики 2
- `environment/`, `scripts/`, `tests/` — окружение, вспомогательные скрипты, тесты
- `reward_curve.png` — график награды

## Запуск

Обучение (значения по умолчанию на GPU):

```bash
python3 train.py --num_envs 4096 --max_iters 1001 --exp_name my_run
```

Эксперименты Практики 2 (по одному изменённому параметру относительно baseline):

```bash
python3 train.py --num_envs 256 --max_iters 200 --exp_name lr2_baseline
python3 train.py --num_envs 256 --max_iters 200 --exp_name lr2_baseline_seed2 --seed 2
python3 train.py --num_envs 256 --max_iters 200 --exp_name lr2_gripper8_exp --gripper_box 8.0
python3 train.py --num_envs 256 --max_iters 200 --exp_name lr2_lr0003 --lr 0.0003
python3 train.py --num_envs 256 --max_iters 200 --exp_name lr2_box_target12 --box_target 12.0
```

Запуск обученной политики:

```bash
python3 inference.py --checkpoint logs/<exp_name>/model_<N>.pt
```

Результаты обучения сохраняются в `logs/<exp_name>/`. Эта папка не входит в репозиторий (см. `.gitignore`).

## Параметры обучения (практика 2)

| Параметр | Где определён | Значение по умолчанию |
|---|---|---|
| `num_envs` | флаг `--num_envs` в `train.py`; выбор в `default_num_envs()` (`device_utils.py`) | 4096 на GPU, 64 на CPU |
| `max_iters` | флаг `--max_iters` в `train.py` | 1001 |
| `learning_rate` | `mujoco_playground/config/manipulation_params.py`, функция `rsl_rl_config` (строка 241); переопределяется флагом `--lr` | 1e-3, `schedule = adaptive`, `desired_kl = 0.01` |
| `gripper_box` | `mujoco_playground/_src/manipulation/franka_emika_panda/pick.py`, `default_config()` (строка 41); переопределяется флагом `--gripper_box` | 4.0 |
| `box_target` | там же; переопределяется флагом `--box_target` | 8.0 |

Остальные веса награды: `no_floor_collision` 0.25, `robot_target_qpos` 0.3. Остальные параметры PPO: `num_steps_per_env = 40`, `num_learning_epochs = 4`, `num_mini_batches = 8`, `clip_param = 0.2`, `gamma = 0.97`, `lam = 0.95`, `entropy_coef = 0.01`. Параметры среды: `episode_length = 150`, `ctrl_dt = 0.02` с.

## Результаты

Длинный запуск `my_first_run_02`: 1001 итерация PPO, 4096 параллельных сред, 164 003 840 шагов симуляции, около 201,7 мин (3 ч 20 мин) на GTX 1650. К последней итерации средняя награда за эпизод достигла 1410,39 при длине эпизода 150 шагов. Компоненты награды в конце: `gripper_box` 0,892, `box_target` 0,731, `no_floor_collision` 0,991, `out_of_bounds` = 0.

![Кривая награды](reward_curve.png)

*Рисунок: средняя награда за эпизод по итерациям обучения.*

### Серия экспериментов Практики 2

Короткие запуски (256 сред, 200 итераций), среднее по последним 10 итерациям. Подробности, гипотезы и анализ — в [results.md](results.md).

| Запуск | Seed | Что изменено | box_target | gripper_box | no_floor_collision |
|---|---|---|---|---|---|
| lr2_baseline | 1 | контроль | 0,030 | 0,665 | 0,769 |
| lr2_baseline_seed2 | 2 | повтор контроля | 0,029 | 0,700 | 0,847 |
| lr2_gripper8_exp | 1 | gripper_box 4,0 → 8,0 | 0,027 | 0,685 | 0,173 |
| lr2_lr0003 | 1 | learning_rate 1e-3 → 3e-4 | 0,031 | 0,661 | 0,160 |
| lr2_box_target12 | 1 | box_target 8,0 → 12,0 | 0,031 | 0,653 | 0,238 |

На бюджете 256 сред × 200 итераций ни один вариант не улучшил перенос куба (`box_target` около 0,03); различия по `gripper_box` и `Mean reward` сопоставимы с разбросом между seed.