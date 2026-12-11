# Dynamic Task Placement for Smart Cities using LLM-Guided PPO

Vertically Integrated Project (VIP), Semester V, Group T5: Load Balancing in Fog–Cloud Systems
School of Technology Management & Engineering, SVKM's NMIMS, Navi Mumbai

| SAP ID | Name |
|---|---|
| 70022400091 | K Barath Kumar |
| 70022400362 | Mahek Agrawal |
| 70022400363 | Yash Maurya |

Mentor: Prof. Variza Negi

## What this project does

A smart city produces computing tasks all day, such as accident alerts, traffic signal updates, video analytics and daily reports. Each task must run somewhere: on a small edge server near the road, on a fog node, or in the cloud. Urgent tasks have very short deadlines, so the choice matters.

We train a reinforcement learning agent (PPO) to make this choice for every task. The city is simulated with 5 edge servers, 2 fog nodes and 1 cloud server, and its workload follows **real Los Angeles traffic** from the METR-LA dataset (207 road sensors).

During training only, an **LLM coach** reads the city's situation as plain English, scores how healthy it is, and adds that score to the agent's reward using potential-based reward shaping (Ng et al., 1999). After training, the agent decides on its own, so there is no LLM cost when the system runs.

![System architecture](figures/system_architecture.png)

## Results (rush hour, unseen test days, mean of 5 runs)

| Method | Tasks on time | Urgent tasks on time | Energy per task | Load with 90% on time |
|---|---|---|---|---|
| Fixed rules | 52.5% | 26.4% | 1.20 J | below 0.5x |
| Round-robin | 44.8% | 31.0% | 1.02 J | below 0.5x |
| Least-loaded | 79.5% | 66.1% | 1.24 J | 0.5x |
| Greedy | 91.6% | 86.1% | 1.26 J | 1.1x |
| DQN | 97.9% | 99.97% | 1.02 J | 2.8x |
| PPO | 96.6% | 99.6% | 0.98 J | 2.4x |
| **LLM-PPO** | **95.7%** | **99.8%** | **0.96 J** | **2.6x** |
| LLM-PPO, tuned | 97.3% | 99.9% | 1.00 J | 2.7x |

- LLM-PPO uses the least energy of all methods, 24% less than Greedy.
- The learning agents send most work to the fog tier, which fixed rules never use.
- In the busiest test hour (7 June 2012, 5:15 to 6:15 PM), fixed rules finished 38.3% of tasks on time and LLM-PPO finished 93.0%.

Notes on the table:
- "Least-loaded" is called *Greedy min-load* in the code, and "Greedy" is *Greedy earliest-finish*.
- Energy here is for rush hour. Averages over all four scenarios are in `results/summary_overall.csv`.
- The last column comes from our stress test (see `figures/stress_test.png`).

The same numbers are in [`results/rush_hour_results.csv`](results/rush_hour_results.csv) and [`results/summary_by_scenario.csv`](results/summary_by_scenario.csv).

![Tasks on time](figures/on_time_rush_hour.png)

## Repository contents

| Folder | What is inside |
|---|---|
| `smartcity/` | The simulator, baselines, LLM coach and PPO agent (code map below) |
| `scripts/` | Training, evaluation, plots, prototype and LLM checks |
| `demo/` | **Edge Dispatch**, our web prototype. Open `demo/index.html` in a browser |
| `results/` | All evaluation results (CSV and JSON), trained models and figures |
| `posters/` | REL Symposium 2026 poster (A1) and HITA 2026 poster (3 x 2 ft) |
| `figures/` | The figures used in the posters |
| `data/` | METR-LA sensor locations. The speed file is downloaded by a script |
| `docs/` | Semester V project report and the research papers we build on |

## How to run (laptop, CPU only)

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                         # downloads METR-LA (57 MB) into data/
python scripts/train.py --method ppo --seed 0          # PPO with our hand-crafted reward (about 3 min)
python scripts/train.py --method llm_ppo --seed 0      # LLM-PPO with the surrogate evaluator (about 3 min)
python scripts/evaluate.py --episodes 20               # all methods, 4 scenarios, unseen days (about 30 min)
python scripts/make_plots.py                           # figures into results/figures/
python scripts/make_demo.py                            # builds the prototype, then open demo/index.html
```

Extra experiments:

```bash
python scripts/train.py --method dqn --seed 0                  # DQN baseline
python scripts/train.py --method llm_ppo --reward v2 --seed 0  # tuned reward
bash scripts/eval_all.sh 50                                    # 50 unseen hours per scenario
python scripts/results_summary.py && python scripts/make_plots.py
```

To use a real LLM coach instead of the surrogate, install [Ollama](https://ollama.com/download), run `ollama pull llama3.2:3b`, then `python scripts/llm_check.py`.

## Code map

| File | What it does |
|---|---|
| `smartcity/traffic.py` | Loads METR-LA, groups 207 sensors into 5 zones, builds the 4 scenarios and the train/test split by date |
| `smartcity/env.py` | **SmartCityEnv** (Gymnasium): queues, network delay, energy model, task types and deadlines |
| `smartcity/text.py` | Turns the 36-number state into an English description for the LLM |
| `smartcity/evaluators.py` | The LLM coach (Ollama, 3 prompt styles) and a surrogate evaluator with the same rubric |
| `smartcity/shaping.py` | Score cache, potential-based reward shaping wrapper and episode logger |
| `smartcity/baselines.py` | Fixed rules, round-robin, greedy min-load and greedy earliest-finish |
| `smartcity/agents.py` | PPO and DQN training (Stable-Baselines3) and evaluation |

**Surrogate evaluator:** the large experiment runs used a deterministic evaluator that follows the same scoring rubric as the LLM prompt, because the machine that ran them had no Ollama. `scripts/llm_check.py` measures how closely the real LLM agrees with it.

## Data

We use **METR-LA**: traffic speed readings from 207 loop detectors on Los Angeles County highways, every 5 minutes, from 1 March 2012 to 27 June 2012 (34,272 time steps). It was released by Li et al. with the DCRNN paper (ICLR 2018).

- `data/graph_sensor_locations.csv` is included here. We group the 207 sensors into 5 city zones (Encino, Studio City, Griffith Park, Silver Lake and Eagle Rock) with k-means on their GPS positions.
- The speed file `metr-la.h5` (about 57 MB) is not stored here. Run `python scripts/prepare_data.py` to download it into `data/`.
- The first 80% of dates are used for training and the last 20% (unseen days) for all reported results.

## Method in short

1. **Real traffic:** METR-LA sensors grouped into 5 zones. Zone traffic sets how many tasks arrive and how busy each edge server is.
2. **Simulated city:** 5 edge servers (1x speed, 12 W), 2 fog nodes (2x, 45 W), 1 cloud (8x, 150 W). One episode is one real hour of traffic, with 600 tasks.
3. **Task types:** accident alert (50 ms deadline), signal control (100 ms), video analytics (0.5 s), daily report (5 s).
4. **Agent:** PPO from Stable-Baselines3. It sees 36 numbers about the city and picks 1 of 8 servers. Trained for 200,000 steps, 5 runs.
5. **Reward:** rewards finishing on time and penalises delay, lateness, energy use and overloaded servers.
6. **LLM coach:** turns the state into text, scores it from -1 to +1 (with a cache of past scores), and adds the score as a shaping bonus during training.

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
2. A. Y. Ng, D. Harada, and S. Russell, "Policy invariance under reward transformations: Theory and application to reward shaping," in Proc. ICML, 1999, pp. 278–287.
3. Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in Proc. ICLR, 2018.
4. A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations," JMLR, vol. 22, no. 268, pp. 1–8, 2021.

The full list of papers is in [`docs/Research_Papers_Referred.docx`](docs/Research_Papers_Referred.docx).
