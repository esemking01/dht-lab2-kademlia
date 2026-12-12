"""Общие части симулятора: конфигурация, модель сети, расписание отказов, нагрузка."""
import os
import random

import numpy as np
import yaml


def load_config(path):
    """Читает YAML-конфиг; поле include подтягивает базовый конфиг."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "include" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("include"))
        base = load_config(base_path)
        base.update(cfg)
        cfg = base
    return cfg


class Network:
    """Физическая модель: координаты узлов и задержки каналов (мс)."""

    def __init__(self, cfg, rng):
        n = cfg["network"]["nodes"]
        area = cfg["network"]["area"]
        self.n = n
        self.coords = rng.uniform(0, area, size=(n, 2))
        d = np.sqrt(((self.coords[:, None, :] - self.coords[None, :, :]) ** 2).sum(-1))
        self.lat_ms = (cfg["network"]["lat_base_ms"] + d / cfg["network"]["lat_per_ms"]).astype(np.float64)
        np.fill_diagonal(self.lat_ms, 0.0)
        self.alive = np.ones(n, dtype=bool)

    def rtt_s(self, a, b):
        return 2.0 * self.lat_ms[a, b] / 1000.0

    def oneway_s(self, a, b):
        return self.lat_ms[a, b] / 1000.0


def churn_schedule(cfg, rng):
    """Возвращает (начальное состояние узлов, список событий (t, node, up))."""
    n = cfg["network"]["nodes"]
    T = cfg["workload"]["duration_s"]
    init_alive = np.ones(n, dtype=bool)
    events = []
    if cfg.get("churn_enabled"):
        mean_up = cfg["churn"]["mean_session_s"]
        f = cfg["churn"]["offline_fraction"]
        mean_down = mean_up * f / (1.0 - f)
        for v in range(n):
            up = rng.random() >= f  # стационарное начальное состояние
            init_alive[v] = up
            # остаточное время (экспоненциальное распределение без памяти)
            t = rng.exponential(mean_up if up else mean_down)
            while t < T:
                up = not up
                events.append((t, v, up))
                t += rng.exponential(mean_up if up else mean_down)
    if cfg.get("mass_failure_enabled"):
        tm = cfg["mass_failure"]["time_s"]
        frac = cfg["mass_failure"]["fraction"]
        # состояние узлов в момент tm
        state = init_alive.copy()
        for t, v, up in sorted(events):
            if t >= tm:
                break
            state[v] = up
        alive_at = np.flatnonzero(state)
        k = int(round(frac * len(alive_at)))
        victims = set(rng.choice(alive_at, size=k, replace=False).tolist())
        # жертвы уходят навсегда: убираем их последующие события
        events = [e for e in events if not (e[1] in victims and e[0] >= tm)]
        events += [(tm, v, False) for v in victims]
    events.sort()
    return init_alive, events


def make_workload(cfg, rng):
    """Поток запросов: (время, индекс ключа, u) — u выбирает узел-инициатор среди живых."""
    q = cfg["workload"]["queries"]
    T = cfg["workload"]["duration_s"]
    times = np.sort(rng.uniform(0, T, size=q))
    keys = rng.integers(0, cfg["workload"]["keys"], size=q)
    us = rng.random(size=q)
    return list(zip(times.tolist(), keys.tolist(), us.tolist()))


def run(cfg, algo_cls, out_prefix=None):
    """Главный цикл дискретного моделирования с шагом 1 с."""
    seed = cfg["seed"]
    rng_net = np.random.default_rng(seed)
    net = Network(cfg, rng_net)
    init_alive, events = churn_schedule(cfg, np.random.default_rng(seed + 1))
    workload = make_workload(cfg, np.random.default_rng(seed + 2))
    net.alive[:] = init_alive

    algo = algo_cls(cfg, net, random.Random(seed + 3))
    algo.bootstrap()  # построение сети до начала измерений

    T = cfg["workload"]["duration_s"]
    maint = np.zeros(T)
    alive_count = np.zeros(T)
    records = []
    ei = 0
    wi = 0
    for t in range(T):
        while ei < len(events) and events[ei][0] < t + 1:
            te, v, up = events[ei]
            if up and not net.alive[v]:
                net.alive[v] = True
                algo.on_join(v, te)
            elif not up and net.alive[v]:
                net.alive[v] = False
                algo.on_leave(v, te)
            ei += 1
        algo.tick(t)
        while wi < len(workload) and workload[wi][0] < t + 1:
            tq, key, u = workload[wi]
            alive_nodes = np.flatnonzero(net.alive)
            src = int(alive_nodes[min(int(u * len(alive_nodes)), len(alive_nodes) - 1)])
            r = algo.lookup(src, key, tq)
            r["t"] = tq
            records.append(r)
            wi += 1
        maint[t] = algo.pop_maintenance()
        alive_count[t] = net.alive.sum()
    summary = algo.final_stats()
    return records, maint, alive_count, summary
