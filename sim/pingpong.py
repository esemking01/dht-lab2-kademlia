"""Базовый алгоритм ping-pong: неструктурированный оверлей (неориентированный граф),
поиск лавинной рассылкой запроса (ping) с TTL, ответ (pong) идёт обратно по пути запроса.
Поддержка соседей — периодические keepalive ping/pong."""
import random

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class PingPong:
    name = "Ping-pong"

    def __init__(self, cfg, net, rnd: random.Random):
        pc = cfg["pingpong"]
        self.cfg = cfg
        self.net = net
        self.rnd = rnd
        self.links_per_join = pc["links_per_join"]
        self.min_degree = pc["min_degree"]
        self.ttl = pc["ttl"]
        self.ka = pc["keepalive_s"]
        self.lookup_timeout = cfg["timeouts"]["lookup_timeout_s"]
        n = net.n
        self.adj = [set() for _ in range(n)]
        self.holders = []
        for _ in range(cfg["workload"]["keys"]):
            self.holders.append(np.array(rnd.sample(range(n), pc["replicas"])))
        self.ka_phase = [rnd.uniform(0, self.ka) for _ in range(n)]
        self.next_ka = list(self.ka_phase)
        self.maint_msgs = 0
        self.dirty = True
        self.stale_start = {}
        self.stale_durations = []
        self.now = 0.0

    def connect(self, a, b):
        if a != b and b not in self.adj[a]:
            self.adj[a].add(b)
            self.adj[b].add(a)
            self.dirty = True
            return True
        return False

    def random_alive(self, exclude):
        while True:
            v = self.rnd.randrange(self.net.n)
            if self.net.alive[v] and v not in exclude:
                return v

    def join(self, v, initial=False):
        need = self.links_per_join
        tries = 0
        while len(self.adj[v]) < need and tries < 50:
            u = self.random_alive({v})
            if self.connect(v, u) and not initial:
                self.maint_msgs += 2  # CONNECT / OK
            tries += 1

    def bootstrap(self):
        for v in range(self.net.n):
            if self.net.alive[v]:
                self.join(v, initial=True)

    def on_leave(self, v, t):
        self.now = t
        for u in self.adj[v]:
            self.stale_start[(u, v)] = t
        self.dirty = True

    def on_join(self, v, t):
        self.now = t
        # старые связи узла потеряны; соседи, ещё не заметившие ухода, держат устаревшие записи
        for u in list(self.adj[v]):
            key = (u, v)
            if key in self.stale_start:
                self.stale_durations.append(t - self.stale_start.pop(key))
            self.adj[u].discard(v)
        self.adj[v] = set()
        self.join(v)
        self.next_ka[v] = t + self.ka
        self.dirty = True

    def tick(self, t):
        self.now = float(t)
        alive = self.net.alive
        for v in range(self.net.n):
            if not alive[v] or self.next_ka[v] > t:
                continue
            self.next_ka[v] += self.ka
            if self.next_ka[v] <= t:
                self.next_ka[v] = t + self.ka
            for u in list(self.adj[v]):
                self.maint_msgs += 1          # ping
                if alive[u]:
                    self.maint_msgs += 1      # pong
                else:
                    self.adj[v].discard(u)
                    self.adj[u].discard(v)
                    key = (v, u)
                    if key in self.stale_start:
                        self.stale_durations.append(t - self.stale_start.pop(key))
                    self.dirty = True
            if len(self.adj[v]) < self.min_degree:
                self.join(v)

    def _rebuild(self):
        n = self.net.n
        alive = self.net.alive
        rows, cols, w = [], [], []
        for v in range(n):
            if not alive[v]:
                continue
            for u in self.adj[v]:
                if alive[u]:
                    rows.append(v)
                    cols.append(u)
                    w.append(self.net.lat_ms[v, u])
        self.g_lat = csr_matrix((w, (rows, cols)), shape=(n, n))
        self.g_hop = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        self.deg_all = np.array([len(self.adj[v]) for v in range(n)])
        self.dirty = False

    def lookup(self, src, key_idx, t):
        self.now = t
        hold = self.holders[key_idx]
        if src in hold:
            return dict(success=True, hops=0, latency=0.0, msgs=0)
        if self.dirty:
            self._rebuild()
        hop = dijkstra(self.g_hop, indices=src, unweighted=True, limit=self.ttl)
        # число сообщений запроса: каждый узел в зоне TTL пересылает всем соседям, кроме отправителя
        inside = np.isfinite(hop) & (hop < self.ttl)
        q_msgs = int(self.deg_all[inside].sum() - (inside.sum() - 1))
        alive_h = [h for h in hold if self.net.alive[h] and np.isfinite(hop[h])]
        if not alive_h:
            return dict(success=False, hops=None, latency=None, msgs=q_msgs)
        lat = dijkstra(self.g_lat, indices=src)
        pong_msgs = int(sum(hop[h] for h in alive_h))
        best = min(alive_h, key=lambda h: lat[h])
        latency = 2.0 * lat[best] / 1000.0
        ok = latency <= self.lookup_timeout
        return dict(success=ok, hops=int(hop[best]), latency=latency if ok else None,
                    msgs=q_msgs + pong_msgs)

    def pop_maintenance(self):
        m = self.maint_msgs
        self.maint_msgs = 0
        return m

    def final_stats(self):
        sizes = [len(self.adj[v]) for v in range(self.net.n) if self.net.alive[v]]
        return dict(state_size=sizes, stale_durations=self.stale_durations)
