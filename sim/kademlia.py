"""Модель Kademlia: XOR-метрика, k-корзины, итеративный параллельный поиск (alpha)."""
import random


class Kademlia:
    name = "Kademlia"

    def __init__(self, cfg, net, rnd: random.Random):
        kc = cfg["kademlia"]
        self.cfg = cfg
        self.net = net
        self.rnd = rnd
        self.k = kc["k"]
        self.alpha = kc["alpha"]
        self.bits = kc["id_bits"]
        self.refresh_interval = kc["refresh_interval_s"]
        self.refresh_check = kc["refresh_check_s"]
        self.rpc_timeout = cfg["timeouts"]["rpc_timeout_s"]
        self.lookup_timeout = cfg["timeouts"]["lookup_timeout_s"]
        n = net.n
        self.ids = [rnd.getrandbits(self.bits) for _ in range(n)]
        self.keys = [rnd.getrandbits(self.bits) for _ in range(cfg["workload"]["keys"])]
        self.buckets = [dict() for _ in range(n)]   # индекс корзины -> список контактов (LRU в конце)
        self.repl = [dict() for _ in range(n)]      # кэш замен
        self.touch = [dict() for _ in range(n)]     # индекс корзины -> время последнего поиска
        self.refs = [set() for _ in range(n)]       # у каких узлов узел записан в таблице
        self.store = [set() for _ in range(n)]      # индексы ключей, хранимых узлом
        self.maint_msgs = 0
        self.stale_start = {}                       # (владелец, мёртвый контакт) -> время ухода
        self.stale_durations = []                   # время жизни устаревших записей
        self.now = 0.0

    # ---------- таблица маршрутизации ----------
    def bidx(self, a_id, b_id):
        return (a_id ^ b_id).bit_length() - 1

    def update(self, owner, c):
        if c == owner:
            return
        i = self.bidx(self.ids[owner], self.ids[c])
        b = self.buckets[owner].setdefault(i, [])
        if c in b:
            b.remove(c)
            b.append(c)
        elif len(b) < self.k:
            b.append(c)
            self.refs[c].add(owner)
        else:
            r = self.repl[owner].setdefault(i, [])
            if c in r:
                r.remove(c)
            r.append(c)
            if len(r) > self.k:
                r.pop(0)

    def remove(self, owner, c):
        i = self.bidx(self.ids[owner], self.ids[c])
        b = self.buckets[owner].get(i)
        if b and c in b:
            b.remove(c)
            self.refs[c].discard(owner)
            key = (owner, c)
            if key in self.stale_start:
                self.stale_durations.append(self.now - self.stale_start.pop(key))
            r = self.repl[owner].get(i)
            while r:
                cand = r.pop()
                if cand != c and cand not in b:
                    b.append(cand)
                    self.refs[cand].add(owner)
                    break

    def contacts(self, owner):
        out = []
        for b in self.buckets[owner].values():
            out.extend(b)
        return out

    def closest(self, owner, target, n):
        cs = self.contacts(owner)
        cs.sort(key=lambda c: self.ids[c] ^ target)
        return cs[:n]

    # ---------- итеративный поиск ----------
    def iterative(self, src, target, key_idx=None, maint=False):
        """FIND_NODE (key_idx=None) или FIND_VALUE. Возвращает статистику поиска."""
        alive = self.net.alive
        ids = self.ids
        i = self.bidx(ids[src], target) if target != ids[src] else 0
        self.touch[src][i] = self.now
        if key_idx is not None and key_idx in self.store[src]:
            return dict(success=True, hops=0, latency=0.0, msgs=0)
        short = {c: ids[c] ^ target for c in self.closest(src, target, self.k)}
        queried = set()
        failed = set()
        msgs = 0
        rounds = 0
        latency = 0.0
        found = False
        while True:
            top = sorted((c for c in short if c not in failed), key=short.get)[: self.k]
            cand = [c for c in top if c not in queried][: self.alpha]
            if not cand:
                break
            rounds += 1
            rtts = []
            dead_seen = False
            for c in cand:
                queried.add(c)
                msgs += 1
                if alive[c]:
                    msgs += 1
                    rtts.append(self.net.rtt_s(src, c))
                    self.update(src, c)
                    self.update(c, src)
                    if key_idx is not None and key_idx in self.store[c]:
                        found = True
                        continue
                    for x in self.closest(c, target, self.k):
                        if x != src and x not in short:
                            short[x] = ids[x] ^ target
                else:
                    dead_seen = True
                    failed.add(c)
                    self.remove(src, c)
            # раунд ждёт ответов; если был недоступный узел — ждём тайм-аут RPC
            rt = max(rtts) if rtts else 0.0
            if dead_seen:
                rt = max(rt, self.rpc_timeout)
            latency += rt
            if found:
                break
            if latency > self.lookup_timeout or rounds > 40:
                break
        if maint:
            self.maint_msgs += msgs
        success = found if key_idx is not None else True
        if latency > self.lookup_timeout:
            success = False
        return dict(success=success, hops=rounds, latency=latency, msgs=msgs, found_nodes=short)

    def random_id_in_bucket(self, owner, i):
        return self.ids[owner] ^ ((1 << i) | self.rnd.getrandbits(i) if i > 0 else 1)

    # ---------- жизненный цикл узлов ----------
    def join(self, x, initial=False):
        alive_nodes = [v for v in range(self.net.n) if self.net.alive[v] and v != x and self.buckets[v]] \
            if not initial else self._joined
        if not alive_nodes:
            return
        b = self.rnd.choice(alive_nodes)
        self.update(x, b)
        self.update(b, x)
        if not initial:
            self.maint_msgs += 2
        self.iterative(x, self.ids[x], maint=not initial)
        cl = self.closest(x, self.ids[x], 1)
        lo = self.bidx(self.ids[x], self.ids[cl[0]]) + 1 if cl else 0
        for i in range(max(lo, self.bits - 16), self.bits):
            self.iterative(x, self.random_id_in_bucket(x, i), maint=not initial)
        # передача ключей, для которых новый узел ближе соседей
        for n in self.closest(x, self.ids[x], self.k):
            if not self.net.alive[n]:
                continue
            for kidx in self.store[n]:
                kid = self.keys[kidx]
                if (self.ids[x] ^ kid) < (self.ids[n] ^ kid) and kidx not in self.store[x]:
                    self.store[x].add(kidx)
                    if not initial:
                        self.maint_msgs += 1

    def bootstrap(self):
        self._joined = []
        # сеть строится, когда все узлы ещё в сети; затем начальные офлайн-узлы уходят
        saved_alive = self.net.alive.copy()
        self.net.alive[:] = True
        order = list(range(self.net.n))
        self.rnd.shuffle(order)
        for v in order:
            if self._joined:
                self.join(v, initial=True)
            self._joined.append(v)
        # начальное размещение данных: каждый ключ на k ближайших узлах
        for kidx, kid in enumerate(self.keys):
            near = sorted(range(self.net.n), key=lambda v: self.ids[v] ^ kid)[: self.k]
            for v in near:
                self.store[v].add(kidx)
        # узлы, офлайн в начальный момент, не активны
        self.net.alive[:] = saved_alive
        for v in range(self.net.n):
            if not self.net.alive[v]:
                self.on_leave(v, 0.0)
        for v in range(self.net.n):
            for i in self.buckets[v]:
                self.touch[v][i] = 0.0

    def on_leave(self, v, t):
        self.now = t
        for owner in self.refs[v]:
            self.stale_start[(owner, v)] = t

    def on_join(self, v, t):
        self.now = t
        # повторно вошедший узел: записи о нём снова корректны
        for owner in list(self.refs[v]):
            key = (owner, v)
            if key in self.stale_start:
                self.stale_durations.append(t - self.stale_start.pop(key))
        # узел входит с пустой таблицей (данные на диске сохраняются)
        for c in self.contacts(v):
            self.refs[c].discard(v)
        self.buckets[v] = {}
        self.repl[v] = {}
        self.touch[v] = {}
        self.join(v)
        for i in self.buckets[v]:
            self.touch[v][i] = t

    def tick(self, t):
        self.now = float(t)
        if t % self.refresh_check:
            return
        for v in range(self.net.n):
            if not self.net.alive[v]:
                continue
            for i in list(self.buckets[v].keys()):
                if t - self.touch[v].get(i, 0.0) >= self.refresh_interval:
                    self.iterative(v, self.random_id_in_bucket(v, i), maint=True)
                    self.touch[v][i] = t

    def lookup(self, src, key_idx, t):
        self.now = t
        r = self.iterative(src, self.keys[key_idx], key_idx=key_idx)
        r.pop("found_nodes", None)
        return r

    def pop_maintenance(self):
        m = self.maint_msgs
        self.maint_msgs = 0
        return m

    def state_sizes(self):
        return [len(self.contacts(v)) for v in range(self.net.n) if self.net.alive[v]]

    def final_stats(self):
        return dict(state_size=self.state_sizes(), stale_durations=self.stale_durations)
