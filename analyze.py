"""Анализ результатов: таблицы метрик и графики. python analyze.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPS = [("exp1_stable", "Эксп. 1: стабильная сеть"),
        ("exp2_churn", "Эксп. 2: churn 8%"),
        ("exp3_mass", "Эксп. 3: churn + отказ 8%")]
ALGOS = [("kademlia", "Kademlia"), ("pingpong", "Ping-pong")]
COL = {"kademlia": "#257de0", "pingpong": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAIL_T = 900  # время массового отказа

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(e, a):
    df = pd.read_csv(f"results/{e}_{a}_lookups.csv")
    tl = pd.read_csv(f"results/{e}_{a}_timeline.csv")
    with open(f"results/{e}_{a}_summary.json") as f:
        sm = json.load(f)
    return df, tl, sm


def series(df, tl, win=30):
    df = df.copy()
    df["w"] = (df.t // win).astype(int) * win
    g = df.groupby("w").agg(success=("success", "mean"), latency=("latency", "mean"),
                            hops=("hops", "mean"), msgs=("msgs", "mean"))
    tl = tl.copy()
    tl["w"] = (tl.t // win).astype(int) * win
    m = tl.groupby("w").agg(maint=("maint_msgs", "sum"), alive=("alive", "sum"))
    g["maint"] = m.maint / m.alive  # сообщений на узел в секунду
    return g


def recovery_time(df, tl, t_fail=FAIL_T, win=30):
    """Время возврата к доаварийному уровню (успех и задержка, скользящее окно 60 с)."""
    g = series(df, tl, win)
    base = g[(g.index >= t_fail - 300) & (g.index < t_fail)]
    s0, l0 = base.success.mean(), base.latency.mean()
    after = g[g.index >= t_fail].rolling(2).mean().dropna()
    for w, row in after.iterrows():
        if row.success >= s0 - 0.005 and row.latency <= l0 * 1.10:
            return w + win - t_fail, s0, l0
    return float("nan"), s0, l0


def main():
    rows = []
    data = {}
    for e, _ in EXPS:
        for a, an in ALGOS:
            df, tl, sm = load(e, a)
            data[(e, a)] = (df, tl, sm)
            ok = df[df.success]
            r = dict(exp=e, algo=an, lookups=len(df),
                     success_pct=100 * df.success.mean(),
                     hops_mean=ok.hops.mean(), hops_std=ok.hops.std(), hops_median=ok.hops.median(),
                     lat_ms_mean=1000 * ok.latency.mean(), lat_ms_std=1000 * ok.latency.std(),
                     lat_ms_p95=1000 * ok.latency.quantile(0.95),
                     msgs_mean=ok.msgs.mean(), msgs_std=ok.msgs.std(),
                     state_mean=np.mean(sm["state_size"]), state_std=np.std(sm["state_size"]),
                     maint_per_node_s=tl.maint_msgs.sum() / tl.alive.sum(),
                     stale_mean_s=np.mean(sm["stale_durations"]) if sm["stale_durations"] else np.nan,
                     stale_median_s=np.median(sm["stale_durations"]) if sm["stale_durations"] else np.nan)
            if e == "exp3_mass":
                rt, s0, l0 = recovery_time(df, tl)
                r["recovery_s"] = rt
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv("results/metrics_summary.csv", index=False)
    print(res.round(3).to_string())

    # ---------- рис.: эксп. 1, средние значения ----------
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
    e1 = res[res.exp == "exp1_stable"].set_index("algo")
    items = [("hops_mean", "hops_std", "Хопы, шт."), ("lat_ms_mean", "lat_ms_std", "Задержка, мс"),
             ("msgs_mean", "msgs_std", "Сообщений на поиск\n(лог. шкала)"), ("state_mean", "state_std", "Записей в таблице")]
    for ax, (m, s, title) in zip(axs, items):
        names = [an for _, an in ALGOS]
        vals = [e1.loc[n, m] for n in names]
        errs = [e1.loc[n, s] for n in names]
        ax.bar(names, vals, yerr=errs, color=[COL[a] for a, _ in ALGOS], width=0.55,
               error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for i, v in enumerate(vals):
            ax.annotate(f"{v:,.1f}".replace(",", " "), (i, v), textcoords="offset points",
                        xytext=(0, 3), ha="center", color=INK, fontsize=9)
        if m == "msgs_mean":
            ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.savefig("figures/fig_exp1_means.png")
    plt.close(fig)

    # ---------- рис.: распределение хопов ----------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, (e, et) in zip(axs, EXPS):
        for j, (a, an) in enumerate(ALGOS):
            ok = data[(e, a)][0]
            ok = ok[ok.success]
            vc = ok.hops.value_counts(normalize=True).sort_index()
            ax.bar(vc.index + (j - 0.5) * 0.4, 100 * vc.values, width=0.38, color=COL[a], label=an)
        ax.set_title(et, color=INK, fontsize=10)
        ax.set_xlabel("Число хопов")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Доля поисков, %")
    axs[0].legend()
    fig.savefig("figures/fig_hops_dist.png")
    plt.close(fig)

    # ---------- рис.: boxplot задержки и сообщений ----------
    for metric, scale, ylabel, fname, log in [
            ("latency", 1000, "Задержка поиска, мс", "fig_latency_box.png", False),
            ("msgs", 1, "Сообщений на один поиск (лог. шкала)", "fig_msgs_box.png", True)]:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        pos, vals, cols = [], [], []
        for i, (e, et) in enumerate(EXPS):
            for j, (a, an) in enumerate(ALGOS):
                ok = data[(e, a)][0]
                ok = ok[ok.success & (ok.hops > 0)]
                vals.append(ok[metric].values * scale)
                pos.append(i * 3 + j)
                cols.append(COL[a])
        bp = ax.boxplot(vals, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2),
                        capprops=dict(color=INK2))
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c)
            p.set_edgecolor(c)
            p.set_alpha(0.85)
        ax.set_xticks([i * 3 + 0.5 for i in range(3)])
        ax.set_xticklabels([et for _, et in EXPS])
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[a]) for a, _ in ALGOS],
                  labels=[an for _, an in ALGOS], loc="upper left")
        fig.savefig(f"figures/{fname}")
        plt.close(fig)

    # ---------- рис.: успех и стоимость поддержки по экспериментам ----------
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    x = np.arange(3)
    for j, (a, an) in enumerate(ALGOS):
        sub = res[res.algo == an].set_index("exp").loc[[e for e, _ in EXPS]]
        axs[0].bar(x + (j - 0.5) * 0.38, sub.success_pct, width=0.36, color=COL[a], label=an)
        axs[1].bar(x + (j - 0.5) * 0.38, sub.maint_per_node_s, width=0.36, color=COL[a], label=an)
        for xi, v in zip(x, sub.success_pct):
            axs[0].annotate(f"{v:.2f}", (xi + (j - 0.5) * 0.38, v), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8, color=INK)
        for xi, v in zip(x, sub.maint_per_node_s):
            axs[1].annotate(f"{v:.2f}", (xi + (j - 0.5) * 0.38, v), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8, color=INK)
    axs[0].set_ylim(98.5, 100.2)
    axs[0].set_ylabel("Успешных поисков, %")
    axs[1].set_ylabel("Служебных сообщений\nна узел в секунду")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([et for _, et in EXPS], fontsize=8)
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig("figures/fig_success_maint.png")
    plt.close(fig)

    # ---------- рис.: метрики во времени (эксп. 2 и 3) ----------
    for e, et in EXPS:
        fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        for a, an in ALGOS:
            df, tl, _ = data[(e, a)]
            g = series(df, tl)
            tm = (g.index + 15) / 60
            axs[0].plot(tm, 100 * g.success, color=COL[a], lw=2, label=an)
            axs[1].plot(tm, 1000 * g.latency, color=COL[a], lw=2)
            axs[2].plot(tm, g.hops, color=COL[a], lw=2)
            axs[3].plot(tm, g.maint, color=COL[a], lw=2)
        axs[0].set_ylabel("Успех, %")
        axs[1].set_ylabel("Задержка, мс")
        axs[2].set_ylabel("Хопы")
        axs[3].set_ylabel("Служебных\nсообщ./узел/с")
        axs[3].set_xlabel("Время моделирования, мин (окно 30 с)")
        axs[0].legend(loc="lower right", ncol=2)
        if e == "exp3_mass":
            for ax in axs:
                ax.axvline(FAIL_T / 60, color=INK2, lw=1, ls="--")
            axs[0].annotate("отказ 8% узлов", (FAIL_T / 60, axs[0].get_ylim()[0]), xytext=(4, 4),
                            textcoords="offset points", color=INK2, fontsize=9)
        fig.align_ylabels(axs)
        fig.savefig(f"figures/fig_time_{e}.png")
        plt.close(fig)

    # ---------- рис.: время жизни устаревших записей (эксп. 2) ----------
    fig, ax = plt.subplots(figsize=(7, 3))
    vals = [np.array(data[("exp2_churn", a)][2]["stale_durations"]) for a, _ in ALGOS]
    bp = ax.boxplot(vals, orientation="horizontal", patch_artist=True, showfliers=False, widths=0.5,
                    medianprops=dict(color=INK, lw=1.5))
    for p, (a, _) in zip(bp["boxes"], ALGOS):
        p.set_facecolor(COL[a])
        p.set_edgecolor(COL[a])
    ax.set_yticks([1, 2])
    ax.set_yticklabels([an for _, an in ALGOS])
    ax.set_xlabel("Время до удаления/исправления записи об ушедшем узле, с")
    ax.grid(axis="y", visible=False)
    fig.savefig("figures/fig_stale_exp2.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
