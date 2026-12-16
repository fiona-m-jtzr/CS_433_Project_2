from pathlib import Path
import matplotlib.pyplot as plt 
import numpy as np
import networkx as nx

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
YEAR_DIR = Path(__file__).resolve().parents[1] / "data" / "year_profiles"
FIG_DIR = Path(__file__).resolve().parent / "figures"   
FIG_DIR.mkdir(exist_ok=True) 


def load_data(data_dir = DATA_DIR):
    grids = [np.load(f) for f in sorted(data_dir.glob("*.npz"))]
    print(f'{len(grids)} grids found in {data_dir}')

    return grids, [g["y"][...,0] for g in grids]


def load_year(data_dir = YEAR_DIR):
    files = sorted(data_dir.glob("*npz"))
    print(f'{len(files)} grids found in {data_dir}')
    return [np.load(f)["P"] for f in files]


def corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a,b)[0,1]


def corr_neighbour(P, rng, n_pairs = 2000):
    same, other = [], []

    for _ in range(n_pairs):
        i, j = rng.choice(len(P), 2, replace=False)
        k, l = rng.choice(P[i].shape[1], 2, replace=False)     
        same.append(corr(P[i][:, k], P[i][:, l]))
        other.append(corr(P[i][:, k], P[j][:, rng.integers(P[j].shape[1])]))

    plt.figure()
    plt.hist([same, other], bins=40, label=["Same grid", "Different grid"])
    plt.xlabel("Correlation of P between two houses")
    plt.ylabel("Pairs")
    plt.title("Comparison of correlation between houses in the same and different grid")
    plt.legend()
    plt.savefig(FIG_DIR / "corr_neighbour.png", dpi=150, bbox_inches="tight")
        

def load_curves(p, days = 2):
    order = np.argsort(p.mean(axis=0))
    K = p.shape[1]
    steps = days * 96
    hours = np.arange(steps) / 4

    plt.figure(figsize=(10,4))
    for k in order[[K // 4, K // 2, 3*K //4]]:
        plt.plot(hours, p[:steps, k], lw=1, label=f'house {k}')

    plt.xlabel("hour")
    plt.ylabel("P [kW]")
    plt.title(f'Load curves of three houses')
    plt.legend()
    plt.savefig(FIG_DIR / "load_curves.png", dpi=150, bbox_inches="tight")

def load_difference(P):
    mean_P = np.concatenate([p.mean(axis=0) for p in P])

    plt.figure()
    plt.hist(np.log10(np.clip(mean_P, 1e-3, None)), bins = 40)
    plt.xlabel("log10(mean P [kW])")
    plt.ylabel("Houses")
    plt.title("Mean consumption per house")
    plt.savefig(FIG_DIR / "load_difference.png", dpi=150, bbox_inches="tight")


def load_profile(P):
    profiles = []
    for p in P:
        T = p.shape[0] // 96 * 96                 
        days = p[:T].reshape(-1, 96, p.shape[1])
        profiles.append(days.mean(axis=0) / np.maximum(p.mean(axis=0), 1e-3))
    profiles = np.concatenate(profiles, axis=1)
    
    hours = np.arange(96)/4
    plt.figure(figsize=(8,4))
    plt.plot(hours, profiles, color="grey", alpha=0.03)
    plt.plot(hours, np.median(profiles, axis=1), color="k", lw=2, label="meadian house")
    plt.xlabel("hour")
    plt.ylabel("P / mean P of the house")
    plt.title("Daily load profile")
    plt.legend()
    plt.savefig(FIG_DIR / "load_profile.png", dpi=150, bbox_inches="tight")


def grid_graph(g):
    G = nx.Graph()
    G.add_edges_from(g["edge_index"].T.tolist())
    pos = nx.kamada_kawai_layout(G)

    houses = g["load_nodes"].tolist()
    buses = [n for n in G.nodes if n not in houses]

    plt.figure(figsize=(8,7))
    nx.draw_networkx_edges(G, pos, alpha=0.4)
    nx.draw_networkx_nodes(G, pos, nodelist=buses, node_size=10, node_color="lightgrey")
    nodes = nx.draw_networkx_nodes(G, pos, nodelist=houses, node_size=40, node_color=g["y"][..., 0].mean(axis=0), cmap="viridis")
    nx.draw_networkx_nodes(G, pos, nodelist=[int(g["slack_node"])], node_size=300, node_shape="*", node_color="red")

    plt.colorbar(nodes, label="mean P [kW]")
    plt.title("Grid: houses coloured by mean P, substation = red star")
    plt.axis("off")
    plt.savefig(FIG_DIR / "grid_graph.png", dpi=150, bbox_inches="tight")






def split_stats(grids, start, end):
    P, Q, K = [], [], []
    for g in grids:
        d = np.load(YEAR_DIR / f'{g}.npz', allow_pickle=True)
        t = pd.to_datetime(d["timestamps"])
        rows = (t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC"))

        K.append(d["P"].shape[1])
        if not rows.any():
            continue
        obs = d["observed"][rows]
        P.append(d["P"][rows][obs])
        Q.append(d["Q"][rows][obs])

    if not P:
        return {"max loads": max(K)}
    
    P, Q = np.concatenate(P), np.concatenate(Q)
    return {"max loads": max(K), "P mean": P.mean(), "P std": P.std(), "Q mean": Q.mean(), "Q std": Q.std()}