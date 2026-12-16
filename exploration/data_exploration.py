import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PRO_DIR

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)       


GRIDS = ["Midlands-Periurban__5749-3_0_10_grid",
         "Midlands-Urban__4082-7_0_5_grid",
         "Alps-Urban__1509-4_0_3_grid"]


def load_data(data_dir = PRO_DIR, names=None):
    files = [data_dir / f"{n}.npz" for n in names] if names else sorted(data_dir.glob("*npz"))
    grids = [np.load(f) for f in files]
    print(f'{len(grids)} grids found in {data_dir}')

    return grids, [g["y"][...,0] for g in grids]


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
        

def load_curves(p, name=""):
    order = np.argsort(p.mean(axis=0))
    K = p.shape[1]
    houses = order[[K // 4, K // 2, 3*K // 4]] # 25th, 50th, 75th percentile

    fig, top = plt.subplots(figsize=(10, 3.5))

    daily = p[: p.shape[0] // 96 * 96].reshape(-1, 96, K).mean(axis=1) 
    for k in houses:
        top.plot(daily[:, k], lw=0.8, label=f"house {k}")
    top.plot(daily.mean(axis=1), color="k", lw=1.5, label="mean of all houses")
    for d in (365, 547):                                
        top.axvline(d, color="grey", ls="--")
    top.set_xlabel("day since 1 Jan 2023   (train | val | test)")
    top.set_ylabel("daily mean P [kW]")
    top.set_title(f"{name}: smart meter time series")
    top.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / f"load_curves_{name}.png", dpi=150, bbox_inches="tight")

    
def load_difference(P):
    mean_P = np.concatenate([p.mean(axis=0) for p in P])

    plt.figure()
    plt.hist(np.log10(np.clip(mean_P, 1e-3, None)), bins = 40)
    plt.xlabel("log10(mean P [kW])")
    plt.ylabel("Houses")
    plt.title("Mean consumption per house")
    plt.savefig(FIG_DIR / "load_difference.png", dpi=150, bbox_inches="tight")


def load_profile(P, name=""):
    profiles = []
    for p in P:
        T = p.shape[0] // 96 * 96                 
        days = p[:T].reshape(-1, 96, p.shape[1])
        profiles.append(days.mean(axis=0) / np.maximum(p.mean(axis=0), 1e-3))
    profiles = np.concatenate(profiles, axis=1)
    
    hours = np.arange(96)/4
    plt.figure(figsize=(8,4))
    plt.plot(hours, profiles, color="grey", alpha=0.03)
    plt.plot(hours, np.median(profiles, axis=1), color="k", lw=2, label="median house")
    plt.xlabel("hour")
    plt.ylabel("P / mean P of the house")
    plt.title(f"{name}: daily load profile")
    plt.legend()
    plt.savefig(FIG_DIR / f"load_profile_{name}.png", dpi=150, bbox_inches="tight")


def grid_graph(g, mean_p, name=""):
    G = nx.Graph()
    G.add_edges_from(g["edge_index"].T.tolist())
    pos = nx.kamada_kawai_layout(G)

    houses = g["load_nodes"].tolist()
    buses = [n for n in G.nodes if n not in houses]

    plt.figure(figsize=(8,7))
    nx.draw_networkx_edges(G, pos, alpha=0.4)
    nx.draw_networkx_nodes(G, pos, nodelist=buses, node_size=10, node_color="lightgrey")
    nodes = nx.draw_networkx_nodes(G, pos, nodelist=houses, node_size=40, node_color=mean_p, cmap="viridis")
    nx.draw_networkx_nodes(G, pos, nodelist=[int(g["slack_node"])], node_size=300, node_shape="*", node_color="red")

    plt.colorbar(nodes, label="mean P [kW]")
    plt.title(f'{name}: houses coloured by mean P, substation = red star')
    plt.axis("off")
    plt.savefig(FIG_DIR / f'grid_graph_{name}.png', dpi=150, bbox_inches="tight")



if __name__ == "__main__":
    grids, P = load_data(names=GRIDS)
    for g, p, name in zip(grids, P, GRIDS):
        short = name.replace("_grid", "")
        grid_graph(g, p.mean(axis=0), short)
        load_curves(p, name=short)
        load_profile([p], name=short)

