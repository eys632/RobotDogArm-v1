"""Spiking simulation over the signed FlyWire v783 graph distributed by Shiu et al.

This is an independent discrete-time approximation, not a reproduction of the
paper's experimental protocols. Input and motor interfaces are synthetic.
"""
from pathlib import Path
from dataclasses import dataclass
import math
import numpy as np
from numba import njit

DATA = Path(__file__).resolve().parent / "neuro_data"
BINS_MS = 25
DT_MS = .2
TICKS_PER_BIN = round(BINS_MS / DT_MS)
DELAY = round(1.8 / DT_MS)
REFRACTORY = round(2.2 / DT_MS)
# Exact passive decay of the two linear ODEs between ticks. v is relative to -52 mV.
A, B = math.exp(-DT_MS / 20.), math.exp(-DT_MS / 5.)
C = (A - B) / 3.
SYN_MV = .275
# Left and right annotations in FlyWire supplementary file 1 (v783).
OUTPUTS = {"DNp09_L": 720575940635872101, "DNp09_R": 720575940627652358,
           "DNa02_L": 720575940629327659, "DNa02_R": 720575940604737708}


@dataclass
class Graph:
    root_ids: np.ndarray
    types: np.ndarray
    edges: object
    readout: np.ndarray
    groups: list
    feedback: np.ndarray | None = None

    @classmethod
    def load(cls, folder=DATA):
        import pyarrow.parquet as pq
        import pandas as pd
        from scipy.sparse import csr_matrix
        folder = Path(folder)
        ids = np.loadtxt(folder / "Completeness_783.csv", delimiter=",", skiprows=1,
                         usecols=0, dtype=np.int64)
        index = pd.Index(ids)
        targets = index.get_indexer(list(OUTPUTS.values())).astype(np.int32)
        if len(ids) != 138639 or not index.is_unique or min(targets) < 0:
            raise ValueError("Unexpected FlyWire ID table")
        annotation = pd.read_csv(folder / "Supplemental_file1_neuron_annotations.tsv",
                                 sep="\t", usecols=["root_id", "cell_type", "side", "super_class"],
                                 dtype={"root_id":"int64"}, keep_default_na=False)
        annotation = annotation.drop_duplicates("root_id").set_index("root_id").reindex(index).fillna("")
        types = annotation.cell_type.to_numpy(dtype=str)
        for idx, label in zip(targets, OUTPUTS):
            name, side = label.split("_")
            if types[idx] != name or annotation.side.iloc[idx][:1].upper() != side:
                raise ValueError(f"Check v783 neuron annotation {label}")
        path = folder / "Connectivity_783.parquet"
        cols = ["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]
        frame = pq.read_table(path, columns=cols)
        src, dst, weights = (frame[k].to_numpy() for k in cols)
        if (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= len(ids)
                or not np.isfinite(weights).all()):
            raise ValueError("Invalid connectivity data")
        matrix = csr_matrix((weights.astype(np.float32), (src, dst)), shape=(len(ids),)*2)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        groups = select_inputs(matrix, targets)
        # This assignment is a virtual sensor, not an anatomical leg map.
        # Choose the first 12 type-matched L/R pairs in stable annotation order.
        asc = annotation[(annotation.super_class == "ascending") & (annotation.cell_type != "")]
        asc = asc.loc[~asc.index.isin(ids[np.concatenate(groups + [targets])])]
        pairs = []
        for _, a in asc.groupby("cell_type", sort=True):
            left, right = a.index[a.side == "left"], a.index[a.side == "right"]
            if len(left) == len(right) == 1:
                pairs.append((left[0], right[0]))
            if len(pairs) == 12:
                break
        sensors = index.get_indexer(np.array(pairs).T.ravel()).astype(np.int32).reshape(6,4)
        return cls(ids, types, matrix, targets, groups, sensors)


def select_inputs(matrix, outputs):
    """Find disjoint assemblies with strong selective positive edges to four DNs.

    No target DN receives direct input from the command. Presynaptic group
    selection is an engineered interface into the numerical model.
    """
    w = matrix[:, outputs].toarray().clip(min=0)
    w[outputs] = 0
    groups = []
    for col in range(len(outputs)):
        score = w[:, col] - (w.sum(axis=1) - w[:, col])
        ranked = np.flatnonzero(score > 0)
        ranked = ranked[np.argsort(-score[ranked], kind="stable")]
        if len(ranked) == 0:
            raise ValueError("No selective inputs for descending neuron")
        count = np.searchsorted(np.cumsum(w[ranked, col]), 340) + 1
        groups.append(ranked[:max(3, count)].astype(np.int32))
    return groups


@njit(cache=True)
def _advance(start, pulses, v, g, until, touched, live, nlive, queue, sizes,
             ip, dest, weight, blocked):
    """Iterate every neuron reached by at least one event. All others stay at rest."""
    fired_ticks = []
    fired_ids = []
    for offset in range(TICKS_PER_BIN):
        tick = start + offset + 1
        slot = tick % DELAY
        for k in range(sizes[slot]):
            pre = queue[slot, k]
            for j in range(ip[pre], ip[pre+1]):
                post = dest[j]
                if tick >= until[post] and not blocked[post]:
                    g[post] += weight[j] * SYN_MV
                    if not touched[post]:
                        live[nlive] = post
                        nlive += 1
                        touched[post] = True
        sizes[slot] = 0
        for pre in pulses[offset]:
            if pre < 0:
                break
            if tick >= until[pre] and not blocked[pre]:
                g[pre] += 250 * SYN_MV
                if not touched[pre]:
                    live[nlive] = pre
                    nlive += 1
                    touched[pre] = True
        for j in range(nlive):
            i = live[j]
            if tick < until[i]:
                continue
            v[i] = A*v[i] + C*g[i]
            g[i] *= B
            if v[i] > 7.0:
                fired_ticks.append(tick)
                fired_ids.append(i)
                queue[slot, sizes[slot]] = i
                sizes[slot] += 1
                v[i], g[i], until[i] = 0., 0., tick + REFRACTORY
    return nlive, np.asarray(fired_ticks, dtype=np.int32), np.asarray(fired_ids, dtype=np.int32)


class Brain:
    def __init__(self, graph, silence_readout=False):
        self.graph = graph
        n = len(graph.root_ids)
        self.v = np.zeros(n)
        self.g = np.zeros(n)
        self.until = np.zeros(n, dtype=np.int32)
        self.touched = np.zeros(n, dtype=np.bool_)
        self.live = np.empty(n, dtype=np.int32)
        self.blocked = np.zeros(n, dtype=np.bool_)
        if silence_readout:
            self.blocked[graph.readout] = True
        self.queue = np.empty((DELAY,n), dtype=np.int32)
        self.sizes = np.zeros(DELAY, dtype=np.int32)
        self.nlive = self.tick = 0

    def advance(self, pulses):
        if (pulses.ndim != 2 or pulses.shape[0] != TICKS_PER_BIN
                or pulses.dtype != np.int32 or np.any(pulses >= len(self.v))):
            raise ValueError("Invalid pulse matrix")
        m = self.graph.edges
        self.nlive, ticks, ids = _advance(
            self.tick, pulses, self.v, self.g, self.until, self.touched, self.live,
            self.nlive, self.queue, self.sizes, m.indptr, m.indices, m.data, self.blocked)
        self.tick += TICKS_PER_BIN
        hz = np.array([np.count_nonzero(ids == i) for i in self.graph.readout]) * (1000/BINS_MS)
        return ticks, ids, hz


def pulse_matrix(groups, selected, rng, sensors=None, motion=None, sensor_rng=None):
    """A jittered virtual pulse per selected upstream neuron per 25 ms window."""
    pulses = np.full((TICKS_PER_BIN, 1 + sum(map(len, groups)) +
                      (sensors.size if sensors is not None else 0)), -1, dtype=np.int32)
    counts = np.zeros(TICKS_PER_BIN, dtype=int)
    for k in selected:
        for cell in groups[k]:
            t = int(rng.integers(0, 6))
            pulses[t, counts[t]] = cell
            counts[t] += 1
    if sensors is not None:
        for cells, fraction in zip(sensors, motion):
            for cell in cells:
                if sensor_rng.random() < fraction:
                    t = int(sensor_rng.integers(0, TICKS_PER_BIN))
                    pulses[t, counts[t]] = cell
                    counts[t] += 1
    return pulses
