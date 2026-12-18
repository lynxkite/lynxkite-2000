"""Boxes for creating training data for a GFM model"""

import json
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from torch_geometric.nn import GCNConv, GraphConv, SAGEConv
from lynxkite_core.ops import op_registration
from lynxkite_graph_analytics import core

op = op_registration(core.ENV, "GFM")

CONV_TYPES = {"GCNConv": GCNConv, "SAGEConv": SAGEConv, "GraphConv": GraphConv}
ACTIVATIONS = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "relu": torch.relu, "sin": torch.sin}


def _states_at(states, step, column="x"):
    rows = states[states["step"] == step]
    return dict(zip(rows["id"], rows[column]))


def _sorted_ids(world):
    return sorted(world.dfs["nodes"]["id"].tolist())


def _edge_list(edges):
    return list(zip(edges["source"].tolist(), edges["target"].tolist()))


def _neighbors(node, edges):
    result = []
    for source, target in edges:
        if source == node:
            result.append(target)
        elif target == node:
            result.append(source)
    return result


def _average_of(vectors, dim):
    if not vectors:
        return [0.0] * dim
    return [sum(vector[k] for vector in vectors) / len(vectors) for k in range(dim)]


def _pack(worlds):
    bundle = core.Bundle()
    bundle.other["worlds"] = list(worlds)
    return bundle


def _unpack(bundle):
    return bundle.other["worlds"]


# Erdos-Renyi
def _random_graph_edges(rng, n):
    avg_degree = rng.uniform(2, 8)
    edge_prob = min(1.0, avg_degree / (n - 1))
    edges = []

    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < edge_prob:
                edges.append((i, j))

    return pd.DataFrame(edges, columns=["source", "target"])


def _random_nodes(rng, n, dim):
    return pd.DataFrame({"id": list(range(n)), "x": rng.normal(size=(n, dim)).tolist()})


def _make_world(nodes, edges):
    world = core.Bundle()
    world.dfs["nodes"] = nodes
    world.dfs["edges"] = edges
    world.relations = [
        core.RelationDefinition(
            name="Random graph",
            df="edges",
            source_column="source",
            target_column="target",
            source_table="nodes",
            target_table="nodes",
            source_key="id",
            target_key="id",
        )
    ]
    return world


def _generate_one_world(rng, n_min, n_max, dim):
    n = int(rng.integers(n_min, n_max + 1))
    edges = _random_graph_edges(rng, n)
    nodes = _random_nodes(rng, n, dim)
    return _make_world(nodes, edges)


@op("Generate world", color="green")
def generate_world(
    *, n_graphs: int, n_min: int = 20, n_max: int = 60, seed: int, d: int
) -> core.Bundle:
    """
    Generates multiple random graph worlds with random initial states.
    :param n_graphs: The number of worlds to generate.
    :param n_min: The minimum number of nodes per world.
    :param n_max: The maximum number of nodes per world.
    :param seed: The base random seed.
    :param d: The dimension of each node's state vector.
    """
    worlds = []

    for i in range(n_graphs):
        rng = np.random.default_rng([seed, i])
        worlds.append(_generate_one_world(rng, n_min, n_max, d))

    return _pack(worlds)


def _generate_process(rng, max_layers, max_noise):
    n_layers = int(rng.integers(1, max_layers + 1))

    return {
        "convs": [str(c) for c in rng.choice(list(CONV_TYPES), n_layers)],
        "acts": [str(a) for a in rng.choice(list(ACTIVATIONS), n_layers)],
        "alpha": float(rng.uniform(0.1, 0.6)),
        "noise": float(rng.uniform(0.0, max_noise)),
        "gain": float(rng.uniform(1.0, 4.0)),
        "weight_seed": int(rng.integers(2**31)),
    }


# If the nodes should have innate types or attributes, the update function can be written so that it leaves those unchanged.
def _make_update_function(process, dim):
    torch.manual_seed(process["weight_seed"])

    layers = [CONV_TYPES[name](in_channels=dim, out_channels=dim) for name in process["convs"]]

    with torch.no_grad():
        for layer in layers:
            for weights in layer.parameters():
                weights.mul_(process["gain"])

    activations = [ACTIVATIONS[name] for name in process["acts"]]
    alpha = process["alpha"]

    def update(x, edge_index):
        h = x

        for layer, activation in zip(layers, activations):
            h = activation(layer(h, edge_index))

        return (1 - alpha) * x + alpha * torch.tanh(h)

    return update


def _world_to_tensors(world):
    x = torch.tensor(world.dfs["nodes"]["x"].tolist(), dtype=torch.float32)

    sources = world.dfs["edges"]["source"].tolist()
    targets = world.dfs["edges"]["target"].tolist()

    edge_index = torch.tensor([sources + targets, targets + sources], dtype=torch.long)

    return x, edge_index


def _run_process(update, x, edge_index, steps, noise, seed):
    noise_generator = torch.Generator().manual_seed(seed)
    history = [x]

    with torch.no_grad():
        for _ in range(steps):
            x = update(x, edge_index)
            x = x + noise * torch.randn(x.shape, generator=noise_generator)
            history.append(x)

    return history


def _history_to_table(history, ids):
    rows = []

    for step, x in enumerate(history):
        for node, state in zip(ids, x.tolist()):
            rows.append({"step": step, "id": node, "x": state})

    return pd.DataFrame(rows)


def _simulate_one_world(world, steps, seed, max_layers, max_noise):
    process = _generate_process(np.random.default_rng(seed), max_layers, max_noise)

    x, edge_index = _world_to_tensors(world)
    update = _make_update_function(process, dim=x.shape[1])
    history = _run_process(update, x, edge_index, steps, process["noise"], seed)

    result = core.Bundle(
        dfs=dict(world.dfs), relations=list(world.relations), other=dict(world.other)
    )

    result.dfs["states"] = _history_to_table(history, world.dfs["nodes"]["id"].tolist())
    result.other["process"] = process

    return result


@op("Simulate")
def simulate(
    b: core.Bundle, *, steps: int, seed: int, max_layers: int = 3, max_noise: float = 0.1
) -> core.Bundle:
    """
    Applies a graph diffusion process to every world.
    :param b: The bundle containing the generated worlds.
    :param steps: The number of simulation steps.
    :param seed: The base random seed.
    :param max_layers: The maximum number of graph-convolution layers.
    :param max_noise: The maximum noise level added at each step.
    """
    return _pack(
        _simulate_one_world(w, steps, seed + i, max_layers, max_noise)
        for i, w in enumerate(_unpack(b))
    )


def _drop_nodes_and_edges(rng, ids, edges):
    node_loss = rng.uniform(0, 0.4)
    edge_loss = rng.uniform(0, 0.4)

    kept_ids = [node for node in ids if rng.random() >= node_loss]
    kept_edges = [edge for edge in edges if rng.random() >= edge_loss]

    return kept_ids, kept_edges


def _keep_edges_between(edges, ids):
    ids = set(ids)
    return [(s, t) for s, t in edges if s in ids and t in ids]


def _rewire_edges(rng, edges, ids, n_original_edges):
    remove_fraction = rng.uniform(0, 0.3)
    add_fraction = rng.uniform(0, 0.3)

    edges = [edge for edge in edges if rng.random() >= remove_fraction]

    for _ in range(int(add_fraction * n_original_edges)):
        u = int(rng.choice(ids))
        v = int(rng.choice(ids))
        pair = (min(u, v), max(u, v))

        if u != v and pair not in edges:
            edges.append(pair)

    return edges


def _hide_one_variable(rng, x, mask):
    hidden = int(rng.integers(len(x[0])))

    for row, mask_row in zip(x, mask):
        row[hidden] = 0
        mask_row[hidden] = 0


def _add_measurement_noise(rng, x, mask):
    arr, m = np.asarray(x), np.asarray(mask)
    sigma = rng.uniform(0.01, 0.3) - arr.std()
    return (arr + sigma * rng.normal(size=arr.shape) * m).tolist()


def _observe_one_world(world, k_steps, p_apply, seed):
    rng = np.random.default_rng(seed)

    nodes = world.dfs["nodes"]
    edges = world.dfs["edges"]
    states = world.dfs["states"]

    all_ids = nodes["id"].tolist()
    all_edges = _edge_list(edges)

    def happens():
        return rng.random() < p_apply

    kept_ids, seen_edges = all_ids, all_edges

    if happens():
        kept_ids, seen_edges = _drop_nodes_and_edges(rng, all_ids, all_edges)

    seen_edges = _keep_edges_between(seen_edges, kept_ids)

    if happens() and len(kept_ids) > 1:
        seen_edges = _rewire_edges(rng, seen_edges, kept_ids, n_original_edges=len(all_edges))

    seen = states[(states["step"] < k_steps) & states["id"].isin(kept_ids)].reset_index(drop=True)

    x = [list(vector) for vector in seen["x"]]
    mask = [[1] * len(row) for row in x]

    if happens():
        _hide_one_variable(rng, x, mask)

    if happens():
        x = _add_measurement_noise(rng, x, mask)

    return core.Bundle(
        dfs={
            "nodes": pd.DataFrame({"id": kept_ids}),
            "edges": pd.DataFrame(seen_edges, columns=["source", "target"]),
            "states": pd.DataFrame({"step": seen["step"], "id": seen["id"], "x": x, "mask": mask}),
        },
        relations=list(world.relations),
        other={
            "ground_truth": {
                "process": world.other["process"],
                "clean_edges": edges,
                "clean_states": states,
            }
        },
    )


@op("Observe")
def observe(
    b: core.Bundle, *, k_steps: int = 10, p_apply: float = 0.5, seed: int = 0
) -> core.Bundle:
    """
    Creates partial and potentially corrupted observations of every simulated world.
    :param b: The bundle containing the simulated worlds.
    :param k_steps: The number of initial simulation steps to observe.
    :param p_apply: The probability of applying each type of observation corruption.
    :param seed: The base random seed.
    """
    return _pack(
        _observe_one_world(w, k_steps, p_apply, seed + i) for i, w in enumerate(_unpack(b))
    )


def _forecasting_task(world, rng, max_horizon=10):
    truth = world.other["ground_truth"]

    last_observed = int(world.dfs["states"]["step"].max())
    last_simulated = int(truth["clean_states"]["step"].max())

    if last_simulated <= last_observed:
        return None

    horizon = int(rng.integers(1, min(max_horizon, last_simulated - last_observed) + 1))

    clean = truth["clean_states"]
    answer = clean[
        (clean["step"] == last_observed + horizon) & clean["id"].isin(world.dfs["nodes"]["id"])
    ]

    label = answer[["id", "x"]].rename(columns={"x": "y"}).reset_index(drop=True)

    task = {"type": "state_forecasting", "target_step": last_observed + horizon}

    return task, label


def _pick_positive_pairs(rng, visible_ids, true_edges, seen_edges, max_pairs):
    visible = set(visible_ids)

    pairs = sorted(
        e for e in true_edges if e[0] in visible and e[1] in visible and e not in seen_edges
    )

    rng.shuffle(pairs)
    return pairs[:max_pairs]


def _pick_negative_pairs(rng, visible_ids, true_edges, seen_edges, n_wanted):
    negatives = set()

    for _ in range(50 * n_wanted):
        if len(negatives) == n_wanted:
            break

        u = int(rng.choice(visible_ids))
        v = int(rng.choice(visible_ids))
        pair = (min(u, v), max(u, v))

        if u != v and pair not in true_edges and pair not in seen_edges:
            negatives.add(pair)

    return sorted(negatives)


def _make_pair_label(rng, positives, negatives):
    rows = [(s, t, 1) for s, t in positives] + [(s, t, 0) for s, t in negatives]

    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["source", "target", "y"])


def _link_prediction_task(world, rng, max_pairs=200):
    visible_ids = world.dfs["nodes"]["id"].tolist()
    true_edges = set(_edge_list(world.other["ground_truth"]["clean_edges"]))
    seen_edges = set(_edge_list(world.dfs["edges"]))

    positives = _pick_positive_pairs(rng, visible_ids, true_edges, seen_edges, max_pairs)

    if not positives:
        return None

    negatives = _pick_negative_pairs(rng, visible_ids, true_edges, seen_edges, len(positives))

    if not negatives:
        return None

    label = _make_pair_label(rng, positives, negatives)

    task = {
        "type": "link_prediction",
        "pairs": [[int(s), int(t)] for s, t in zip(label["source"], label["target"])],
    }

    return task, label


# the available tasks, every task should have a corresponding function that provides the solution for it
TASKS = {"state_forecasting": _forecasting_task, "link_prediction": _link_prediction_task}


def _pose_task_to_world(world, seed):
    rng = np.random.default_rng(seed)
    possible = {}

    for name, make_task in TASKS.items():
        result = make_task(world, rng)

        if result is not None:
            possible[name] = result

    if not possible:
        return None

    chosen = str(rng.choice(sorted(possible)))
    task, label = possible[chosen]

    result = core.Bundle(
        dfs=dict(world.dfs), relations=list(world.relations), other=dict(world.other)
    )

    result.other["task"] = task
    result.other["label"] = label

    return result


@op("Pose task")
def pose_task(b: core.Bundle, *, seed: int = 0) -> core.Bundle:
    """
    Assigns a state-forecasting or link-prediction task to each eligible world.
    :param b: The bundle containing the observed worlds.
    :param seed: The base random seed.
    """
    posed = [_pose_task_to_world(w, seed + i) for i, w in enumerate(_unpack(b))]
    return _pack(w for w in posed if w is not None)


def _forecasting_features(world, ids):
    states = world.dfs["states"]
    last_step = int(states["step"].max())

    now = _states_at(states, last_step)
    before = _states_at(states, last_step - 1) if last_step > 0 else now
    edges = _edge_list(world.dfs["edges"])

    features = {}

    for node in ids:
        connected = _neighbors(node, edges)
        change = [a - b for a, b in zip(now[node], before[node])]
        neighbor_average = _average_of([now[n] for n in connected], dim=len(now[node]))

        features[node] = now[node] + change + neighbor_average + [len(connected)]

    return features


def _forecasting_skill(world, seed):
    features = _forecasting_features(world, _sorted_ids(world))
    label = world.other["label"]

    X = [features[node] for node in label["id"]]
    Y = label["y"].tolist()

    if len(Y) < 5:
        return None

    model = ExtraTreesRegressor(n_estimators=50, min_samples_leaf=2, random_state=seed)

    predicted = cross_val_predict(model, X, Y, cv=5)
    return r2_score(Y, predicted)


def _link_features(world, label):
    states = world.dfs["states"]
    last = _states_at(states, int(states["step"].max()))
    edges = _edge_list(world.dfs["edges"])

    features = []

    for u, v in zip(label["source"], label["target"]):
        neighbors_u = _neighbors(u, edges)
        neighbors_v = _neighbors(v, edges)

        common_neighbors = len(set(neighbors_u) & set(neighbors_v))
        degree_sum = len(neighbors_u) + len(neighbors_v)
        degree_product = len(neighbors_u) * len(neighbors_v)

        differences = [abs(a - b) for a, b in zip(last[u], last[v])]
        state_difference = sum(differences) / len(differences)

        features.append([common_neighbors, degree_sum, degree_product, state_difference])

    return features


def _link_prediction_skill(world, seed):
    label = world.other["label"]
    X = _link_features(world, label)
    y = label["y"].tolist()

    folds = min(5, y.count(0), y.count(1))

    if folds < 2:
        return None

    model = ExtraTreesClassifier(n_estimators=50, min_samples_leaf=2, random_state=seed)

    probabilities = cross_val_predict(model, X, y, cv=folds, method="predict_proba")

    chance_of_edge = [p[1] for p in probabilities]

    return 2 * roc_auc_score(y, chance_of_edge) - 1


def _compute_skill(world, seed):
    if world.other["task"]["type"] == "state_forecasting":
        return _forecasting_skill(world, seed)

    return _link_prediction_skill(world, seed)


def _observed_arrays(states, ids):
    steps = sorted(set(states["step"].tolist()))
    values, mask = [], []

    for step in steps:
        x = _states_at(states, step, "x")
        m = _states_at(states, step, "mask")

        values.append([[round(v, 5) for v in x[node]] for node in ids])

        mask.append([[int(v) for v in m[node]] for node in ids])

    return steps, values, mask


def _task_with_solution(task, label):
    result = {"type": task["type"]}

    if task["type"] == "state_forecasting":
        result["target_step"] = task["target_step"]
        result["solution"] = [[round(v, 5) for v in vector] for vector in label["y"]]
    else:
        result["pairs"] = task["pairs"]
        result["solution"] = label["y"].tolist()

    return result


def _world_to_sample(world):
    ids = _sorted_ids(world)

    observed_steps, observed_states, observed_mask = _observed_arrays(world.dfs["states"], ids)

    task = _task_with_solution(world.other["task"], world.other["label"])

    return {
        "input": {
            "node_ids": ids,
            "edges": [list(edge) for edge in _edge_list(world.dfs["edges"])],
            "observed_steps": observed_steps,
            "observed_states": observed_states,
            "observed_mask": observed_mask,
        },
        "task": task,
    }


STEP_LISTS = ("observed_states", "observed_mask")


def _to_readable_json(value, key=None, level=0):
    inner = "  " * (level + 1)
    outer = "  " * level

    if isinstance(value, dict):
        items = [
            f"{inner}{json.dumps(k)}: {_to_readable_json(v, k, level + 1)}"
            for k, v in value.items()
        ]

        return "{\n" + ",\n".join(items) + "\n" + outer + "}"

    is_list_of_dicts = isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict)

    if is_list_of_dicts:
        items = [inner + _to_readable_json(v, None, level + 1) for v in value]

        return "[\n" + ",\n".join(items) + "\n" + outer + "]"

    if key in STEP_LISTS:
        items = [inner + json.dumps(step) for step in value]
        return "[\n" + ",\n".join(items) + "\n" + outer + "]"

    return json.dumps(value)


def _summary_row(index, sample, skill):
    return {
        "sample": index,
        "task": sample["task"]["type"],
        "n_nodes": len(sample["input"]["node_ids"]),
        "n_edges": len(sample["input"]["edges"]),
        "skill": float(skill),
    }


@op("Dataset assembly")
def dataset_assembly(b: core.Bundle, *, seed: int = 0, path: str = "dataset.json") -> pd.DataFrame:
    """
    Filters the relevant samples that are good enough for training and writes it to a JSON file.
    :param b: The bundle containing the worlds with tasks and labels.
    :param seed: The base random seed used by the baseline models.
    :param path: The output JSON file path.
    """
    samples, summary = [], []

    for i, world in enumerate(_unpack(b)):
        skill = _compute_skill(world, seed + i)

        # Skip samples that do not have enough information for finding a solution with better chance than random guessing, within a certain margin.
        if skill is None or not skill > 0.1:
            continue

        sample = _world_to_sample(world)
        summary.append(_summary_row(len(samples), sample, skill))
        samples.append(sample)

    with open(path, "w") as f:
        f.write(_to_readable_json({"samples": samples}))

    return pd.DataFrame(summary)
