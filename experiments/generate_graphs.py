"""
Generates the 32-graph ensemble and its metadata table.

Every graph is connected, undirected and simple, with n = 512 nodes. Each one
is saved as CSR arrays, with layout positions and its Laplacian spectrum, to
data/graphs/graph_{id:02d}.npz. One row of descriptors per graph goes to
data/graphs/graphs_metadata.csv.

Run from the project root with: python -m experiments.generate_graphs
"""
import argparse
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np

from synchrony.graphs import (GRAPH_DIR, build_graph, default_layout, ensemble_specs,
                              graph_metrics, laplacian_spectrum, save_graph)

FIELDS = ["graph_id", "family", "params_json", "seed", "n", "num_edges", "mean_degree",
          "max_degree", "diameter", "spectral_dim", "clustering", "triangle_count",
          "eigenratio_global", "lambda_2", "spectral_gap", "gap_index"]


def main(out_dir=GRAPH_DIR, graph_ids=None):
    """
    Builds, describes and saves the graph ensemble.

    Args:
        out_dir (str or Path): The output folder.
        graph_ids (list, optional): Only build these ids. This is meant for
            quick checks, since the metadata table then holds only these rows.

    Returns:
        list: The metadata rows, one dict per graph.

    Structure:
        For each specification, builds the graph, takes RGG positions or a
        default layout, computes the Laplacian spectrum once, then saves the
        CSR file, with the library versions, and collects the metrics. Finally
        writes the metadata table.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in ensemble_specs():
        gid = spec["graph_id"]
        if graph_ids is not None and gid not in graph_ids:
            continue
        G, pos, params = build_graph(spec)
        if pos is None:
            pos = default_layout(G, spec["family"], spec["seed"])
        eigvals = laplacian_spectrum(G)
        info = dict(graph_id=gid, family=spec["family"],
                    params_json=json.dumps(params, sort_keys=True), seed=spec["seed"])
        #seeded streams can change between library releases, so each file records its builders
        save_graph(out_dir / f"graph_{gid:02d}.npz", G, pos, eigvals, **info,
                   numpy_version=np.__version__, networkx_version=nx.__version__)
        rows.append({**info, **graph_metrics(G, eigvals)})
        print(f"graph {gid:02d} {spec['family']:>4}: |E| = {G.number_of_edges()}, "
              f"diameter = {rows[-1]['diameter']}")

    with open(out_dir / "graphs_metadata.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} graphs to {out_dir}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out-dir", default=str(GRAPH_DIR), help="output folder")
    main(parser.parse_args().out_dir)
