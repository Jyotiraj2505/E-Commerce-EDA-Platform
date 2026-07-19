

import argparse
from pathlib import Path

import networkx as nx
import polars as pl

START = "START"
EXIT = "EXIT"

REQUIRED_COLS = ["user_session", "event_time", "event_type"]


def load_sequences(parquet_path: str) -> pl.DataFrame:
    """
    Lazily load only the columns we need, sort each session's events
    chronologically, and collapse each session into an ordered list
    of event_type strings (its 'path').

    Returns a DataFrame with columns: user_session, path (List[str])
    """
    lf = pl.scan_parquet(parquet_path).select(REQUIRED_COLS)

    lf = lf.sort(["user_session", "event_time"])

    sequences = (
        lf.group_by("user_session", maintain_order=True)
        .agg(pl.col("event_type").alias("path"))
        .collect(engine="streaming")
    )
    return sequences


def build_transition_graph(sequences: pl.DataFrame) -> nx.DiGraph:
    """
    Build a directed graph where edge (a -> b) weight = count of
    transitions from state a to state b across all sessions.
    Every session implicitly starts at START and ends at EXIT.
    """
    graph = nx.DiGraph()
    edge_counts = {}

    for path in sequences["path"]:
        full_path = [START] + list(path) + [EXIT]
        for a, b in zip(full_path[:-1], full_path[1:]):
            edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1

    for (a, b), count in edge_counts.items():
        graph.add_edge(a, b, count=count)

    # normalize outgoing edges per node into probabilities
    for node in graph.nodes:
        out_edges = list(graph.out_edges(node, data=True))
        total = sum(d["count"] for _, _, d in out_edges)
        if total == 0:
            continue
        for _, tgt, d in out_edges:
            d["probability"] = d["count"] / total

    return graph


def transition_matrix_to_df(graph: nx.DiGraph) -> pl.DataFrame:
    rows = [
        {"from_state": a, "to_state": b, "count": d["count"], "probability": d["probability"]}
        for a, b, d in graph.edges(data=True)
    ]
    return pl.DataFrame(rows).sort(["from_state", "to_state"])


def real_funnel_from_sequences(sequences: pl.DataFrame) -> dict:
    """
    'Real' funnel: for each stage (view, cart, purchase), count sessions
    whose actual path reaches that event type at least once, regardless
    of order. This reflects real behaviour (e.g. cart -> view -> cart is
    common) rather than assuming a strict view -> cart -> purchase order.
    """
    total_sessions = sequences.height
    stage_counts = {"view": 0, "cart": 0, "purchase": 0}

    for path in sequences["path"]:
        events_in_session = set(path)
        for stage in stage_counts:
            if stage in events_in_session:
                stage_counts[stage] += 1

    return {
        "total_sessions": total_sessions,
        "view": stage_counts["view"],
        "cart": stage_counts["cart"],
        "purchase": stage_counts["purchase"],
    }


def classic_funnel_from_sequences(sequences: pl.DataFrame) -> dict:
    """
    Classic funnel: only counts a session as reaching a stage if it
    followed the strict order view -> cart -> purchase (each stage
    requires the previous stage to have occurred first in sequence).
    This is the naive assumption we are contrasting against.
    """
    total_sessions = sequences.height
    reached_view = 0
    reached_cart = 0
    reached_purchase = 0

    for path in sequences["path"]:
        seen_view = False
        seen_cart = False
        seen_purchase = False
        for ev in path:
            if ev == "view":
                seen_view = True
            elif ev == "cart" and seen_view:
                seen_cart = True
            elif ev == "purchase" and seen_cart:
                seen_purchase = True
        reached_view += int(seen_view)
        reached_cart += int(seen_cart)
        reached_purchase += int(seen_purchase)

    return {
        "total_sessions": total_sessions,
        "view": reached_view,
        "cart": reached_cart,
        "purchase": reached_purchase,
    }


def build_comparison_table(real: dict, classic: dict) -> pl.DataFrame:
    stages = ["view", "cart", "purchase"]
    rows = []
    for stage in stages:
        rows.append({
            "stage": stage,
            "classic_funnel_sessions": classic[stage],
            "classic_funnel_rate": round(classic[stage] / classic["total_sessions"], 4),
            "real_funnel_sessions": real[stage],
            "real_funnel_rate": round(real[stage] / real["total_sessions"], 4),
            "difference": real[stage] - classic[stage],
        })
    return pl.DataFrame(rows)


def run(input_path: str, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading and reconstructing sessions from {input_path} ...")
    sequences = load_sequences(input_path)
    print(f"Reconstructed {sequences.height:,} sessions")

    sequences.write_parquet(output_dir / "session_sequences.parquet")

    print("Building transition graph ...")
    graph = build_transition_graph(sequences)
    matrix_df = transition_matrix_to_df(graph)
    matrix_df.write_csv(output_dir / "transition_matrix.csv")
    print(f"Transition graph: {graph.number_of_nodes()} states, "
          f"{graph.number_of_edges()} transitions")

    print("Computing real vs classic funnel ...")
    real = real_funnel_from_sequences(sequences)
    classic = classic_funnel_from_sequences(sequences)
    comparison_df = build_comparison_table(real, classic)
    comparison_df.write_csv(output_dir / "real_vs_classic_funnel.csv")

    print("\nTransition matrix:")
    print(matrix_df)
    print("\nReal vs classic funnel comparison:")
    print(comparison_df)

    return graph, sequences, comparison_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build transition graph and real-path funnel")
    parser.add_argument(
        "--input", default="data/processed/cleaned_events.parquet",
        help="Path to Member A's cleaned_events.parquet"
    )
    parser.add_argument(
        "--output-dir", default="data/processed",
        help="Directory to write transition_matrix.csv, session_sequences.parquet, real_vs_classic_funnel.csv"
    )
    args = parser.parse_args()
    run(args.input, args.output_dir)