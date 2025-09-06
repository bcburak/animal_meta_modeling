import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

def summarize_clusters(clustered_data):
    """
    Summarize clusters by calculating mean features for each cluster.
    """
    summary = clustered_data.groupby('cluster').mean(numeric_only=True)
    return summary

def build_meta_model(summary_df, threshold=50):
    """
    Build a graph of clusters based on similarity of average size/weight.
    threshold = maximum distance for linking clusters
    """
    G = nx.Graph()

    # Add clusters as nodes with attributes
    for cluster_id, row in summary_df.iterrows():
        G.add_node(cluster_id, size=row['size'], weight=row['weight'])

    # Compare each cluster pair
    clusters = summary_df.index.tolist()
    for i in range(len(clusters)):
        for j in range(i+1, len(clusters)):
            ci, cj = clusters[i], clusters[j]
            dist = abs(summary_df.loc[ci, 'size'] - summary_df.loc[cj, 'size']) \
                 + abs(summary_df.loc[ci, 'weight'] - summary_df.loc[cj, 'weight'])
            if dist < threshold:
                G.add_edge(ci, cj, weight=dist)

    return G

def plot_meta_model(G):
    """
    Visualize the cluster meta-model.
    """
    pos = nx.spring_layout(G, seed=42)
    labels = {node: f"Cluster {node}" for node in G.nodes()}
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=1500, node_color="lightblue", font_size=10)
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.show()

if __name__ == "__main__":
    # Example clustered data
    animals = pd.DataFrame({
        'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
        'size': [80, 75, 30, 20, 60, 40, 35],
        'weight': [190, 220, 20, 5, 700, 80, 60],
        'cluster': [0,0,1,1,2,2,2]
    })

    summary = summarize_clusters(animals)
    print("Cluster summaries:\n", summary)

    G = build_meta_model(summary, threshold=150)
    plot_meta_model(G)
