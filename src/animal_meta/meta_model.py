# meta_model.py
import json
import numpy as np
import networkx as nx
import os

def summarize_clusters(animals_path='build/animals.json', clusters_path='build/clusters.json'):
    animals = json.load(open(animals_path, 'r', encoding='utf-8'))
    clusters = json.load(open(clusters_path, 'r', encoding='utf-8'))

    summaries = []
    for c in clusters:
        members = [a for a in animals if a.get('cluster')==c['id']]
        if members:
            avgSize = float(sum(m['size'] for m in members) / len(members))
            avgWeight = float(sum(m['weight'] for m in members) / len(members))
            memberNames = [m['name'] for m in members]
            summaries.append({'id': c['id'], 'memberCount': len(members),
                              'avgSize': avgSize, 'avgWeight': avgWeight,
                              'members': memberNames, 'centroid': c['centroid']})
        else:
            summaries.append({'id': c['id'], 'memberCount': 0,
                              'avgSize': None, 'avgWeight': None,
                              'members': [], 'centroid': c.get('centroid')})
    return summaries

def build_graph_from_summaries(summaries, link_threshold=150.0):
    try:
        G = nx.Graph()
        for s in summaries:
            G.add_node(s['id'], memberCount=s['memberCount'], avgSize=s['avgSize'],
                    avgWeight=s['avgWeight'], members=s['members'])

        # link clusters if centroid distance < link_threshold
        for i in range(len(summaries)):
            for j in range(i+1, len(summaries)):
                c1 = np.array(summaries[i]['centroid'])
                c2 = np.array(summaries[j]['centroid'])
                dist = float(np.linalg.norm(c1 - c2))
                if dist < link_threshold:
                    G.add_edge(summaries[i]['id'], summaries[j]['id'], weight=dist)
    except Exception as e:
        print(f"[meta_model] Error building graph: {e}")
        G = nx.Graph()
    return G

def export_meta(G, out_dir='build/metamodel'):
    os.makedirs(out_dir, exist_ok=True)

    nodes = []
    for n, attrs in G.nodes(data=True):
        clean_attrs = {}
        for k, v in attrs.items():
            if isinstance(v, list):
                clean_attrs[k] = ",".join(map(str, v))  
            else:
                clean_attrs[k] = v
        nodes.append({'id': n, **clean_attrs})

    edges = []
    for u, v, attrs in G.edges(data=True):
        clean_attrs = {}
        for k, v2 in attrs.items():
            if isinstance(v2, list):
                clean_attrs[k] = ",".join(map(str, v2)) 
            else:
                clean_attrs[k] = v2
        edges.append({'source': u, 'target': v, **clean_attrs})

    # JSON dosyasına yaz
    with open(os.path.join(out_dir, 'metamodel.json'), 'w', encoding='utf-8') as f:
        json.dump({'nodes': nodes, 'edges': edges}, f, ensure_ascii=False, indent=2)

    H = nx.DiGraph()
    for n, attrs in G.nodes(data=True):
        H.add_node(n, **{k: (",".join(map(str, v)) if isinstance(v, list) else v) for k, v in attrs.items()})
    for u, v, attrs in G.edges(data=True):
        H.add_edge(u, v, **{k: (",".join(map(str, v2)) if isinstance(v2, list) else v2) for k, v2 in attrs.items()})

    nx.write_graphml(H, os.path.join(out_dir, 'metamodel.graphml'))

    print("[meta_model] Exported metamodel.json and metamodel.graphml")

# import pandas as pd
# import networkx as nx
# import matplotlib.pyplot as plt

# def summarize_clusters(clustered_data):
#     """
#     Summarize clusters by calculating mean features for each cluster.
#     """
#     summary = clustered_data.groupby('cluster').mean(numeric_only=True)
#     return summary

# def build_meta_model(summary_df, threshold=50):
#     """
#     Build a graph of clusters based on similarity of average size/weight.
#     threshold = maximum distance for linking clusters
#     """
#     G = nx.Graph()

#     # Add clusters as nodes with attributes
#     for cluster_id, row in summary_df.iterrows():
#         G.add_node(cluster_id, size=row['size'], weight=row['weight'])

#     # Compare each cluster pair
#     clusters = summary_df.index.tolist()
#     for i in range(len(clusters)):
#         for j in range(i+1, len(clusters)):
#             ci, cj = clusters[i], clusters[j]
#             dist = abs(summary_df.loc[ci, 'size'] - summary_df.loc[cj, 'size']) \
#                  + abs(summary_df.loc[ci, 'weight'] - summary_df.loc[cj, 'weight'])
#             if dist < threshold:
#                 G.add_edge(ci, cj, weight=dist)

#     return G

# def plot_meta_model(G):
#     """
#     Visualize the cluster meta-model.
#     """
#     pos = nx.spring_layout(G, seed=42)
#     labels = {node: f"Cluster {node}" for node in G.nodes()}
#     nx.draw(G, pos, with_labels=True, labels=labels, node_size=1500, node_color="lightblue", font_size=10)
#     edge_labels = nx.get_edge_attributes(G, 'weight')
#     nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
#     plt.show()

# if __name__ == "__main__":
#     # Example clustered data
#     animals = pd.DataFrame({
#         'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
#         'size': [80, 75, 30, 20, 60, 40, 35],
#         'weight': [190, 220, 20, 5, 700, 80, 60],
#         'cluster': [0,0,1,1,2,2,2]
#     })

#     summary = summarize_clusters(animals)
#     print("Cluster summaries:\n", summary)

#     G = build_meta_model(summary, threshold=150)
#     plot_meta_model(G)
