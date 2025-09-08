
# orchestrator.py
from animal_meta.build_initial_model import build_initial_model
from animal_meta.incremental_update import incremental_update
from animal_meta.recluster import recluster
from animal_meta.meta_model import summarize_clusters, build_graph_from_summaries, export_meta
from animal_meta.llm_explainer import explain_clusters
from animal_meta.ecore_exporter import export_summaries_to_ecore

def run_end_to_end(new_item_path='data/new_animal.json', threshold=80.0, k=7):
    # 1) initial model (skip if built)
    build_initial_model(k=k)
    # 2) incremental update with 101st animal
    inc = incremental_update(new_item_path=new_item_path, threshold=threshold)
    print("Incremental result:", inc)
    if inc['status'] == 'candidate':
        print("Candidate created. Optionally run recluster() now or later.")
        # you may call recluster() here if you want automatic re-clustering:
        # recluster(k=k)
    # 3) build meta-model
    summaries = summarize_clusters()
    # attach explanations
    explanations = explain_clusters(summaries)
    print("Cluster explanations:", explanations)
    print("Sample explanation for cluster 0:", explanations.get(0,''))
    print("Summaries before attaching explanations:", summaries)
    for s in summaries:
        s['explanation'] = explanations.get(s['id'],'')
    # 4) graph export
    G = build_graph_from_summaries(summaries)
    export_meta(G)
    # 5) ecore export
    export_summaries_to_ecore(summaries)
    print("End-to-end finished.")

if __name__ == "__main__":
    run_end_to_end()















# import pandas as pd
# from sklearn.cluster import KMeans
# from sklearn.cluster import DBSCAN
# from sklearn.preprocessing import StandardScaler

# def cluster_animals(data, n_clusters=7):
#     """
#     Cluster animals using KMeans based on numeric features (size, weight).
#     """
#     model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#     data['cluster'] = model.fit_predict(data.drop(columns=['name']))
#     return data, model

# def add_new_animal(data, model, new_animal):
#     """
#     Add a new animal and assign it to the closest cluster.
#     """
#     df_new = pd.DataFrame([new_animal])
#     cluster = model.predict(df_new.drop(columns=['name']))[0]
#     df_new['cluster'] = cluster
#     return df_new

# if __name__ == '__main__':
#     # Example dataset
#     animals = pd.DataFrame({
#         'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
#         'size': [80, 75, 30, 20, 60, 40, 35],
#         'weight': [190, 220, 20, 5, 700, 80, 60]
#     })



#Bu yeni cluster acıyor KMeans ile
    # k = 3
    # model = KMeans(n_clusters=k, random_state=42, n_init=10)
    # animals['cluster'] = model.fit_predict(animals[['size','weight']])

    # print("İlk clustering:")
    # print(animals)

    # # Yeni hayvan
    # new_animal = pd.DataFrame([{'name': 'horse', 'size': 32, 'weight': 150}])

    # # KMeans'i tekrar çalıştır (x+1 cluster)
    # animals_plus = pd.concat([animals.drop(columns=['cluster']), new_animal], ignore_index=True)
    # model_new = KMeans(n_clusters=k+1, random_state=42, n_init=10)
    # animals_plus['cluster'] = model_new.fit_predict(animals_plus[['size','weight']])

    # print("\nYeni clustering (k+1):")
    # print(animals_plus)

    # X = animals[['size','weight']]
    # X_scaled = StandardScaler().fit_transform(X)

    # # DBSCAN uygula
    # db = DBSCAN(eps=1.5, min_samples=2).fit(X_scaled)
    # animals['cluster'] = db.labels_
    # print(animals)
    # print("Initial animals:\n", animals)
    # # Step 1: Cluster initial animals
    # clustered, model = cluster_animals(animals)
    # print("Initial clusters:\n", clustered)

    # # Step 2: Add a new animal dynamically
    # new_animal = {'name': 'horse', 'size': 3200, 'weight': 150000}
    # new_df = add_new_animal(animals, model, new_animal)
    # print("\nNew animal assigned:\n", new_df)

#Bu yeni cluster acıyor KMeans ile




# import pandas as pd
# import networkx as nx
# import matplotlib.pyplot as plt
# from sklearn.cluster import KMeans


# def cluster_animals(data, n_clusters=7):
#     """
#     Cluster animals using KMeans based on numeric features (size, weight).
#     """
#     model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#     data['cluster'] = model.fit_predict(data.drop(columns=['name']))
#     return data, model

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

# def attach_explanations(G, explanations):
#     """
#     Attach LLM-generated explanations to graph nodes.
#     """
#     for node in G.nodes():
#         if node in explanations:
#             G.nodes[node]['explanation'] = explanations[node]

# def plot_meta_model(G):
#     """
#     Visualize the cluster meta-model with explanations.
#     """
#     pos = nx.spring_layout(G, seed=42)
#     labels = {node: f"Cluster {node}\n{G.nodes[node].get('explanation','')}" for node in G.nodes()}
    
#     nx.draw(
#         G, pos,
#         with_labels=True,
#         labels=labels,
#         node_size=2500,
#         node_color="lightblue",
#         font_size=8,
#         font_weight="bold"
#     )

#     edge_labels = nx.get_edge_attributes(G, 'weight')
#     nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)
#     plt.show()

# if __name__ == "__main__":
#     # Example clustered data
#     animals = pd.DataFrame({
#         'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
#         'size': [80, 75, 30, 20, 60, 40, 35],
#         'weight': [190, 220, 20, 5, 700, 80, 60],
#         'cluster': [0,0,1,1,2,2,2]
#     })

#     cluster_animals(animals, n_clusters=7)
#     summary = summarize_clusters(animals)
#     print("Cluster summaries:\n", summary)

#     G = build_meta_model(summary, threshold=150)

#     # Fake explanations for demo (replace with llm_explainer output)
#     fake_explanations = {
#         0: "Large carnivores (e.g., lions, tigers)",
#         1: "Small domestic animals (cats, dogs)",
#         2: "Farm animals (cows, sheep, goats)"
#     }
#     attach_explanations(G, fake_explanations)

#     plot_meta_model(G)
