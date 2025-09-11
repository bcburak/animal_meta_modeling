import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt
import os, json
from joblib import dump
from meta_model import summarize_clusters, build_graph_from_summaries, export_meta
from llm_explainer import explain_clusters
from ecore_exporter import export_summaries_to_ecore, visualize_ecore

def initial_clustering(data, n_clusters=7):
    df = pd.DataFrame(data)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = model.fit_predict(df[['size', 'weight']])
    return df, model

def plot_clusters(data, model, new_animal=None, title="Clusters"):
   
    plt.figure(figsize=(8,6))

    # Colors for Clusters
    for cluster_id in range(model.n_clusters):
        cluster_points = data[data['cluster'] == cluster_id]
        plt.scatter(cluster_points['size'], cluster_points['weight'], label=f"Cluster {cluster_id}")
    
    # Center of Clusters
    centers = model.cluster_centers_
    plt.scatter(centers[:,0], centers[:,1], c='black', marker='X', s=200, label="Centers")

    # Yeni hayvan varsa göster
    if new_animal is not None:
        plt.scatter(new_animal['size'], new_animal['weight'], c='red', marker='*', s=300, label=new_animal['name'])
    
    plt.xlabel("Size")
    plt.ylabel("Weight")
    plt.title(title)
    plt.legend()
    plt.show()

def add_new_animal_with_threshold(data, model, new_animal, threshold=500):
    """    
    threshold: minimum distance cebter of cluster 
    """
    df_new = pd.DataFrame([new_animal])
    
    # dinf nearest cluster center and distance
    closest, distances = pairwise_distances_argmin_min(
        df_new[['size','weight']], 
        model.cluster_centers_
    )
    min_dist = distances[0]

    print(f"Nearest cluster distance is : {min_dist:.2f} for the new Animal {new_animal['name']} ")
    
    if min_dist > threshold:
        print("New cluster opening...")
        
        data_plus = pd.concat([data.drop(columns=['cluster']), df_new], ignore_index=True)
       
        model_new = KMeans(n_clusters=model.n_clusters+1, random_state=42, n_init=10)
        data_plus['cluster'] = model_new.fit_predict(data_plus[['size','weight']])
        plot_clusters(data_plus, model_new, new_animal, title=f"After adding {new_animal['name']} (new cluster)")
        return data_plus, model_new
    else:
        print("Assign one of the cluster...")
        df_new['cluster'] = closest[0]
        data_new = pd.concat([data, df_new], ignore_index=True)
        plot_clusters(data_new, model, new_animal, title=f"After adding {new_animal['name']} (existing cluster)")
        return data_new, model

def save_build_outputs(data, model, build_dir="build"):
  
    os.makedirs(build_dir, exist_ok=True)

    # 1. Model
    model_path = os.path.join(build_dir, "kmeans_model.joblib")
    dump(model, model_path)
    print(f"Model recorded: {model_path}")

    animals_path = os.path.join(build_dir, "animals.json")
    data.to_json(animals_path, orient="records", indent=2)
    print(f"Animals recorded: {animals_path}")

    clusters = [
        {"id": i, "center_size": float(center[0]), "center_weight": float(center[1])}
        for i, center in enumerate(model.cluster_centers_)
    ]
    clusters = []
    for i, center in enumerate(model.cluster_centers_):
        members = i
        centroid = model.cluster_centers_[i].tolist()
        clusters.append({'id': i, 'members': members, 'centroid': centroid})
    clusters_path = os.path.join(build_dir, "clusters.json")
    with open(clusters_path, "w", encoding="utf-8") as f:
        json.dump(clusters, f, indent=2)
    print(f"Clusters recorded: {clusters_path}")


if __name__ == "__main__":
    # animals = pd.DataFrame({
    #     'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
    #     'size': [80, 75, 30, 20, 60, 40, 35],
    #     'weight': [190, 220, 20, 5, 700, 80, 60]
    # })
    #print("animals DataFrame:",animals);
    input_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'animals_100.json')
    animals = json.load(open(input_path, 'r', encoding='utf-8'))

    print("animals DataFrame 2:",animals);
    clustered, model = initial_clustering(animals, n_clusters=7)
    print("initial clusters:")
    print(clustered)
    plot_clusters(clustered, model, title="Initial clusters")

    # New animals
    # new_animal1 = {'name': 'horse', 'size': 3200, 'weight': 150000}
    new_animal2 = {'name': 'wolf', 'size': 50, 'weight': 45}

    #clustered, model = add_new_animal_with_threshold(clustered, model, new_animal1, threshold=500)
    clustered, model = add_new_animal_with_threshold(clustered, model, new_animal2, threshold=500)

    save_build_outputs(clustered, model);

    summaries = summarize_clusters()
 
    explanations = explain_clusters(summaries)
    print("Cluster explanations:", explanations)
    print("Summaries before attaching explanations:", summaries)
    # for s in summaries:
    #     s['explanation'] = explanations.get(s['id'],'')
   
    G = build_graph_from_summaries(summaries)
    export_meta(G)

    export_summaries_to_ecore(summaries)
    # Kullanım
    visualize_ecore("build/metamodel/AnimalCluster.ecore")
    print("End-to-end finished.")
