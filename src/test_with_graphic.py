import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt
import os, json
from joblib import dump

def initial_clustering(data, n_clusters=7):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data['cluster'] = model.fit_predict(data[['size', 'weight']])
    return data, model

def plot_clusters(data, model, new_animal=None, title="Clusters"):
    """
    Kümeleme sonuçlarını 2D grafikle göster.
    """
    plt.figure(figsize=(8,6))

    # Clusterlara göre renklendir
    for cluster_id in range(model.n_clusters):
        cluster_points = data[data['cluster'] == cluster_id]
        plt.scatter(cluster_points['size'], cluster_points['weight'], label=f"Cluster {cluster_id}")
    
    # Cluster merkezlerini çiz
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
    Yeni hayvanı mevcut clusterlara ata veya çok uzaksa yeni cluster aç.
    threshold: cluster merkezine minimum uzaklık eşiği
    """
    df_new = pd.DataFrame([new_animal])
    
    # En yakın cluster merkezi ve uzaklığı bul
    closest, distances = pairwise_distances_argmin_min(
        df_new[['size','weight']], 
        model.cluster_centers_
    )
    min_dist = distances[0]

    print(f"Yeni hayvan {new_animal['name']} için en yakın cluster mesafesi: {min_dist:.2f}")
    
    if min_dist > threshold:
        print("Yeni cluster açılıyor...")
        # Veri setine ekle
        data_plus = pd.concat([data.drop(columns=['cluster']), df_new], ignore_index=True)
        # KMeans'i yeniden çalıştır (cluster sayısı +1)
        model_new = KMeans(n_clusters=model.n_clusters+1, random_state=42, n_init=10)
        data_plus['cluster'] = model_new.fit_predict(data_plus[['size','weight']])
        plot_clusters(data_plus, model_new, new_animal, title=f"After adding {new_animal['name']} (new cluster)")
        return data_plus, model_new
    else:
        print("Mevcut cluster'a atanıyor...")
        df_new['cluster'] = closest[0]
        data_new = pd.concat([data, df_new], ignore_index=True)
        plot_clusters(data_new, model, new_animal, title=f"After adding {new_animal['name']} (existing cluster)")
        return data_new, model

def save_build_outputs(data, model, build_dir="build"):
    """
    Son cluster edilmiş hali diske kaydet:
    - model -> joblib
    - animals -> json
    - clusters -> json
    """
    os.makedirs(build_dir, exist_ok=True)

    # 1. Model
    model_path = os.path.join(build_dir, "kmeans_model.joblib")
    dump(model, model_path)
    print(f"✅ Model kaydedildi: {model_path}")

    # 2. Animals JSON
    animals_path = os.path.join(build_dir, "animals.json")
    data.to_json(animals_path, orient="records", indent=2)
    print(f"✅ Animals kaydedildi: {animals_path}")

    # 3. Cluster merkezleri
    clusters = [
        {"id": i, "center_size": float(center[0]), "center_weight": float(center[1])}
        for i, center in enumerate(model.cluster_centers_)
    ]
    clusters_path = os.path.join(build_dir, "clusters.json")
    with open(clusters_path, "w", encoding="utf-8") as f:
        json.dump(clusters, f, indent=2)
    print(f"✅ Clusters kaydedildi: {clusters_path}")


if __name__ == "__main__":
    # Başlangıç dataset
    animals = pd.DataFrame({
        'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
        'size': [80, 75, 30, 20, 60, 40, 35],
        'weight': [190, 220, 20, 5, 700, 80, 60]
    })

    clustered, model = initial_clustering(animals, n_clusters=3)
    print("İlk kümeler:")
    print(clustered)
    plot_clusters(clustered, model, title="Initial clusters")

    # Yeni hayvanlar
    new_animal1 = {'name': 'horse', 'size': 3200, 'weight': 150000}
    new_animal2 = {'name': 'wolf', 'size': 50, 'weight': 45}

    clustered, model = add_new_animal_with_threshold(clustered, model, new_animal1, threshold=500)
    clustered, model = add_new_animal_with_threshold(clustered, model, new_animal2, threshold=500)

    # Son çıktıları build klasörüne kaydet
    save_build_outputs(clustered, model)
