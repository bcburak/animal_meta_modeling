import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

def initial_clustering(data, n_clusters=7):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data['cluster'] = model.fit_predict(data[['size', 'weight']])
    return data, model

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
        print("🚨 Yeni cluster açılıyor...")
        # Veri setine ekle
        data_plus = pd.concat([data.drop(columns=['cluster']), df_new], ignore_index=True)
        # KMeans'i yeniden çalıştır (cluster sayısı +1)
        model_new = KMeans(n_clusters=model.n_clusters+1, random_state=42, n_init=10)
        data_plus['cluster'] = model_new.fit_predict(data_plus[['size','weight']])
        return data_plus, model_new
    else:
        print("✅ Mevcut cluster'a atanıyor...")
        df_new['cluster'] = closest[0]
        return pd.concat([data, df_new], ignore_index=True), model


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

    # Yeni hayvan
    new_animal1 = {'name': 'horse', 'size': 3200, 'weight': 150000}  # çok farklı → yeni cluster açabilir
    new_animal2 = {'name': 'wolf', 'size': 50, 'weight': 45}        # benzer → mevcut cluster'a gider

    clustered, model = add_new_animal_with_threshold(clustered, model, new_animal1, threshold=500)
    print("\nYeni dataset (horse eklendi):")
    print(clustered)

    clustered, model = add_new_animal_with_threshold(clustered, model, new_animal2, threshold=500)
    print("\nYeni dataset (wolf eklendi):")
    print(clustered)
