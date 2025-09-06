import pandas as pd
from sklearn.cluster import KMeans

def cluster_animals(data, n_clusters=7):
    """
    Cluster animals using KMeans based on numeric features (size, weight).
    """
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data['cluster'] = model.fit_predict(data.drop(columns=['name']))
    return data, model

def add_new_animal(data, model, new_animal):
    """
    Add a new animal and assign it to the closest cluster.
    """
    df_new = pd.DataFrame([new_animal])
    cluster = model.predict(df_new.drop(columns=['name']))[0]
    df_new['cluster'] = cluster
    return df_new

if __name__ == '__main__':
    # Example dataset
    animals = pd.DataFrame({
        'name': ['lion','tiger','dog','cat','cow','sheep','goat'],
        'size': [80, 75, 30, 20, 60, 40, 35],
        'weight': [190, 220, 20, 5, 700, 80, 60]
    })

    # Step 1: Cluster initial animals
    clustered, model = cluster_animals(animals)
    print("Initial clusters:\n", clustered)

    # Step 2: Add a new animal dynamically
    new_animal = {'name': 'horse', 'size': 70, 'weight': 500}
    new_df = add_new_animal(animals, model, new_animal)
    print("\nNew animal assigned:\n", new_df)
