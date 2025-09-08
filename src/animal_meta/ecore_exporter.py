# ecore_exporter.py
import json
from pyecore.ecore import EPackage, EClass, EAttribute, EReference, EInt, EDouble, EString
from pyecore.resources import ResourceSet, URI
import os, json
import math


def export_summaries_to_ecore(summaries, out_dir='build/metamodel'):
    os.makedirs(out_dir, exist_ok=True)

    # 1) Metamodel (.ecore)
    pkg = EPackage('animalclusters', nsURI='http://animalclusters.ecore', nsPrefix='ac')

    Cluster = EClass('Cluster')
    Cluster.eStructuralFeatures.append(EAttribute('clusterId', EInt))
    Cluster.eStructuralFeatures.append(EAttribute('memberCount', EInt))
    Cluster.eStructuralFeatures.append(EAttribute('avgSize', EDouble))
    Cluster.eStructuralFeatures.append(EAttribute('avgWeight', EDouble))
    Cluster.eStructuralFeatures.append(EAttribute('members', EString))  # JSON string olarak
    Cluster.eStructuralFeatures.append(EAttribute('explanation', EString))

    similarRef = EReference('similarTo', Cluster, upper=-1, containment=False)
    Cluster.eStructuralFeatures.append(similarRef)

    pkg.eClassifiers.append(Cluster)

    rset = ResourceSet()
    ecore_res = rset.create_resource(URI(os.path.join(out_dir, 'AnimalCluster.ecore')))
    ecore_res.append(pkg)
    ecore_res.save()
    print(f"[ecore] Metamodel saved: {out_dir}/AnimalCluster.ecore")

    model_res = rset.create_resource(URI(os.path.join(out_dir, 'AnimalCluster.xmi')))

    cluster_objs = {}
    for s in summaries:
        c = Cluster()
        c.clusterId = int(s['id'])
        c.memberCount = int(s['memberCount'] or 0)
        c.avgSize = float(s['avgSize'] or 0.0)
        c.avgWeight = float(s['avgWeight'] or 0.0)
        c.members = json.dumps(s.get('members', []), ensure_ascii=False)
        c.explanation = s.get('explanation', '')
        model_res.append(c)
        cluster_objs[s['id']] = (c, s['centroid'])

    # Similarity edges: Öklid distance nearest edges
    for id1, (c1, centroid1) in cluster_objs.items():
        nearest = None
        min_dist = float('inf')
        for id2, (c2, centroid2) in cluster_objs.items():
            if id1 == id2:
                continue
            dist = math.dist(centroid1, centroid2)
            if dist < min_dist:
                min_dist = dist
                nearest = c2
        if nearest:
            c1.similarTo.append(nearest)

    model_res.save()
    print(f"[ecore] Model saved: {out_dir}/AnimalCluster.xmi")


