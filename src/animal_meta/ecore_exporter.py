# ecore_exporter.py
import json
from pyecore.ecore import EPackage, EClass, EAttribute, EReference, EInt, EDouble, EString
from pyecore.resources import ResourceSet, URI
import pyecore.ecore as Ecore
import os, json
import math
import graphviz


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

def visualize_ecore(ecore_file, out_file="ecore_graph"):
    rset = ResourceSet()
    resource = rset.get_resource(URI(ecore_file))
    pkg = resource.contents[0]

    dot = graphviz.Digraph(comment="Ecore Model")
    dot.attr(rankdir="LR", size="8")

    for cls in pkg.eClassifiers:
        if isinstance(cls, Ecore.EClass):
            label = f"{cls.name}|"
            attrs = [f"+ {f.name}: {f.eType.name}" for f in cls.eStructuralFeatures if isinstance(f, Ecore.EAttribute)]
            refs = [f"+ {f.name} → {f.eType.name}" for f in cls.eStructuralFeatures if isinstance(f, Ecore.EReference)]
            label += "\\l".join(attrs + refs) + "\\l"
            dot.node(cls.name, f"{{ {label} }}", shape="record")

            for ref in [f for f in cls.eStructuralFeatures if isinstance(f, Ecore.EReference)]:
                dot.edge(cls.name, ref.eType.name, label=ref.name)

    dot.render(out_file, format="png", cleanup=True)
    print(f"[graphviz] Diagram exported to {out_file}.png")

# def visualize_ecore(ecore_file, out_file="ecore_graph"):
#     rset = ResourceSet()
#     resource = rset.get_resource(URI(ecore_file))
#     pkg = resource.contents[0]

#     dot = graphviz.Digraph(comment="Ecore Model")
#     dot.attr(rankdir="LR", size="8")

#     for cls in pkg.eClassifiers:
#         if isinstance(cls, ecore.EClass):
#             label = f"{cls.name}|"
#             attrs = [f"+ {f.name}: {f.eType.name}" for f in cls.eStructuralFeatures if isinstance(f, ecore.EAttribute)]
#             refs = [f"+ {f.name} → {f.eType.name}" for f in cls.eStructuralFeatures if isinstance(f, ecore.EReference)]
#             label += "\\l".join(attrs + refs) + "\\l"
#             dot.node(cls.name, f"{{ {label} }}", shape="record")

#             for ref in [f for f in cls.eStructuralFeatures if isinstance(f, ecore.EReference)]:
#                 dot.edge(cls.name, ref.eType.name, label=ref.name)

#     dot.render(out_file, format="png", cleanup=True)
#     print(f"[graphviz] Diagram exported to {out_file}.png")


