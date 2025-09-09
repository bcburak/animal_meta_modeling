# llm_explainer.py
import os
import json
from dotenv import load_dotenv
load_dotenv()  

def explain_cluster_with_template(summary):
    # Simple fallback explanation if no API key
    return f"Cluster {summary['id']}: {summary['memberCount']} animals (e.g. {', '.join(summary['members'][:3])}) with avg size {summary['avgSize']} and avg weight {summary['avgWeight']}."

def explain_clusters(summaries, model='gpt-4o-mini'):
    
    api_key = os.getenv("OPENAI_API_KEY") 
    explanations = {}
    if not api_key:
        print("[llm] OPENAI_API_KEY not set — using template fallback.")
        for s in summaries:
            explanations[s['id']] = explain_cluster_with_template(s)
        return explanations

    import openai
    openai.api_key = api_key
    for s in summaries:
        prompt = f"""Describe this animal cluster concisely:
                        Members sample: {', '.join(s['members'][:5])}
                        Avg size: {s['avgSize']}, Avg weight: {s['avgWeight']}
                        Return 1-2 short sentences."""
        try:
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[{"role":"system","content":"You summarize clusters of animals."},
                          {"role":"user","content":prompt}],
                temperature=0.6, max_tokens=120
            )
            explanations[s['id']] = resp['choices'][0]['message']['content'].strip()
        except Exception as e:
            explanations[s['id']] = explain_cluster_with_template(s) + f" (LLM error: {e})"
    return explanations
