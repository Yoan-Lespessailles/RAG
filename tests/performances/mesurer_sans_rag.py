import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from langchain_ollama import ChatOllama


# Utiliser le même modèle et les mêmes réglages que le moteur RAG.
llm = ChatOllama(
    model="qwen3:4b-instruct",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    num_ctx=2048,
    num_predict=200,
)

questions = [
    "Combien coûte un flacon d’huile de limaille ?",
    "Vaincre la Veilleuse au combat suffit-il à mettre fin aux attaques définitivement ?",
    "Quel est le nom du frère d’Orven ?",
]

# Adapter la consigne à un assistant sans documents.
# On ne lui demande pas de répondre à partir d'extraits inexistants.
consigne = (
    "Réponds en français, brièvement. "
    "La question porte sur le scénario de jeu de rôle "
    "« La Cloche des roseaux », situé à Nacreval. "
    "Respecte les montants et leurs conditions. "
    "Si tu ne connais pas la réponse, indique-le sans inventer."
)

dossier = Path(__file__).resolve().parent
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
fichier_resultats = dossier / f"reponses_sans_rag_{horodatage}.json"

resultats = {
    "mode": "sans_rag",
    "modele": "qwen3:4b-instruct",
    "consigne": consigne,
    "requetes": [],
}

# Préparer Qwen avant de commencer les questions chronométrées.
print("Préparation de Qwen...", flush=True)

debut = perf_counter()
llm.invoke([("human", "Réponds uniquement : prêt.")])
resultats["preparation_qwen_s"] = perf_counter() - debut

for repetition in range(1, 4):
    for question in questions:
        print(f"\nRépétition {repetition} — {question}", flush=True)

        debut = perf_counter()

        # Chaque appel est indépendant.
        # Aucun PDF, passage retrouvé ou échange précédent n'est transmis.
        reponse = llm.invoke([
            ("system", consigne),
            ("human", question),
        ])

        duree = perf_counter() - debut

        resultats["requetes"].append({
            "repetition": repetition,
            "question": question,
            "reponse": reponse.content,
            "duree_s": duree,
        })

        # Enregistrer après chaque réponse pour conserver la progression.
        fichier_resultats.write_text(
            json.dumps(resultats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"Durée : {duree:.2f} s")
        print(f"Réponse : {reponse.content}")

print(f"\nRésultats enregistrés dans : {fichier_resultats}")