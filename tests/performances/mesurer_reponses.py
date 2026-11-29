import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil


racine = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(racine))

from moteur_rag import charger_moteur, repondre


arguments = argparse.ArgumentParser()
arguments.add_argument("nombre", type=int, choices=[1, 3, 5])
options = arguments.parse_args()

noms = [
    "la_cloche_des_roseaux.pdf",
    "01_creation_personnages_nacreval.pdf",
    "02_equipement_tarifs_nacreval.pdf",
    "03_butin_recompenses_nacreval.pdf",
    "04_lieux_notables_nacreval.pdf",
]

fichiers = [
    racine / "documents" / nom
    for nom in noms[:options.nombre]
]

questions = [
    "Combien coûte un flacon d’huile de limaille ?",
    "Vaincre la Veilleuse au combat suffit-il à mettre fin aux attaques définitivement ?",
    "Quel est le nom du frère d’Orven ?",
]

mesures_chargement = {}
moteur = charger_moteur(
    fichiers_pdf=fichiers,
    mesures=mesures_chargement,
)

processus_python = psutil.Process()

# Repérer le service Ollama.
# Ses processus enfants seront recherchés à chaque relevé.
services_ollama = []

for processus in psutil.process_iter(["name"]):
    try:
        if processus.info["name"] == "ollama":
            services_ollama.append(processus)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        continue


def relever_memoire():
    """Relever la RAM résidente, en Mio, de Python et d’Ollama."""
    python_mio = processus_python.memory_info().rss / 1024**2

    processus_ollama = {}
    lecture_complete = bool(services_ollama)

    for service in services_ollama:
        try:
            processus_ollama[service.pid] = service

            for enfant in service.children(recursive=True):
                processus_ollama[enfant.pid] = enfant

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            lecture_complete = False

    total_octets = 0

    for processus in processus_ollama.values():
        try:
            total_octets += processus.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            lecture_complete = False

    # Ne pas présenter une lecture incomplète comme une mesure fiable.
    ollama_mio = (
        total_octets / 1024**2 if lecture_complete else None
    )

    return {
        "python_rss_mio": python_mio,
        "ollama_somme_rss_mio": ollama_mio,
    }


def mesurer_appel(fonction):
    """Chronométrer un appel et échantillonner sa mémoire."""
    echantillons = []
    arret = Event()

    def surveiller():
        while not arret.wait(0.2):
            echantillons.append(relever_memoire())

    echantillons.append(relever_memoire())
    surveillance = Thread(target=surveiller, daemon=True)
    surveillance.start()

    debut = perf_counter()

    try:
        resultat = fonction()
    finally:
        duree = perf_counter() - debut
        arret.set()
        surveillance.join()
        echantillons.append(relever_memoire())

    valeurs_ollama = [
        point["ollama_somme_rss_mio"]
        for point in echantillons
        if point["ollama_somme_rss_mio"] is not None
    ]

    mesures = {
        "duree_s": duree,
        "pic_python_rss_echantillonne_mio": max(
            point["python_rss_mio"] for point in echantillons
        ),
        "pic_ollama_somme_rss_echantillonne_mio": (
            max(valeurs_ollama)
            if len(valeurs_ollama) == len(echantillons)
            else None
        ),
        "nombre_echantillons": len(echantillons),
    }

    return resultat, mesures


# Faire un premier appel distinct pour préparer Qwen.
# Il peut inclure le chargement du modèle si celui-ci n’était pas résident.
print("\nPréparation de Qwen...", flush=True)

_, mesures_preparation_qwen = mesurer_appel(
    lambda: moteur[2].invoke([
        ("human", "Réponds uniquement : prêt.")
    ])
)

resultats = {
    "nombre_documents": options.nombre,
    "chargement": mesures_chargement,
    "preparation_qwen": mesures_preparation_qwen,
    "intervalle_memoire_s": 0.2,
    "requetes": [],
}

horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
sortie = Path(__file__).resolve().parent / (
    f"reponses_{options.nombre}_pdf_{horodatage}.json"
)

# Trois séries des mêmes questions, sans historique de conversation.
for repetition in range(1, 4):
    for question in questions:
        print(
            f"\nSérie {repetition}/3 — {question}",
            flush=True,
        )

        (texte, sources), mesures = mesurer_appel(
            lambda: repondre(question, moteur)
        )

        resultats["requetes"].append({
            "repetition": repetition,
            "question": question,
            "reponse": texte,
            "sources": [
                dict(document.metadata) for document in sources
            ],
            **mesures,
        })

        # Sauvegarder après chaque réponse pour conserver la progression.
        sortie.write_text(
            json.dumps(resultats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"Durée : {mesures['duree_s']:.2f} s")
        print(f"Réponse : {texte}")

print(f"\nRésultats enregistrés dans : {sortie}")