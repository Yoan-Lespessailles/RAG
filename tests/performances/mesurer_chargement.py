import argparse
import json
import resource
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# Retrouver la racine, même si le script est dans
# tests/performances/ ou tests/extraction_pdf/performances/.
racine = next(
    (
        dossier
        for dossier in Path(__file__).resolve().parents
        if (dossier / "moteur_rag.py").is_file()
    ),
    None,
)

if racine is None:
    raise FileNotFoundError("Impossible de retrouver moteur_rag.py.")

sys.path.insert(0, str(racine))

from moteur_rag import charger_moteur


# Choisir le nombre de documents depuis la commande de lancement.
arguments = argparse.ArgumentParser()
arguments.add_argument("nombre", type=int, choices=[1, 3, 5])
options = arguments.parse_args()

# Lots emboîtés : chaque lot conserve les documents du précédent.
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

mesures = {}
moteur = charger_moteur(fichiers_pdf=fichiers, mesures=mesures)

# Vérifier que chaque PDF a réellement fourni des passages.
# Compter des fichiers sans vérifier leur indexation serait trompeur.
index = moteur[0]
passages_par_document = Counter()

for identifiant in index.index_to_docstore_id.values():
    document = index.docstore.search(identifiant)
    passages_par_document[document.metadata["source"]] += 1

for fichier in fichiers:
    if passages_par_document[fichier.name] == 0:
        raise ValueError(
            f"Aucun passage indexé pour {fichier.name}. "
            "Vérifie les titres de section dans ce PDF."
        )

mesures["passages_par_document"] = dict(passages_par_document)
mesures["fichiers"] = [fichier.name for fichier in fichiers]
mesures["taille_pdf_totale_octets"] = sum(
    fichier.stat().st_size for fichier in fichiers
)

# Maximum de mémoire résidente du processus Python depuis son démarrage.
# Sous Linux, ru_maxrss est exprimé en Kio.
# Cela inclut les imports et les modèles, mais pas le service Ollama.
mesures["pic_rss_python_mio"] = (
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
)

# Un nom daté évite d’écraser les résultats précédents.
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
sortie = Path(__file__).resolve().parent / (
    f"chargement_{options.nombre}_pdf_{horodatage}.json"
)

sortie.write_text(
    json.dumps(mesures, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(mesures, ensure_ascii=False, indent=2))
print(f"\nRésultats enregistrés dans : {sortie}")