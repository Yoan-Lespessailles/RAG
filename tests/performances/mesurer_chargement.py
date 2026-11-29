import json
import resource
import sys
from pathlib import Path

# Permettre l’import du moteur situé à la racine du projet.
racine = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(racine))

from moteur_rag import charger_moteur


# Commencer avec le scénario initial uniquement.
fichiers = [
    racine / "documents" / "la_cloche_des_roseaux.pdf"
]

mesures = {}

# Charger le corpus et conserver le moteur en mémoire jusqu’au relevé.
moteur = charger_moteur(
    fichiers_pdf=fichiers,
    mesures=mesures,
)

# Sous Linux, ru_maxrss est exprimé en Kio.
# Il indique le maximum de RAM résidente atteint par ce processus Python, depuis son démarrage, imports et chargement des modèles compris.
mesures["pic_rss_python_mio"] = (
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
)

# Conserver les résultats dans un fichier distinct.
sortie = Path(__file__).resolve().parent / "chargement_1_pdf.json"

sortie.write_text(
    json.dumps(mesures, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(mesures, ensure_ascii=False, indent=2))
print(f"\nRésultats enregistrés dans : {sortie}")