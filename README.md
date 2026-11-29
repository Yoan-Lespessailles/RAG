# Assistant RAG — La Cloche des roseaux

Assistant local permettant d’interroger une bibliothèque de PDF sur un
scénario de jeu de rôle fictif situé à Nacreval.

L’application génère une réponse en français et affiche les passages
documentaires transmis au modèle, avec leur fichier, leur page et leur section.

## Fonctionnement

Le traitement comprend deux phases.

Lors du chargement :
- extraction du texte des PDF avec PyMuPDF ;
- découpage par section, puis subdivision des sections longues ;
- calcul des embeddings et construction d’un index FAISS en mémoire.

Pour chaque question :
- transformation de la question en vecteur ;
- recherche des huit passages les plus proches ;
- reclassement avec un CrossEncoder et sélection de quatre extraits ;
- génération de la réponse avec Qwen via Ollama.

Le moteur est conservé en mémoire grâce au cache Streamlit.
Les questions sont indépendantes : les échanges précédents ne sont pas
transmis au modèle.

## Modèles utilisés

- Embeddings : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Reclassement : cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
- Génération : qwen3:4b-instruct, disponible dans l’installation Ollama du projet

Les modèles d’embeddings et de reclassement fonctionnent sur CPU.

## Organisation du projet

- `app.py` : interface Streamlit.
- `moteur_rag.py` : préparation du corpus, recherche et génération.
- `documents/` : scénario et compléments PDF.
- `tests/extraction_pdf/` : essais d’extraction et de recherche sur les PDF.
- `tests/recherche_vectorielle/` : premiers essais sur des textes courts.
- `tests/performances/` : scripts de mesure et résultats JSON.
- `requirements.txt` : versions des bibliothèques Python de l’environnement.

## Environnement testé

- Linux Mint
- Python 3.12
- Intel Core i5-4278U
- 7,7 Gio de RAM
- Exécution sur CPU
- Ollama accessible à l’adresse http://127.0.0.1:11434

## Préparer l’environnement Python

Depuis la racine du projet :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

L’index supplémentaire permet de rechercher les distributions CPU de
PyTorch lorsque la version enregistrée dans requirements.txt le nécessite.

Les premiers chargements des modèles Hugging Face nécessitent une connexion
Internet et de l’espace disque pour leur téléchargement.

## Vérifier Ollama

Ollama doit être installé et son service actif.

```bash
ollama list
```

Vérifier que le modèle `qwen3:4b-instruct` est présent.
Le nom configuré dans `moteur_rag.py` doit correspondre au modèle installé.

## Lancer l’application

Depuis la racine du projet, avec le venv actif :

```bash
python -m streamlit run app.py
```

Ouvrir l’adresse indiquée dans le terminal, puis saisir une question.

Exemples :
- Combien coûte un flacon d’huile de limaille ?
- Combien faut-il verser pour louer la barque, caution comprise ?
- Vaincre la Veilleuse au combat suffit-il à arrêter les attaques définitivement ?

Les passages transmis au modèle sont consultables sous la réponse.

Pour arrêter Streamlit, utiliser Ctrl+C dans le terminal.
Cela n’arrête pas le service Ollama.

## Base documentaire

Le dossier `documents/` contient :
- le scénario La Cloche des roseaux ;
- la création de personnages ;
- l’équipement et les tarifs ;
- le butin et les récompenses ;
- les lieux notables.

Ces documents fictifs utilisent des règles maison.

L’extracteur reconnaît les titres de section à partir de leur taille de
police, fixée à 13 points dans ce corpus. Il n’est donc pas adapté
automatiquement à n’importe quel PDF.

Après une modification des PDF, redémarrer Streamlit pour reconstruire le moteur.

## Expérimentations

Arrêter Streamlit avant les mesures pour éviter de maintenir un second
moteur RAG en mémoire. Laisser Ollama actif.

Mesurer le chargement pour chaque taille de corpus :

```bash
python tests/performances/mesurer_chargement.py 1
python tests/performances/mesurer_chargement.py 3
python tests/performances/mesurer_chargement.py 5
```

Mesurer les réponses avec RAG :

```bash
python tests/performances/mesurer_reponses.py 1
python tests/performances/mesurer_reponses.py 3
python tests/performances/mesurer_reponses.py 5
```

Mesurer les réponses sans RAG :

```bash
python tests/performances/mesurer_sans_rag.py
```

Les résultats sont enregistrés dans des fichiers JSON datés.

## Limites

La recherche peut manquer un passage utile. Le reclassement ne peut
sélectionner que parmi les huit candidats retrouvés par FAISS.

Le modèle peut produire une réponse incomplète ou incorrecte malgré les
consignes. Les sources affichées permettent de contrôler son fondement
documentaire, mais ne garantissent pas son exactitude.

Les premières exécutions peuvent être sensiblement plus lentes que les
suivantes. Les mesures dépendent du matériel et de l’état des caches.

L’évaluation porte sur une petite bibliothèque et quelques questions :
elle ne permet pas de généraliser les performances à un corpus important.