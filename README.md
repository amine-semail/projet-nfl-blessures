# Risque de blessure des joueurs NFL

Deux projets (Stat/Monte Carlo et Machine Learning) sur les mêmes données :
rapports de blessure officiels NFL, snaps joués et effectifs hebdomadaires,
saisons régulières 2013–2024, via [nflverse](https://github.com/nflverse/nflverse-data)
(attribution : nflverse, NFL, Pro Football Reference). Les données brutes ne sont
pas versionnées. Le contexte complet est dans `CLAUDE.md`.

## Tout relancer

```bash
pip install -r requirements.txt
```

```bash
python -m src.data          # télécharge ~40 fichiers dans data/raw/ (cache)
```

```bash
python -m src.features      # construit les tables et affiche les contrôles
```

```bash
python -m pytest -q tests
```

Les notebooks (`notebooks/stat/`, `notebooks/ml/`) se lancent depuis leur dossier ;
ils reconstruisent les tables (~15 s).

## Sur Google Colab

1. Colab → Fichier → Ouvrir un notebook → onglet **GitHub** → coller
   `https://github.com/aminesemail520-pixel/projet-nfl-blessures` (cocher « Include private repos »).
2. La 1re cellule clone le dépôt, installe les dépendances et télécharge les données.
   Le dépôt étant **privé**, le clone a besoin d'un token :
   - GitHub → Settings → Developer settings → Personal access tokens → *Fine-grained*,
     accès en lecture au dépôt `projet-nfl-blessures` ;
   - dans Colab : icône 🔑 (Secrets) → ajouter `GH_TOKEN` avec ce token, accès au notebook activé ;
   - remplacer la ligne `REPO_URL = ...` par :
     ```python
     from google.colab import userdata
     REPO_URL = f"https://{userdata.get('GH_TOKEN')}@github.com/aminesemail520-pixel/projet-nfl-blessures.git"
     ```
   Ne jamais écrire le token en clair dans un notebook enregistré.
3. Exécution → Tout exécuter. Pour sauvegarder : Fichier → Enregistrer une copie dans GitHub.
   Règle du binôme : un notebook par étape et par personne (évite les conflits).

## En Python

```python
from src.data import load_data
from src.features import build_tables

t = build_tables(load_data())
ps = t["ps"]          # joueur × saison : y (épisodes), snaps (exposition), covariables
episodes = t["episodes"]  # 1 ligne par épisode : games_missed (montant), censored
ml = t["ml"]          # joueur × match : features pré-match + cible `injured`
```
