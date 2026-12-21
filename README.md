# The-Geologic-Enhanced-Mapping-System

Ce dépôt a pour but de présenter le travail réalisé sur le challenge "The Geologic Enhanced Mapping System" : https://www.drivendata.org/competitions/306/competition-doe-gems/data/

## Notebook de présentation

[`Projet_GEMS_notebook_presentation.ipynb`](Projet_GEMS_notebook_presentation.ipynb) reprend tout le projet, version par version (V1 à V6). Il contient déjà tous les résultats : on peut le lire sans rien installer.

### L'exécuter

Les modèles entraînés sont fournis dans `models/`. Il ne manque que les données.

1. **Installer l'environnement** avec [uv](https://docs.astral.sh/uv/) :

   ```bash
   git clone --recurse-submodules https://github.com/vidalaurelien83-hub/The-Geologic-Enhanced-Mapping-System.git
   cd The-Geologic-Enhanced-Mapping-System
   uv sync
   ```

2. **Télécharger les données du challenge** sur la [page « Data » de DrivenData](https://www.drivendata.org/competitions/306/competition-doe-gems/data/) (compte requis) et les ranger dans `data/` :
   - `gems-geodawn-numerical-features.tif`
   - `existing_faults.tif`
   - `tnm_items.json`

3. **Construire les données LiDAR** à partir des tuiles publiques de l'USGS. C'est long, mais les scripts reprennent là où ils se sont arrêtés :

   ```bash
   uv run python Modeles/lidar_features.py   # -> data/lidar_features.tif
   uv run python Modeles/lidar_fine.py       # -> C:/gems_data (prévoir 9 Go)
   ```

   Pour choisir un autre dossier que `C:/gems_data`, définir la variable d'environnement `GEMS_FINE_DIR` avant de lancer le script et le notebook.

4. **Ouvrir le notebook** depuis la racine du projet, avec le noyau `.venv`, et tout exécuter.

Avec `RAPIDE = True` (par défaut), le notebook charge les modèles fournis. Avec `RAPIDE = False`, il réentraîne les versions choisies, ce qui prend plusieurs heures sur un processeur.

## Solution de référence

Le dossier `reference_solution/` est un sous-module Git pointant vers la solution de référence officielle : https://github.com/drivendataorg/gems-prize-reference-solution

Pour cloner ce dépôt avec le sous-module :

```bash
git clone --recurse-submodules <url-de-ce-depot>
# ou, si le dépôt est déjà cloné :
git submodule update --init
```

