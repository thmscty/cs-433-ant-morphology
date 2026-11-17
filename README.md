# Morphologie des fourmis — CS-433

Projet de vision par ordinateur pour explorer des images de fourmis et leurs mesures morphologiques.

## Structure

```text
├── data/
│   ├── images/                     # Images du dataset
│   └── metadata.csv                # Métadonnées (modèle à compléter si utile)
├── notebooks/
│   └── 01_data_exploration.ipynb    # Exploration du dataset
├── outputs/                        # Figures et résultats générés
├── requirements.txt
└── README.md
```

## Où mettre les données ?

Copier les images dans **`data/images/`** et les fichiers CSV dans **`data/`**.
Conserver les noms de fichiers et les sous-dossiers du dataset. Pour le notebook actuel :

```text
data/
├── images/
│   ├── original/          # Photos originales
│   └── mask/              # Masques, si disponibles
├── WL_digitalized.csv     # Mesures de longueur de Weber ; colonne « image » requise
└── metadata.csv          # Métadonnées facultatives
```

Le notebook 01 conserve l’exploration initiale. `notebooks/02_additional_exploration.ipynb` prépare la première réunion : inventaire, correspondance des fichiers, couverture des annotations, quelques exemples et questions pour le laboratoire.

Les deux notebooks sont indépendants. Le notebook 02 ne calcule pas de nouvelles mesures, ne lit pas le RData et n’exporte aucun fichier. Les anciens résultats dans `outputs/` proviennent des versions précédentes.

Les images, les CSV du dataset et les résultats sont ignorés par Git ; seul le modèle `metadata.csv` est versionné. Garder les données d'origine intactes et enregistrer les résultats dans `outputs/`.

## Démarrer

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ouvrir `notebooks/01_data_exploration.ipynb` dans VS Code et sélectionner l'environnement `.venv` comme noyau Python.

Le projet commence avec ce notebook. Ajouter des scripts ou un dossier `src/` lorsque du code devra être réutilisé.
