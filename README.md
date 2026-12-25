# API de suivi AutoML : guide pas à pas

## Objectif

Vous lancez vos simulations AutoML **sur votre ordinateur**, et leurs résultats sont publiés **sur une adresse publique**.

| Élément | Rôle | En local | En public |
|---|---|---|---|
| Simulation (`simulate.py`) | Entraîne les modèles et envoie les scores | Docker | Toujours votre ordinateur |
| API (`app/`) | Reçoit et publie les résultats, fait les prédictions | Docker | Render (gratuit) |
| Base de données | Conserve les résultats et les modèles | Docker (PostgreSQL) | Neon (gratuit) |

L'API gère quatre types d'informations :

- **databases** : les jeux de données utilisés ;
- **simulations** : une recherche AutoML sur un jeu de données ;
- **runs** : un essai, avec son algorithme, ses réglages et ses scores ;
- **models** : un modèle enregistré, prêt à prédire.

## Ce qu'il vous faut

- Docker Desktop, installé et démarré.
- Pour la mise en ligne : un compte GitHub, un compte Neon et un compte Render.

Avec Docker, vous n'avez pas besoin d'installer Python.

---

## Partie A : en local

### A1. Vérifier le dossier

Décompressez l'archive (sous Windows : clic droit, puis « Extraire tout »). Le dossier `tp-automl-api` doit contenir au moins :

```
app/   tests/   compose.yaml   Dockerfile   render.yaml   simulate.py   requirements.txt
```

### A2. Ouvrir un terminal dans ce dossier

- **Windows** : ouvrez le dossier, cliquez sur la barre d'adresse, tapez `cmd`, puis Entrée.
- **macOS ou Linux** : ouvrez un terminal, puis `cd chemin/vers/tp-automl-api`.

Tapez `dir` (Windows) ou `ls` (macOS, Linux) : `compose.yaml` doit apparaître.

### A3. Démarrer l'API et la base

```bash
docker compose up -d --build
```

Le premier lancement prend plusieurs minutes, car Docker télécharge les images. Vérifiez ensuite :

```bash
docker compose ps
```

`api` et `db` doivent être marqués `healthy`. Ouvrez http://localhost:8000/health : la page affiche `{"status":"ok"}`.

### A4. Lancer une simulation

```bash
docker compose run --rm simulation
```

Vingt essais sont lancés. À la fin, vous devez voir :

```
Meilleur run : ...
AUC validation croisée : ... | AUC test : ...
Prédictions : [...] | attendu : [...]
```

Pour lancer 50 essais :

```bash
docker compose run --rm simulation python simulate.py --trials 50
```

### A5. Voir les résultats

| Adresse | Contenu |
|---|---|
| http://localhost:8000/summary | Vue d'ensemble |
| http://localhost:8000/runs?sort=score_desc | Essais, du meilleur au moins bon |
| http://localhost:8000/models | Modèles, dont celui en production |
| http://localhost:8000/docs | Toutes les routes, à essayer dans le navigateur |

Pour les routes d'écriture, cliquez sur « Authorize » dans `/docs` et saisissez `cle-locale`.

### A6. Arrêter

```bash
docker compose down        # garde les données
docker compose down -v     # efface tout
```

### A7. Solution de secours : sans Docker

Avec Python 3.12 ou 3.13, sous Windows (`cmd`). Première fenêtre :

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
set API_KEY=cle-locale
uvicorn app.main:app
```

Seconde fenêtre, dans le même dossier :

```bat
.venv\Scripts\activate
set API_KEY=cle-locale
set API_URL=http://localhost:8000
python simulate.py --trials 20
```

Pour envoyer les résultats en public, remplacez `API_URL` et `API_KEY` par les valeurs de Render. Sous macOS ou Linux, utilisez `source .venv/bin/activate` et `export` à la place de `set`.

---

## Partie B : en public

### B1. Créer la base sur Neon

1. Connectez-vous sur https://neon.com et créez un projet.
2. Copiez la chaîne de connexion. Elle commence par `postgresql://`.

Elle contient un mot de passe : ne la publiez jamais.

### B2. Envoyer le code sur GitHub

1. Sur https://github.com, créez un dépôt vide, par exemple `automl-api`.
2. Dans le terminal, depuis le dossier `tp-automl-api` :

```bash
git init
git add .
git commit -m "API de suivi AutoML"
git branch -M main
git remote add origin https://github.com/VOTRE-COMPTE/automl-api.git
git push -u origin main
```

`render.yaml` et `Dockerfile` doivent être visibles sur la première page du dépôt, pas dans un sous-dossier.

### B3. Publier l'API sur Render

1. Connectez-vous sur https://render.com avec votre compte GitHub.
2. Choisissez **New > Blueprint**, puis votre dépôt. Render lit `render.yaml`.
3. Collez la chaîne Neon dans `DATABASE_URL` et validez.
4. Attendez la fin de la construction.
5. Copiez l'adresse publique, de la forme `https://VOTRE-SERVICE.onrender.com`.
6. Dans l'onglet **Environment**, copiez la valeur de `API_KEY`.

Ouvrez `https://VOTRE-SERVICE.onrender.com/health` : vous devez voir `{"status":"ok"}`.

### B3 bis. Variante : publier l'API sur Vercel

À utiliser à la place de B3 si Render demande une carte bancaire. La configuration est dans `vercel.json`.

1. Connectez-vous sur https://vercel.com avec votre compte GitHub (offre **Hobby**).
2. Choisissez **Add New > Project**, puis importez votre dépôt.
3. Dans **Environment Variables**, ajoutez `DATABASE_URL` (chaîne Neon) et `API_KEY` (longue valeur aléatoire, à conserver).
4. Cliquez sur **Deploy**, puis copiez l'adresse publique, de la forme `https://VOTRE-PROJET.vercel.app`.

Dans les étapes B4 et B5, remplacez l'adresse Render par cette adresse. Vercel refuse les envois de plus de 4,5 Mo : les modèles ONNX doivent rester en dessous.

### B4. Envoyer vos simulations vers l'API publique

Sur votre ordinateur, sur une seule ligne, avec votre adresse et votre clé :

```bash
docker compose run --rm --no-deps -e API_URL=https://VOTRE-SERVICE.onrender.com -e API_KEY=VOTRE_CLE simulation
```

Les résultats de vos essais locaux ne sont pas transférés : c'est cette commande qui remplit la base publique.

### B5. Partager les résultats

Donnez ces adresses à vos étudiants ou collègues :

- `https://VOTRE-SERVICE.onrender.com/summary`
- `https://VOTRE-SERVICE.onrender.com/runs?sort=score_desc`
- `https://VOTRE-SERVICE.onrender.com/models`
- `https://VOTRE-SERVICE.onrender.com/docs`

Tout le monde peut lire et demander une prédiction. Seule la personne qui a la clé peut écrire. **N'enregistrez donc aucune donnée sensible et ne partagez pas la clé.**

---

## Partie C : utiliser vos propres données

Par défaut, la simulation utilise un jeu d'exemple sur le cancer du sein. Pour utiliser un fichier CSV :

1. Placez `mes_donnees.csv` dans le dossier `tp-automl-api`.
2. Dans `simulate.py`, remplacez `data = load_breast_cancer()` par :

```python
    import pandas as pd
    from sklearn.utils import Bunch
    table = pd.read_csv("mes_donnees.csv")
    cible = table.pop("cible")            # nom de la colonne à prédire
    data = Bunch(data=table.to_numpy(float), target=cible.to_numpy(),
                 feature_names=list(table.columns))
```

3. Plus bas, remplacez les deux `breast_cancer`, l'adresse `sklearn://breast_cancer`, le type `sklearn` et la cible `benign` par vos valeurs. Pour un CSV, utilisez `"kind": "csv"` et `"uri": "mes_donnees.csv"`.
4. Relancez la commande A4 ou B4.

Conditions : la cible vaut 0 ou 1, toutes les autres colonnes sont numériques et aucune valeur ne manque.

Si vos données sont privées, ajoutez `mes_donnees.csv` au fichier `.gitignore` avant de pousser le code sur GitHub.

---

## Problèmes fréquents

| Message ou symptôme | Solution |
|---|---|
| `no configuration file provided` | Vous n'êtes pas dans le bon dossier : refaites A2 |
| `Cannot connect to the Docker daemon` ou erreur `docker_engine` | Démarrez Docker Desktop et attendez qu'il soit prêt |
| `input/output error` | Problème de Docker, pas du TP : libérez de l'espace disque, redémarrez l'ordinateur, ou suivez A7 |
| `port is already allocated` | Créez un fichier `.env` contenant `API_PORT=8080`, relancez A3, puis utilisez http://localhost:8080 |
| `api` n'est pas `healthy` | Lisez l'erreur : `docker compose logs api` |
| Erreur `401` | La clé est absente ou fausse |
| Erreur `503` « API_KEY non configurée » | Ajoutez `API_KEY` dans l'onglet Environment de Render |
| L'adresse Render met longtemps à répondre | Le service gratuit était en veille : attendez environ une minute |
| La construction échoue sur Render | Vérifiez que `Dockerfile` est à la racine du dépôt et que `DATABASE_URL` est complète |
| Une modification de `requirements-client.txt` est ignorée | Lancez `docker compose build simulation` |

## Tester le code

```bash
docker compose run --rm tests
```

Résultat attendu : `24 passed`.
