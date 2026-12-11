# velov-mlops

Projet fil rouge du cours **Industrialisation de l'IA dans le Cloud** (M2 Data Engineering / IA).

Objectif métier : prédire, pour chaque station Vélo'v, le nombre de vélos disponibles **dans une heure**,
et servir cette prédiction via une API fiable, conteneurisée, puis déployée (on-premise et cloud).

## Progression par session

Chaque étape du cours correspond à un tag git. Absent ou bloqué : repartez du tag de fin de la session précédente.

| Tag | Contenu |
|---|---|
| `s1-start` | Données simulées, features, entraînement. API à compléter (TP1) |
| `s1-end` | Modèle v0 servi par FastAPI, tests pytest |

```bash
git checkout s1-end          # récupérer l'état de fin de S1
git checkout -b mon-binome   # travailler sur sa propre branche
```

## Démarrage rapide

Prérequis : Python 3.11+ (3.12 recommandé), git. Docker sera nécessaire en S2.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .                     # rend le package velov importable

python -m velov.data                 # génère data/velov_history.csv (simulateur, seed fixe)
python -m velov.data --bronze-out data/bronze.csv  # ingestion bronze rejouable, sans doublons
dbt build --project-dir dbt --profiles-dir dbt  # modèles silver/gold et contrat gold
dbt seed --project-dir dbt --profiles-dir dbt  # charge la bronze dans DuckDB
dbt run --project-dir dbt --profiles-dir dbt   # construit silver puis gold
python -m velov.train                # lit main.velov_gold, valide Pandera, puis entraîne
python -m velov.train --mlflow       # idem + journalisation MLflow (puis : mlflow ui)
pytest                               # tests
uvicorn velov.api.main:app --reload  # API sur http://127.0.0.1:8000/docs (--reload : en dev uniquement)
```

### Tester Docker Compose

Prérequis : Docker Desktop démarré et `POSTGRES_PASSWORD` défini dans `.env`.
La stack applicative démarre l'API sur `8000` et PostgreSQL sur le réseau interne :

```powershell
docker compose up -d --build
docker compose ps
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/ready
```

Le résultat attendu est `{"status":"ok"}` pour `/health` et un statut HTTP
`200` avec `model_version` pour `/ready`. Les logs se consultent avec :

```powershell
docker compose logs -f api
```

Pour tester aussi MLflow, lancer les deux fichiers Compose ensemble :

```powershell
docker compose -f compose.yaml -f compose.mlflow.yaml up -d --build
docker compose -f compose.yaml -f compose.mlflow.yaml ps
curl.exe http://127.0.0.1:5000/version
```

L'interface MLflow est alors disponible sur
`http://127.0.0.1:5000`. Pour suivre les logs :

```powershell
docker compose -f compose.yaml -f compose.mlflow.yaml logs -f mlflow
```

Arrêter les services sans supprimer les données :

```powershell
docker compose -f compose.yaml -f compose.mlflow.yaml down
```

Pour repartir de zéro, y compris les bases PostgreSQL et les artefacts MLflow,
utiliser `down -v` :

```powershell
docker compose -f compose.yaml -f compose.mlflow.yaml down -v
```

Exemple d'appel :

```bash
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"station_id": 3, "timestamp": "2026-10-06T08:00:00+02:00", "capacity": 20,
       "bikes_available": 12, "temperature": 14.5, "is_raining": false}'
```

Le `timestamp` doit porter un fuseau (`+02:00`, `Z`...) : sans fuseau, l'API répond 422.
Les instants sont renvoyés et journalisés en UTC (`"target_timestamp": "2026-10-06T07:00:00Z"`).

## Exigences du projet

Le service doit respecter les exigences de [docs/exigences.md](docs/exigences.md), de S1 à S9.
Chaque rendu indique celles qu'il couvre et comment le vérifier.


## Structure

```
src/velov/
  data.py          simulateur et ingestion bronze idempotente (clé station_id/timestamp)
  features.py      features partagées entraînement / API (anti training-serving skew)
  train.py         entraînement, baseline, artefact + metadata.json, option MLflow
  api/main.py      FastAPI : /health, /ready, /v1/model, /v1/predict, /v1/predict/batch
  api/schemas.py   contrat d'entrée / sortie (Pydantic)
tests/             pytest (features, API)
docs/              templates : model card, runbook, ADR
exercices/         démo pickle (S1)
```

## Charge et optimisation (TP5)

### Protocole Must

L'API et Locust peuvent tourner sur le même poste : borner l'API à un cœur, fermer les
applications lourdes et garder au moins un cœur libre pour Locust. Relever les cœurs du poste,
les versions, le commit et l'heure dans le compte rendu. Vérifier `/ready`, puis arrêter MLflow
et les services inutiles.

```powershell
python -m pip install -r requirements-loadtest.txt
docker compose up -d --build api
$api = docker compose ps -q api
docker update --cpus 1 $api
curl.exe -i http://localhost:8000/ready
.\loadtest\paliers.ps1 -Url http://localhost:8000 -Duration 120
python .\scripts\bench_predict.py --n 500 --batch 1 100 1000
```

`paliers.ps1` fait un échauffement d'une minute puis les paliers 10, 25, 50, 100 et 150,
deux minutes chacun. Il écrit un résumé JSON exact par palier et conserve la sortie Locust;
le résumé ne retient que `/v1/predict`.
Pour le second passage de comparaison, relancer le palier du coude et documenter les deux
résultats; un écart supérieur à 20 % invalide la comparaison. L'API est en boucle fermée
(aucun temps de réflexion): noter ce choix dans le protocole.

Le SLO TP5 est p95 < 200 ms et moins de 1 % d'erreurs. Les fichiers `loadtest/results/w1/*.jsonl`
sont des mesures historiques de 20 secondes chacune (client vers VM, anciennes mesures non Locust);
elles ne remplacent pas le nouveau protocole local et n'incluent pas les métadonnées complètes
du poste ou du commit. Résumé recalculé depuis ces fichiers:

| Utilisateurs | Requêtes | Req/s | p50 ms | p95 ms | p99 ms | Erreurs | SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 419 | 20.81 | 499.1 | 644.5 | 721.1 | 0 % | Échec |
| 25 | 403 | 19.58 | 1286.1 | 1578.1 | 1778.6 | 0 % | Échec |
| 50 | 390 | 18.13 | 2663.7 | 3253.9 | 4556.0 | 0 % | Échec |
| 100 | 426 | 19.11 | 5394.7 | 5747.5 | 6148.8 | 0 % | Échec |
| 150 | 484 | 19.35 | 7442.8 | 9068.3 | 9144.8 | 0 % | Échec |

Ces données ne mesurent aucune capacité validée sous le SLO: le premier palier échoue déjà.
Le débit plafonne autour de 18–21 req/s tandis que le p95 s'envole; le point de saturation est
donc au plus tôt au premier palier testé, mais sa capacité doit être remesurée avec le protocole
ci-dessus. Les fichiers ne contiennent ni mesure CPU Locust, ni preuve CPU API bornée à un cœur,
ni comparaison à deux workers. Les mesures locales ci-dessous les complètent.

Courbe historique (première ligne: p95; seconde ligne: seuil SLO à 200 ms):

```mermaid
xychart-beta
    x-axis "Usagers" ["10", "25", "50", "100", "150"]
    y-axis "p95 (ms)" 0 --> 10000
    line [644.5, 1578.1, 3253.9, 5747.5, 9068.3]
    line [200, 200, 200, 200, 200]
```

### Mesures locales et diagnostic du goulot

Mesures du 10 décembre 2026, hôte Windows à 12 processeurs logiques, Docker Engine 28.5.1,
Locust 2.47.0, commit de base `8f95e16` sur `main` (arbre modifié). Même image et même modèle;
échauffement 60 s puis 120 s par palier, MLflow arrêté. Locust tourne sur le même poste.
Le premier passage utilise un worker / 1 CPU; le second, deux workers / 2 CPU.

| Workers / CPU | Usagers | Requêtes | Req/s | p50 ms | p95 ms | p99 ms | Erreurs | SLO |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 / 1 | 10 | 2128 | 17.93 | 540 | 820 | 1000 | 0 % | Échec |
| 1 / 1 | 25 | 2116 | 17.83 | 1400 | 1900 | 2200 | 0 % | Échec |
| 1 / 1 | 50 | 2128 | 17.93 | 2700 | 3500 | 3900 | 0 % | Échec |
| 1 / 1 | 100 | 2126 | 17.91 | 5400 | 6500 | 13000 | 0 % | Échec |
| 1 / 1 | 150 | 1955 | 16.38 | 8600 | 11000 | 36000 | 0 % | Échec |
| 2 / 2 | 10 | 1031 | 8.65 | 1100 | 2000 | 2600 | 0 % | Échec |
| 2 / 2 | 25 | 1807 | 15.17 | 1600 | 2000 | 3400 | 0 % | Échec |
| 2 / 2 | 50 | 1705 | 14.28 | 3400 | 4200 | 4700 | 0 % | Échec |
| 2 / 2 | 100 | 1514 | 12.77 | 7600 | 9400 | 11000 | 0 % | Échec |
| 2 / 2 | 150 | 1413 | 11.84 | 12000 | 14000 | 17000 | 0 % | Échec |

Un second passage valide à 10 usagers / 1 worker a donné 19.22 req/s, p50 520 ms et p95
730 ms, soit 11 % d'écart de p95 au premier passage (seuil de répétabilité: 20 %). Un troisième
passage instrumenté a donné p50 Locust 530 ms et p95 770 ms. La comparaison 2 workers est moins
bonne à chaque palier; le CPU API a atteint environ 100 % à 1 worker, contre 215 % au maximum à
2 workers, et la mémoire maximale observée est passée d'environ 142 à 302 MiB. Le générateur
Locust est resté peu chargé (p95 mesuré inférieur à 1 % de l'hôte); un échantillon de démarrage
aberrant à 118.53 % a été exclu. Garder un worker: ajouter
un worker n'améliore ni le débit ni la latence sur cette machine. **Aucun palier testé ne respecte
le SLO; aucune capacité sûre n'est établie.**

Locust 2.47 a émis une exception de son écrivain CSV à la fermeture après le palier 25 usagers
du second passage; le processus s'est terminé avec le code 0 et les statistiques finales de sa
sortie console ont été utilisées ci-dessus. Le CSV de ce palier est légèrement en retard sur le
compte console. Les fichiers de résultats bruts sont sous `loadtest/results/local-docker-*`.

Pour mesurer les étapes de `_predict()` sans réseau, le benchmark charge le modèle avant le
chronométrage, échauffe les chemins, puis donne p50/p95 du DataFrame, des features, de
`model.predict` et de la réponse. Il mesure ensuite `model.predict` sur 1, 100 et 1000 lignes.
L'API expose `X-Process-Time-Ms`; comparer ce temps serveur au p50 Locust à 10 usagers pour
estimer le temps hors application. Au troisième passage ci-dessus (2 199 requêtes), le temps
serveur avait un p50 de 475.56 ms et un p95 de 697.63 ms, contre 530 et 770 ms côté Locust.
L'écart des médianes est d'environ 54 ms; il inclut le client et le transport et n'est pas une
soustraction exacte des latences individuelles.

Mesure locale du benchmark (`--n 500`, Windows, 12 processeurs logiques, Python 3.13.14,
scikit-learn 1.9.1, commit de base `8f95e16`, arbre de travail modifié):

| Étape | p50 ms | p95 ms |
|---|---:|---:|
| DataFrame | 1.464 | 1.781 |
| Features | 7.489 | 8.941 |
| model.predict (1 ligne) | 12.080 | 13.722 |
| Réponse (clip + schéma) | 0.986 | 1.214 |
| Total instrumenté | 22.000 | 24.690 |

| Lignes | model.predict p50 ms/lot | p95 ms/lot | p50 ms/ligne |
|---:|---:|---:|---:|
| 1 | 12.177 | 14.780 | 12.17670 |
| 100 | 12.131 | 13.743 | 0.12131 |
| 1000 | 15.802 | 17.610 | 0.01580 |

Ces temps sont une mesure poste, non la latence de l'API conteneurisée. La comparaison au header
serveur est faite pendant le run Locust instrumenté ci-dessus.

### Comparer 1 worker à 2 workers

Relever d'abord le palier/capacité du modèle à un worker sur un cœur. Puis, sans changer l'image,
les données, les paliers ni leur durée :

```powershell
docker compose -f compose.yaml -f compose.workers.yaml up -d --build api
$api = docker compose ps -q api
docker update --cpus 2 $api
.\loadtest\paliers.ps1 -Url http://localhost:8000 -Duration 120
docker stats --no-stream
```

Il faut conserver un cœur pour Locust et noter la mémoire de l'API (chaque worker charge son
propre modèle). Les résultats locaux 1/2 workers et l'analyse du goulot sont dans
[docs/runbook.md](docs/runbook.md); deux workers n'ont pas amélioré le débit ni la latence sur
la machine mesurée.

Les résultats du benchmark DistilBERT FP32/INT8, l'audit du scénario Locust et l'export/serving
optionnel ONNX sont dans [docs/extension.md](docs/extension.md).

## TP6 — exploitation locale

La stack Nginx HTTPS, Prometheus, Grafana et le rejeu du holdout local TP5 sont décrits dans
[docs/extension.md](docs/extension.md). La VM `192.168.1.237` utilise l'override
`compose.vm.yaml`, garde l'API derrière HTTPS et publie Grafana uniquement sous `/grafana/`.

## TP7 — API AWS

Le modèle champion est exporté depuis MLflow, stocké sous un préfixe versionné S3 et chargé
par l'API avec `MODEL_URI=s3://<bucket>/models/vN`. Les gabarits ECS se trouvent sous
[deploy/ecs/](deploy/ecs/) et les résultats de coût/performance dans
[docs/couts.md](docs/couts.md). La décision d'architecture est documentée dans
[docs/adr/0003-deploiement-cloud.md](docs/adr/0003-deploiement-cloud.md).

Le service est déployé sur Fargate avec une tâche de 0.5 vCPU/1 Go et un groupe de sécurité
limité à l'IP publique du poste. À la fin du TP7, le service est arrêté avec
`desired-count=0`; ECR, S3, les journaux et la définition ECS restent disponibles pour le TP8.

## Usage de l'IA générative

Chaque activité indique son mode : **sans IA**, **IA déclarée** ou **IA imposée**.
En mode IA déclarée, ajoutez dans la description de vos commits ou de votre rendu :
outil utilisé, ce que vous lui avez demandé, ce que vous avez vérifié ou corrigé.

Déclaration TP5/TP6/TP7 pour cette révision : Copilot SDK a aidé à auditer le scénario Locust,
mesurer DistilBERT FP32/INT8, exporter et servir le modèle ONNX en option, instrumenter l'API et
préparer le rejeu. Il a aussi préparé les gabarits ECS, l'export du champion, le déploiement S3
et la mesure Locust cloud. Les résultats ont été vérifiés avec les tests ciblés, Ruff, promtool,
les appels de bout en bout sur la VM et AWS; les coûts restent des estimations avant facturation.

## Modèles analytiques dbt

Après l'installation des dépendances de développement, générez la zone bronze puis construisez
les modèles depuis la racine du dépôt :

```bash
pip install -r requirements-dev.txt
pip install -e .
python -m velov.data --bronze-out data/bronze.csv
dbt build --project-dir dbt --profiles-dir dbt
```

Le modèle staging lit `data/bronze.csv`, puis les modèles silver et gold exposent les observations
nettoyées. Le modèle gold applique le contrat défini par les six colonnes de `BRONZE_COLUMNS`
dans `src/velov/data.py`. Par défaut, dbt utilise une base DuckDB locale sous `dbt/target/`.
Pour utiliser un autre fichier bronze, passez `--vars '{"velov_bronze_csv": "chemin/vers/bronze.csv"}'`
à la commande `dbt build`.

### Runs MLflow tracés

Pour créer un run traçable avec le modèle entraîné :

```powershell
python -m velov.train --mlflow
```

Chaque run enregistre dans l'expérience `velov-availability` :

- les paramètres du run : version, seed, fenêtre de test et table gold ;
- les métriques de test : `mae_model` et `mae_baseline_persistence` ;
- le tag `git_commit` correspondant au code exécuté ;
- le tag `data_sha256` correspondant à l'empreinte de la base DuckDB gold ;
- le modèle sklearn sérialisé et sa signature d'entrée/sortie.

Avec MLflow en local, consultez les runs avec :

```powershell
mlflow ui
```

Avec la stack Docker MLflow, ouvrez `http://127.0.0.1:5000` après :

```powershell
docker compose -f compose.yaml -f compose.mlflow.yaml up -d --build
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m velov.train --mlflow
```

### Déployer le champion et réentraîner

L'API sert le bundle présent dans `models/`. Pour livrer l'alias `champion` enregistré dans
MLflow sur la VM, puis vérifier sa version :

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m velov.deploy --alias champion --model-dir models
docker compose up -d --force-recreate api
curl --fail http://127.0.0.1:8000/ready
```

Le flow Prefect produit un challenger chaque lundi à 03:00 (UTC), sans promotion automatique.
Il faut installer `requirements-dev.txt`, démarrer le serveur Prefect et le processus de service
du flow sur la VM. Définir `MLFLOW_TRACKING_URI` dans l'environnement du service Prefect afin
que runs, modèles et alias soient conservés dans le registre MLflow. Détails et procédure de
rollback : [docs/runbook.md](docs/runbook.md).

La CI construit l'image API, mais ne la pousse pas vers un registre. La protection de `main`
se configure dans GitHub Settings → Branches : exiger une pull request et les checks `lint`,
`tests`, `gitleaks` et `image` avant fusion. Cette règle est un réglage GitHub, pas un fichier
du dépôt.
