# Runbook : API velov-availability

Ce runbook couvre l'API FastAPI, PostgreSQL, MLflow et le flow Prefect sur la VM Linux.
Les chemins ci-dessous supposent un clone sous `/opt/velov` et un environnement virtuel `.venv`.

## Prérequis avant intervention distante (TP6/TP7)

Avant le premier SSH, relever l'empreinte publique de la VM depuis sa console de confiance :

```bash
sudo ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

Depuis le poste Windows du même réseau, comparer cette empreinte avec celle présentée lors
de la première connexion. Ne l'accepter qu'après comparaison; ne pas désactiver la vérification
de clé d'hôte et ne pas partager la clé privée SSH. Si l'alias SSH local `groupe1` pointe vers
`192.168.1.237`, utiliser `ssh -o StrictHostKeyChecking=ask 192.168.1.237` pour la première
connexion, puis `ssh -o StrictHostKeyChecking=yes 192.168.1.237`. L'adresse `192.168.1.237` est privée et
ne peut être utilisée que depuis le LAN ou un VPN qui la route.

Pour toute règle AWS autorisant SSH, utiliser uniquement l'adresse publique de sortie du réseau
de travail en `/32`, obtenue auprès de l'administrateur réseau. Ne pas utiliser `192.168.1.237`
comme source et ne jamais ouvrir SSH à `0.0.0.0/0`. Avant de créer des ressources AWS, vérifier
dans Budgets que les seuils 50 %, 80 % et 100 % notifient chacun les deux destinataires convenus.

## 1. Démarrer / arrêter

```bash
cd /opt/velov
docker compose -f compose.yaml -f compose.mlflow.yaml -f compose.vm.yaml up -d --build
docker compose -f compose.yaml -f compose.mlflow.yaml -f compose.vm.yaml ps
docker compose -f compose.yaml -f compose.mlflow.yaml -f compose.vm.yaml down
```

L'API lit le bundle dans le dossier hôte `models/`, monté en lecture seule dans son conteneur.
Ne lancez pas `down -v` sauf si vous souhaitez aussi supprimer les données PostgreSQL et les artefacts MLflow.

## 2. Vérifier le service

| Vérification | Commande | Résultat attendu |
|---|---|---|
| Liveness | `curl --fail http://127.0.0.1:8000/health` | `{"status":"ok"}` |
| Readiness et modèle courant | `curl --fail http://127.0.0.1:8000/ready` | HTTP 200 et `model_version` |
| Version et données du modèle | `curl --fail http://127.0.0.1:8000/v1/model` | `model_version` et `data.path` |
| Serveur MLflow | `curl --fail http://127.0.0.1:5000/version` | Version MLflow |
| État Docker | `docker compose ps` | API et db `healthy` / `running` |

Logs utiles :

```bash
docker compose logs --tail=100 api
docker compose -f compose.yaml -f compose.mlflow.yaml logs --tail=100 mlflow
docker compose logs --tail=100 db
```

## 3. Performance et capacité (EX-16)

SLO de service: au moins 95 % des requêtes `POST /v1/predict` sous 200 ms et moins de 1 %
d'erreurs, mesurés avec le scénario Locust du dépôt. Faire les tests depuis une autre machine
quand elle est disponible. En mesure locale, borner le conteneur API à un cœur, réserver le
reste du poste au générateur, fermer les applications lourdes et noter cœurs, versions, commit,
heure, durée et configuration. Ne comparer que des paliers exécutés selon le même protocole.

Les anciennes mesures client-vers-VM (20 secondes par palier) échouaient au SLO dès 10 usagers:
p95 644.5 ms, 20.81 req/s et 0 % d'erreurs; ce débit n'est pas une capacité sûre. Les mesures
locales du 10 décembre 2026 utilisent Locust 2.47.0, 120 secondes par palier après échauffement,
sur Windows (12 processeurs logiques), Docker Engine 28.5.1, commit de base `8f95e16`.

| Workers / CPU | Usagers | Req/s | p50 ms | p95 ms | Erreurs |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 10 | 17.93 | 540 | 820 | 0 % |
| 1 / 1 | 25 | 17.83 | 1400 | 1900 | 0 % |
| 1 / 1 | 50 | 17.93 | 2700 | 3500 | 0 % |
| 1 / 1 | 100 | 17.91 | 5400 | 6500 | 0 % |
| 1 / 1 | 150 | 16.38 | 8600 | 11000 | 0 % |
| 2 / 2 | 10 | 8.65 | 1100 | 2000 | 0 % |
| 2 / 2 | 25 | 15.17 | 1600 | 2000 | 0 % |
| 2 / 2 | 50 | 14.28 | 3400 | 4200 | 0 % |
| 2 / 2 | 100 | 12.77 | 7600 | 9400 | 0 % |
| 2 / 2 | 150 | 11.84 | 12000 | 14000 | 0 % |

Tous les paliers échouent au SLO; aucune capacité sûre n'est établie. Le second passage 1-worker
à 10 usagers a un p95 de 730 ms, écart de 11 % au premier passage (dans la tolérance de 20 %).
À chaque niveau testé, deux workers n'améliorent pas le débit ni la latence. L'API a atteint
environ 100 % CPU avec un worker, jusqu'à 215 % avec deux; la mémoire maximale observée est
environ 142 MiB puis 302 MiB. Garder un worker pour cette configuration. Le générateur Locust
est resté peu chargé (p95 sous 1 % de l'hôte); un échantillon de démarrage aberrant à 118.53 %
a été exclu.

Près du plafond mesuré, réduire le taux d'arrivée ou ajouter de la capacité avant d'accepter plus
de trafic; relancer les mêmes paliers après tout changement. Pour diagnostiquer une latence élevée,
comparer la latence client à `X-Process-Time-Ms`: si les deux montent, rechercher l'attente ou le
coût dans l'API (CPU, journalisation, modèle); si seul le client monte, examiner réseau et
générateur de charge. Lors du run à 10 usagers, les p50 étaient 530 ms côté Locust et 475.56 ms
pour `X-Process-Time-Ms` (p95: 770 et 697.63 ms). L'écart médian, environ 54 ms, inclut client et
transport; il ne représente pas exactement le différentiel de chaque requête. Vérifier que le CPU
Locust reste sous 90 % et que l'API dispose des cœurs configurés. Deux workers chargent chacun
leur modèle; surveiller la mémoire avant de les activer.

## 4. Remplacer un modèle (EX-18)

Le service n'a pas de répartiteur ni de bascule canary. Pour cette VM unique, utiliser un
remplacement contrôlé: valider d'abord le candidat par rejeu hors trafic sur la même fenêtre
temporelle que le champion (MAE et accord consignés), puis déployer le candidat et vérifier
`/ready`, un appel `/v1/predict`, le SLO EX-16 et la mémoire. Il n'y a pas de shadow du trafic
réel implémenté dans l'API; ne pas présenter le rejeu hors trafic comme un shadow live.

Si `/ready` échoue, si le contrat de réponse change, si le taux d'erreurs dépasse 1 %, si le p95
dépasse 200 ms ou si la qualité mesurée régresse face au champion, revenir immédiatement à
l'alias précédent:

```bash
python -m velov.deploy --alias previous-champion --model-dir models
docker compose up -d --force-recreate api
curl --fail http://127.0.0.1:8000/ready
```

Confirmer ensuite une prédiction et les métriques avant de rouvrir le trafic. Le rollback
nécessite que `previous-champion` existe; après une première installation, garder le bundle
précédent et sa sauvegarde datée jusqu'à la validation du nouveau modèle.

## 5. Planification Prefect

Installer les dépendances de développement et d'orchestration sur la VM, puis conserver les deux processus Prefect
(serveur et déploiement) sous un gestionnaire de services tel que systemd :

```bash
cd /opt/velov
. .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-orchestration.txt
export PREFECT_API_URL=http://127.0.0.1:4200/api
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
prefect server start --host 127.0.0.1
```

Dans un second service/terminal, avec les mêmes variables d'environnement :

```bash
cd /opt/velov
. .venv/bin/activate
export PREFECT_API_URL=http://127.0.0.1:4200/api
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m velov.flow
```

Le flow s'exécute chaque lundi à 03:00 UTC : ingestion synthétique de 90 jours, `dbt build`,
entraînement et enregistrement de l'alias `challenger`. Il ne promeut pas le modèle
automatiquement. Vérifier les métriques du run et lancer la promotion seulement si le test
porte sur la même fenêtre que le champion :

```bash
python -m velov.tracking promote
```

Après promotion, l'alias `previous-champion` conserve le modèle précédent.

## 6. Déployer / revenir en arrière

Sur la VM, avec `MLFLOW_TRACKING_URI` pointant sur le serveur MLflow :

```bash
cd /opt/velov
. .venv/bin/activate
python -m velov.deploy --alias champion --model-dir models
docker compose up -d --force-recreate api
curl --fail http://127.0.0.1:8000/ready
```

L'outil vérifie l'empreinte SHA-256 du bundle avant remplacement et garde une copie locale
datée. Si `/ready` échoue ou si les prédictions ne sont pas conformes, restaurer le précédent
champion du registre puis recréer le conteneur :

```bash
python -m velov.deploy --alias previous-champion --model-dir models
docker compose up -d --force-recreate api
curl --fail http://127.0.0.1:8000/ready
```

Le rollback par alias est disponible après une promotion qui a remplacé un champion existant.
Pour le tout premier champion, il n'existe pas encore d'alias `previous-champion`.

### Charger un modèle champion versionné depuis S3 (TP7)

Le chargeur accepte `MODEL_URI=s3://<bucket>/models/vN`, sans alias mutable `latest`.
Le préfixe doit contenir l'artefact MLflow et `metadata.json` produit par l'exporteur. Le
conteneur doit avoir `mlflow`, `skops` et `boto3`; sur ECS, l'accès S3 vient du rôle de tâche,
pas de clés AWS placées dans l'image ou les variables d'environnement.

Sur la VM, après avoir activé le même environnement MLflow que le flow:

```bash
python scripts/export_champion.py --out export/champion
VERSION=$(python -c "import json; print(json.load(open('export/champion/metadata.json', encoding='utf-8'))['model_version'])")
aws s3 sync export/champion "s3://<bucket>/models/v${VERSION}/" --only-show-errors
```

Le dossier d'export n'est pas écrasé par le script. Pour réexporter, choisir un nouveau chemin.
Dans la définition ECS, configurer `MODEL_URI` avec le préfixe exact `models/vN`; le rôle de tâche
doit seulement pouvoir lire le préfixe de cette version. Après démarrage, vérifier `/ready`,
`/v1/model` (la version doit être `N` et le chemin de données présent), puis faire une prédiction.
Ne pas démarrer la tâche si ces vérifications échouent.

Pour démarrer ou arrêter le service ECS :

```bash
source deploy/env.sh
aws ecs update-service --cluster velov-$B --service api --desired-count 1
aws ecs wait services-stable --cluster velov-$B --services api
IP=$(./scripts/task_ip.sh)
curl --fail "http://$IP:8000/ready"

# Fin du TP7 : conserver la définition, arrêter les tâches.
aws ecs update-service --cluster velov-$B --service api --desired-count 0
aws ecs wait services-stable --cluster velov-$B --services api
```

## 7. Incidents connus

| Symptôme | Cause probable | Diagnostic / action |
|---|---|---|
| `/ready` renvoie 503 | Bundle absent, empreinte incorrecte ou modèle incompatible | Vérifier `models/metadata.json`, l'artefact référencé et `docker compose logs api`; redéployer un alias connu |
| API indisponible après redémarrage | Conteneur/API ou PostgreSQL en erreur | `docker compose ps` puis `docker compose logs --tail=100 api db` |
| Déploiement d'alias échoue | Alias manquant, URI MLflow incorrecte ou bundle absent du run | Vérifier `MLFLOW_TRACKING_URI`, l'alias et les artefacts `package/` du run MLflow |
| Pas de nouveau challenger Prefect | Service Prefect arrêté ou tâche en échec | Vérifier les deux services Prefect, l'API à `127.0.0.1:4200/api` et les logs du flow |
| Modèle S3 absent au démarrage | Mauvais `MODEL_URI`, rôle sans accès au préfixe ou `metadata.json` absent | Vérifier le chemin versionné, les permissions `s3:GetObject` / `s3:ListBucket` et les logs API; ne pas ajouter de credentials statiques |

## 8. Accès GitHub

Dans Settings → Branches, protéger `main`, exiger une pull request et les checks `lint`,
`tests`, `gitleaks` et `image`. Ces paramètres doivent être activés avec un compte ayant les
droits d'administration du dépôt ; le workflow ne peut pas les imposer lui-même.

## 9. TP6 — supervision locale

La stack locale Nginx HTTPS, Prometheus et Grafana est décrite dans [docs/extension.md](extension.md).
Elle publie seulement les ports loopback 8080, 8443, 9090 et 3000; le port API 8000 n'est pas
publié. Générer d'abord un certificat local et configurer `GRAFANA_ADMIN_PASSWORD` dans `.env`,
puis démarrer :

```powershell
python -m pip install -r requirements-tp6.txt
python scripts\generate_dev_cert.py
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --build
curl.exe -k https://localhost:8443/ready
```

Le backend est indiqué par `/ready`. Pour sélectionner ONNX, exporter l'artefact puis ajouter
`compose.onnx.yaml` à la commande Compose; pour revenir à scikit-learn, recréer l'API sans cet
override. Le rejeu traite uniquement le holdout local TP5 et écrit son rapport sous
`reports/tp6/` :

```powershell
docker compose -f compose.yaml -f compose.monitoring.yaml --profile tools run --build --rm replay
```

Cela ne valide pas les accès, certificats ou alertes sur une VM.
