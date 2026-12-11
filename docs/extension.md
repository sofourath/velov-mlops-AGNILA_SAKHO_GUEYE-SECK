# TP5 Should/Stretch et TP6 Must

## TP5 Should — compression de DistilBERT

Le benchmark autonome est `benchmarks/tp5a/benchmark_distilbert.py`. Il compare DistilBERT
PyTorch FP32 et la quantification dynamique `torch.ao` INT8 sur le split validation SST-2
(872 exemples). L'exactitude est évaluée par lots de 16; la latence mesure 30 inférences d'un
exemple à 128 tokens, avec tokenisation incluse, après 5 échauffements. L'exécution utilise un
thread CPU. Le modèle et le jeu sont téléchargés par révisions Hugging Face épinglées et leurs
empreintes sont vérifiées.

| Mesure locale | FP32 | INT8 |
|---|---:|---:|
| Taille sérialisée du state dict | 267.86 MB | 138.71 MB |
| Exactitude SST-2 | 91.06 % | 89.79 % |
| p50 tokenisation + inférence | 336.14 ms | 262.10 ms |
| p95 tokenisation + inférence | 383.39 ms | 274.28 ms |

L'INT8 réduit la taille sérialisée de 48.2 %, améliore le p50 de 22.0 % et le p95 de 28.5 %,
avec une baisse d'exactitude de 1.26 point et un accord de 96.44 % avec FP32. Ce résultat
valide le compromis sur SST-2, pas sur les données Vélo'v; DistilBERT n'est pas ajouté au
service.

Reproduire avec :

```powershell
python -m pip install -r requirements-tp5a.txt
python benchmarks\tp5a\benchmark_distilbert.py
```

Le résultat est écrit dans `benchmarks/tp5a/results-pytorch.json`; le JSON et les artefacts
téléchargés sont ignorés par Git dans `benchmarks/tp5a/`.

## TP5 Should — audit du scénario Locust

| Constat vérifié | Correction ou limite documentée |
|---|---|
| `-r $users` faisait monter les 150 usagers à 150/s et provoquait un démarrage brutal | Le taux de spawn est plafonné à 10 usagers/s |
| Une requête pouvait rester bloquée jusqu'au timeout implicite | Timeout de requête explicite à 30 s |
| Un HTTP 200 avec prédiction invalide pouvait être compté comme succès | Validation du header serveur, d'une prédiction finie dans `[0, capacity]` et d'une version de modèle stable |
| Locust 2.47 a émis une exception de son écrivain CSV à l'arrêt; les CSV pouvaient manquer des requêtes | Résumé JSON écrit à la fermeture depuis les statistiques du runner; sortie console sauvegardée par palier |
| Le p99 d'un palier sous 10 000 requêtes est fragile | `summary.py` l'indique explicitement |
| `wait_time=0` et une charge constante forment un scénario fermé, pas un profil d'arrivée réel | Conservé pour mesurer la saturation; ne pas extrapoler à un trafic de production sans scénario à taux d'arrivée |

Pour tester le certificat auto-signé local avec Locust, l'option de contournement TLS doit être
explicite et ne s'applique qu'au processus courant :

```powershell
$env:VELOV_INSECURE_TLS = "1"
.\loadtest\paliers.ps1 -Url https://localhost:8443
$env:VELOV_INSECURE_TLS = $null
```

Ne pas activer ce mode pour une VM ou un certificat de production.

## TP5 Stretch — export et serving ONNX

`scripts/export_onnx.py` convertit le pipeline scikit-learn v0, vérifie le graphe ONNX puis
compare les prédictions sur les 43 180 lignes de l'historique fourni. Cette comparaison porte
sur les données d'entraînement et vérifie l'équivalence de l'export, pas la généralisation.
Résultat mesuré :

| Mesure | scikit-learn | ONNX Runtime |
|---|---:|---:|
| Taille | 737 121 octets | 453 870 octets |
| MAE historique (non indépendant) | 1.232322 | 1.232322 |
| Médiane d'un batch de 43 180 lignes | 289.01 ms | 117.27 ms |
| Écart absolu maximal de prédiction | — | 0.00000581 |

L'export n'écrase ni `model.joblib` ni `metadata.json`; ses artefacts locaux sont ignorés par
Git. L'API garde scikit-learn par défaut. Le backend ONNX est optionnel et vérifie le hash du
graphe, son lien au bundle source et la liste des features.

```powershell
python -m pip install -r requirements-tp5stretch.txt
python scripts\export_onnx.py
docker compose -f compose.yaml -f compose.monitoring.yaml -f compose.onnx.yaml up -d --build api
curl.exe -k https://localhost:8443/ready
```

Pour revenir au backend scikit-learn, retirer le fichier d'override ONNX et recréer l'API :

```powershell
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --build api
curl.exe -k https://localhost:8443/ready
```

Le endpoint `/ready` précise le backend actif. L'artefact ONNX n'est jamais promu implicitement.

## TP6 Must — stack locale de supervision

Cette validation locale utilise les données TP5 et la base PostgreSQL Compose. Elle ne constitue
pas un déploiement sur la VM.

1. Copier `.env.example` vers `.env` uniquement pour un nouveau clone et remplacer les valeurs
   de PostgreSQL, Grafana et du rôle PostgreSQL en lecture seule par des secrets locaux. Ne pas
   committer `.env`.
2. Créer le certificat auto-signé de développement, puis démarrer la stack :

```powershell
python -m pip install -r requirements-tp6.txt
python scripts\generate_dev_cert.py
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --build
```

L'API n'a pas de port publié sur l'hôte; Nginx publie seulement `127.0.0.1:8080` et
`127.0.0.1:8443`. Les endpoints de contrôle sont :

```powershell
curl.exe -k https://localhost:8443/health
curl.exe -k https://localhost:8443/ready
curl.exe -k https://localhost:8443/metrics
```

Prometheus est sur `http://localhost:9090`, Grafana sur
`https://localhost:8443/grafana/` (admin, mot de passe local `GRAFANA_ADMIN_PASSWORD` dans
`.env`). Le dashboard comporte cinq panneaux : débit, p95, taux HTTP 5xx, version du modèle et
erreur absolue moyenne par heure depuis PostgreSQL. Grafana utilise le rôle `grafana_readonly`,
sans droit d'écriture. Les règles Prometheus couvrent API indisponible, erreurs > 1 %, p95 >
200 ms et brûlage du budget d'erreurs à 14,4x le SLO sur les fenêtres courtes et longues.

Le replay sélectionne la dernière semaine de l'historique TP5, la décale à l'heure actuelle,
puis envoie chaque observation à `POST /v1/predict`. La vérité terrain reste celle de l'heure
suivante dans les données historiques. Comme le décalage change l'heure et le jour de semaine
utilisés par le modèle, les métriques du replay API décalé ne sont pas comparables à une
évaluation du holdout avec ses timestamps d'origine. Le replay enregistre les réponses et
observations dans la table PostgreSQL `predictions`; la fenêtre provient du holdout de 14 jours
du modèle et ne constitue pas une validation indépendante.

| Holdout hors ligne, timestamps d'origine | Modèle | Persistance |
|---|---:|---:|
| MAE (vélos) | 1.306 | 1.814 |

Le replay API décalé a persisté 3 360 lignes (20 stations × 7 jours) dans `predictions`.
Sur cette simulation, la MAE API est 2.112 vélos contre 1.814 pour la persistance; ce résultat
ne mesure pas la qualité du holdout, car les features calendaires ont changé avec le décalage.
Evidently signale une dérive sur 1 feature sur 10 (`temperature`). Le rejeu local antérieur
avait persisté 3 360 lignes dans `replay_predictions`. Le rapport Evidently et le résumé JSON
du replay API se trouvent sous `reports/tp6/`; le rapport antérieur `reports/drift.html` est
conservé.

La même semaine a été rejouée sur la VM `192.168.1.237` via HTTPS, avec 3 360 appels API et
3 360 lignes persistées. Cette exécution donne une MAE modèle de 2.046 vélos contre 1.814 pour
la persistance et confirme la dérive de `temperature`. Elle reste une simulation décalée, pas
une validation indépendante du holdout.

### TP6 Should/Stretch complétés

- Grafana est derrière Nginx sous `/grafana/`; les ports 3000 et 9090 restent limités à la VM.
- Prometheus transmet les alertes à Alertmanager, qui appelle un récepteur interne. Les
  notifications sont conservées dans `alerts.jsonl` pour preuve.
- L'audit de supervision est dans `docs/audit-supervision.md`; six défauts et leurs corrections
  sont documentés.
- `velov.monitor` compare la dernière semaine de prédictions à la semaine précédente du holdout,
  écrit le rapport Evidently et retourne le code 1 si la MAE modèle dépasse la persistance.
- `scripts/run_monitor.sh` est planifié chaque jour par cron; sa sortie et son code sont conservés
  dans `/home/groupe1/velov-monitor.log`.

```powershell
docker compose -f compose.yaml -f compose.monitoring.yaml --profile tools run --build --rm replay
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.13.5 check config /etc/prometheus/prometheus.yml
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.13.5 check rules /etc/prometheus/alerts.yml
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.13.5 test rules /etc/prometheus/alerts_test.yml
```

Les ports et le certificat sont limités au poste local. Une VM exige son propre certificat,
ses secrets, une règle réseau adaptée et une vérification depuis un client distant; ces étapes
ne sont pas déclarées validées.
