# Model card : velov-availability

## 1. Identité
- Nom / version : `velov-availability` / `0.1.0`
- Date d'entraînement enregistrée : `2026-10-09`
- Responsables : binôme du projet
- Artefact par défaut : `models/model.joblib` avec `models/metadata.json`
- Export ONNX expérimental : `benchmarks/tp5-stretch/artifacts/model.onnx`

## 2. Usage prévu
- Prédire le nombre de vélos disponibles par station une heure après l'observation.
- Le résultat est une aide à l'exploitation sur les données Vélo'v de ce projet.
- Le modèle n'est pas validé pour piloter seul une décision de rééquilibrage réelle; les données
  locales sont simulées et la VM n'a pas été évaluée dans cette phase.

## 3. Données
- Source : `data/velov_history.csv`, 43 200 observations, 20 stations, du 31 mai au 29 août 2026.
- Découpage temporel : 36 460 lignes d'entraînement et 6 720 lignes de test sur les 14 derniers
  jours, sans mélange aléatoire du futur dans l'entraînement.
- Le rejeu TP6 utilise les 7 derniers jours du holdout (3 360 lignes) et compare la dérive aux
  7 jours qui précèdent le holdout. Ce sous-ensemble recoupe donc le test TP5 et n'est pas une
  validation indépendante.
- Limites : données simulées, historique de 90 jours, événements réels et variations d'offre
  non représentés.

## 4. Performance
| Évaluation | Modèle | Baseline (persistance) |
|---|---:|---:|
| Holdout 14 jours, MAE (vélos) | 1.339 | 1.879 |
| Rejeu TP6 de 7 jours, MAE (vélos) | 1.306 | 1.814 |

- Seuil qualité à définir avant tout déploiement réel.
- Performance par segment (heure de pointe, week-end, station) : non mesurée.
- L'export ONNX donne une MAE de 1.339 sur le holdout, avec un écart absolu maximal de
  prédiction de `5.68e-6` face au pipeline scikit-learn.

## 5. Contrat d'entrée / sortie
- Entrées : `station_id`, `timestamp` avec fuseau, `capacity`, `bikes_available`,
  `temperature`, `is_raining`; bornes validées par `PredictionRequest`.
- Sortie : `predicted_bikes` (nombre de vélos, borné entre 0 et `capacity`),
  `target_timestamp` à H+1 UTC et `model_version`.
- Les identifiants de station inconnus sont encodés sans faire échouer le pipeline.

## 6. Risques et limites
- Dérive attendue : saison, météo, événements, travaux et modifications de capacité.
- Evidently signale une dérive de `temperature` sur la fenêtre TP6 (Wasserstein normalisé
  0.597, seuil 0.1); voir `reports/tp6/` pour le rapport et le résumé de l'exécution.
- Données personnelles : non, le jeu local ne contient que des observations simulées par station.

## 7. Exploitation
- SLO API : p95 < 200 ms et moins de 1 % d'erreurs. Les mesures TP5 locales n'ont pas atteint
  ce SLO; ne pas annoncer de capacité sûre.
- Backend par défaut : scikit-learn/joblib. ONNX Runtime est un backend explicite et réversible,
  jamais promu automatiquement.
- Le runbook de service et la procédure de rollback sont dans [docs/runbook.md](runbook.md);
  les extensions TP5/TP6 locales sont dans [docs/extension.md](extension.md).
