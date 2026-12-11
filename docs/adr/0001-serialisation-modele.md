# ADR-0001 : Format de sérialisation du modèle v0

- Statut : accepté
- Date : 2026-10-06
- Auteurs : équipe pédagogique (exemple d'ADR rempli)

## Contexte
Le modèle v0 est un pipeline scikit-learn (prétraitement + HistGradientBoostingRegressor).
Il doit être chargé par l'API. Les formats pickle/joblib exécutent du code au chargement.

## Options envisagées
| Option | Avantages | Inconvénients |
|---|---|---|
| joblib (pickle) | Natif sklearn, garde tout le pipeline, simple | Exécution de code au chargement, dépend des versions exactes des librairies |
| ONNX | Format portable, runtime rapide, pas d'exécution de code | Conversion à maintenir, tous les transformeurs ne sont pas supportés |
| skops | Chargement sans exécution de code arbitraire, garde le pipeline sklearn | Types à déclarer comme "trusted", écosystème plus jeune |

## Décision
joblib pour la v0, avec deux garde-fous : empreinte SHA-256 enregistrée dans `metadata.json`
et vérifiée par l'API avant chargement, versions des librairies épinglées et tracées.
Le journal MLflow utilise skops (format par défaut des modèles sklearn dans MLflow 3).

## Conséquences
- L'artefact n'est chargeable qu'avec les versions listées dans `metadata.json`.
- L'empreinte détecte une modification de l'artefact, pas un artefact malveillant produit en amont :
  la chaîne d'entraînement elle-même doit être de confiance.
- À réévaluer en S5 (optimisation : ONNX Runtime).

## Réévaluation TP5 Stretch

L'export du pipeline scikit-learn v0 en ONNX a été vérifié sur les 6 720 lignes du holdout :
MAE 1.339449 contre 1.339449, erreur absolue maximale de prédiction `5.68e-6`, artefact
453 870 octets contre 737 121 pour joblib. Sur un batch de holdout, la médiane mesurée est
16.59 ms avec ONNX Runtime contre 57.83 ms avec scikit-learn.

La décision par défaut reste joblib. ONNX est proposé par un override Compose explicite; son
hash, son bundle source et ses features sont vérifiés au démarrage. Le rollback consiste à
recréer l'API sans `compose.onnx.yaml`. Ces mesures locales ne suffisent pas à promouvoir ONNX
pour la VM.
