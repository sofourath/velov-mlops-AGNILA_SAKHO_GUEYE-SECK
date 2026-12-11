# Coûts AWS - TP7

## Configuration mesurée

- Région : `eu-north-1`
- Service : ECS/Fargate, cluster `velov-b01`, service `api`
- Tâche de référence : 0.5 vCPU, 1 Go, Linux/x86_64
- Modèle : `s3://velov-models-b01/models/v1`
- Image : `velov-api-b01:9893116`, 319.4 MB dans ECR
- Logs : groupe `/velov/b01`, rétention 7 jours
- Réseau : adresse IPv4 publique, groupe de sécurité limité à l'IP publique du poste
- Budget : 100 USD/mois, alertes ACTUAL à 50 %, 80 % et 100 %, deux destinataires

## Mesure Locust cloud

Commande exécutée depuis le poste :

```powershell
python -m locust -f loadtest\locustfile.py --headless -u 10 -r 2 -t 2m `
  --host http://13.53.234.119:8000 --only-summary
```

| Mesure | VM S5 | ECS TP7 |
|---|---:|---:|
| Usagers | 10 | 10 |
| Débit | 20.81 req/s | 61.91 req/s |
| p95 client | 644.5 ms | 230 ms |
| Erreurs | 0 % | 0 % |

Sur ECS, 7 040 requêtes ont réussi sans erreur. Le p95 client reste 30 ms au-dessus du SLO
de 200 ms; le p95 du traitement serveur est 137.26 ms. Le CPU maximal observé pendant le
test est 88.53 %, contre 2.59 % à la fin du test; la mémoire maximale est 21.39 %. Le
goulot est donc principalement la capacité CPU et la latence réseau du chemin public, pas
le chargement du modèle depuis S3.

## Estimation mensuelle

Les prix sont relevés dans l'AWS Price List pour `eu-north-1` le 11 décembre 2026 :

- Fargate Linux/x86 : 0.0445 USD/vCPU-heure
- Fargate mémoire : 0.0049 USD/Go-heure
- IPv4 publique : 0.005 USD/heure
- ECR privé : 0.10 USD/Go/mois
- CloudWatch Logs : hypothèse 0.50 USD/Go ingéré et 0.03 USD/Go/mois stocké
- S3 Standard : ordre de grandeur inférieur à 0.001 USD/mois pour 2 MB
- Data transfer hors AWS : les 100 premiers Go/mois sont gratuits dans cette estimation

Hypothèse commune : 730 heures/mois pour un service toujours actif.

| Trafic moyen | Ressources | Compute | IPv4 | Stockage/logs | Transfert | Total estimé |
|---|---|---:|---:|---:|---:|---:|
| 1 req/s | 0.5 vCPU, 1 Go | 19.82 USD | 3.65 USD | 0.08 USD | 0 USD | 23.55 USD |
| 10 req/s | 0.5 vCPU, 1 Go | 19.82 USD | 3.65 USD | 0.08 USD | 0 USD | 23.55 USD |
| 100 req/s | 1 vCPU, 2 Go | 39.64 USD | 3.65 USD | 0.58 USD | 14.33 USD | 58.20 USD |

Le scénario à 100 req/s suppose 259.2 Go/mois de réponse HTTP et une augmentation à
1 vCPU/2 Go. Le coût réel du mois en cours reste proche de zéro à la date de mesure,
car les coûts AWS ne sont pas encore facturés. Une fois le service arrêté avec
`desired-count=0`, seuls ECR, S3, les journaux retenus et le budget restent facturables.

## Décision

Fargate est retenu pour le pilote : déploiement reproductible, arrêt immédiat, modèle
versionné et aucun serveur à administrer. La configuration actuelle ne satisfait pas encore
le SLO p95 de 200 ms; le prochain changement à tester est 1 vCPU/2 Go, puis un ALB avec
plusieurs tâches seulement si le trafic dépasse 10 req/s de manière durable.

Sources officielles : [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/),
[Amazon ECR pricing](https://aws.amazon.com/ecr/pricing/),
[Amazon S3 pricing](https://aws.amazon.com/s3/pricing/),
[Amazon CloudWatch pricing](https://aws.amazon.com/cloudwatch/pricing/).
