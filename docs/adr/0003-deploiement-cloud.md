# ADR 0003 - Déploiement Fargate

## Décision

Le service Vélo'v sera déployé sur AWS ECS avec le mode Fargate, une tâche publique
sur un réseau `awsvpc`, une adresse IP publique et un groupe de sécurité limité à la
adresse publique de la salle. Le modèle est lu depuis S3 grâce au rôle de tâche.

## Pourquoi Fargate

- L'API est un service HTTP long-lived; Fargate fournit un processus toujours disponible
  sans administrer un serveur EC2.
- La charge est faible et irrégulière; une tâche de 0.5 vCPU et 1 Go suffit pour la
  première mesure.
- L'image est identique à celle de la VM et le modèle est versionné dans S3.
- Le coût peut être arrêté immédiatement avec `desired-count=0`.

## Alternatives écartées

- **Lambda** : les temps de démarrage, la limite de durée et la gestion d'un serveur ASGI
  rendent le comportement moins prévisible pour une API de production.
- **Batch** : adapté aux traitements finis, pas à une API HTTP interactive.
- **EC2** : ajoute la maintenance du système, des correctifs, du stockage et du scaling
  sans bénéfice pour cette charge.

## Conséquences

- Une seule tâche est un point de panne; c'est acceptable pour le TP, avec une
  restauration mesurée par le redémarrage du service.
- La mesure de 7 040 requêtes atteint 61.91 req/s, 0 % d'erreurs et un p95 de 230 ms.
  Le SLO de 200 ms n'est pas atteint; Fargate reste retenu pour le pilote, mais une tâche
  à 1 vCPU/2 Go doit être testée avant toute mise en production.
- Une IP publique est nécessaire pour joindre le service depuis la salle. Le groupe de
  sécurité doit rester limité à `/32`.
- Le rôle de tâche ne reçoit que `s3:GetObject` et `s3:ListBucket` sur le préfixe
  `models/*` du bucket du projet.
- La décision est révisée si la latence p95 dépasse 200 ms de manière durable, si la
  disponibilité devient insuffisante ou si le trafic justifie un ALB et plusieurs tâches.
