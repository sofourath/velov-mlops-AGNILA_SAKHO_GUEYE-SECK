# Audit de la supervision

Six défauts ont été identifiés dans la supervision initiale et corrigés :

1. **Aucune notification d'alerte** - Prometheus évaluait les règles sans envoyer les
   incidents. Alertmanager reçoit maintenant les alertes et les transmet à un récepteur
   interne vérifiable.
2. **Prometheus exposé sur toutes les interfaces** - le port 9090 pouvait être atteint
   depuis le réseau. Il est désormais limité à `127.0.0.1`.
3. **Grafana exposée directement** - le port 3000 était accessible sans proxy TLS. Grafana
   est maintenant uniquement joignable sous `/grafana/` derrière Nginx.
4. **Endpoint `/metrics` accessible depuis le proxy** - un client pouvait contourner la
   séparation entre API et supervision. Nginx retourne 404 pour `/metrics`.
5. **Dérive sans action périodique** - le rapport était produit seulement manuellement.
   `velov.monitor` est exécuté chaque jour par cron et conserve un code de sortie 1 en cas
   d'alerte.
6. **Rôle PostgreSQL créé sans vérification explicite** - le rôle Grafana pouvait dériver
   lors d'un redémarrage. Le bootstrap est idempotent et le rôle est limité à `SELECT`.
