# Rapport de validation locale — 17 décembre 2026

## Confirmé

- Verrou SHA-256 de la phase 9 vérifié avant chargement. Seuil 0,6591892287135124, EfficientNet-B0, CPU. Aucun réentraînement, aucune nouvelle évaluation du test officiel.
- Huit tests Python réussis en 12,45 secondes, dont intégration ASGI avec vidéo de validation, clip noir, limites, erreurs, expiration du processus, contrôle de nettoyage, disponibilité, métriques et liste d’inclusion Docker.
- Dernière exécution CPU sur la vidéo de validation autorisée de 10,867 s. Vingt images traitées, vingt portraits retenus, REAL, score 0,000157. Délai global de 5,081 s dont 1,368 s de pipeline vidéo. Une mesure ponctuelle ne constitue pas une garantie de débit.
- MP4 noir synthétique de dix images, aucune détection et aucun label. Test supplémentaire du client JavaScript réel, transport par flux standard vers FastAPI ASGI, ffprobe puis moteur Phase 9, retour insuffisant vérifié (2,843 s, hors démarrage initial). Reproduction avec les variables du README et `"$API_PYTHON" -B -m tests.client_bridge`.
- Installation npm ci depuis trois archives locales vérifiées avec le lockfile. Reconstruction identique octet par octet et six tests Node réussis, dont rendu serveur du vrai composant React. Bundle et SBOM frontend fournis.
- Syntaxe Python, Node, Bash et lecture YAML locale vérifiées. Dix panneaux Grafana définis. Métriques Prometheus exposées pendant les essais ASGI.
- Aucun paquet des environnements historiques modifié. Aucun port public ouvert, aucune image publiée.

## À vérifier sur le poste

La session bloque les sockets TCP, y compris le bind sur 127.0.0.1. Aucun test réseau réel ni rendu visuel interactif sous navigateur ne peut être déclaré réussi ici. Le test Playwright de la CI utilise une API simulée. Vérifier manuellement le glisser-déposer, la lecture du MP4, le résultat et le rendu mobile. Valider ensuite le test HTTP synthétique avec infra/smoke.sh.

Docker Desktop ne fournit pas de daemon dans cette distribution WSL. La présence des fichiers YAML ne garantit pas un démarrage Compose réussi. Les builds, les healthchecks réseau, la supervision Grafana/Prometheus et le profil CUDA de phase 10 restent à vérifier. La CI n’a pas été exécutée. Voir security.md pour les limites de vérification. Le répertoire courant ne fournit pas de métadonnées Git utilisables. Ne pas envoyer les données historiques ou le checkpoint dans un dépôt pour déclencher la CI.

## Critère de mise à disposition

Pilote local uniquement sur vidéos de confiance. Bloquer toute ouverture externe tant que les contrôles de sécurité, l’authentification, les tests d’isolation, la validation de charge et les mesures de protection des médias ne sont pas terminés.
