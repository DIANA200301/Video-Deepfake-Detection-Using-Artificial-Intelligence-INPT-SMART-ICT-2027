# Rapport sécurité — pilote local

## Périmètre et limites

Accès local uniquement. Pas de comptes ni d’autorisation multiutilisateur. Les contrôles d’origine, l’en-tête spécifique, les identifiants aléatoires et le filtrage des hôtes ne remplacent pas une authentification. Le mode Docker limite les ressources, le système de fichiers et le réseau. En lancement WSL direct, le processus enfant possède les droits locaux du compte. Les fichiers temporaires sont privés, retirés dans finally, et placés en tmpfs en conteneur. Un arrêt brutal hors conteneur peut laisser un dossier temporaire. Les résultats expirent et sont purgés en mémoire. Les journaux JSON sont limités aux états et durées. Les chemins et identifiants ne sont pas des étiquettes Prometheus.

Pas d’URL, de chemin utilisateur, de checkpoint envoyé, ni de commande shell interprétée. Contrôles indépendants du type HTTP, de la taille annoncée et réelle, de la signature MP4, du codec, des durées et des dimensions. ffprobe et OpenCV sont limités au démultiplexeur MOV/MP4 et au protocole file avec références externes désactivées. Ces mesures ne garantissent pas l’absence de vulnérabilités dans les bibliothèques natives. Les fichiers hostiles restent hors périmètre de ce pilote.

## Risques ouverts

- Version héritée torch 2.2.2 concernée par [CVE-2025-32434](https://github.com/advisories/GHSA-53q9-r3pm-6pq6). Le paramètre weights_only ne suffit pas à sécuriser les anciens chargeurs. Le point d’entrée vérifie le verrou et la somme SHA-256 locale avant chargement. Le montage du seul checkpoint en lecture seule réduit le risque sans corriger la dépendance. Prévoir une migration isolée, revue de compatibilité MTCNN et revalidation avant usage externe. Aucun paquet historique modifié.
- Le décodeur manipule des données non fiables. Avant un accès externe, imposer authentification, quotas par utilisateur, isolation renforcée, TLS, contrôle de conservation et tests de charge. Le proxy et le tableau de bord ne sont pas destinés à Internet.
- L’audit npm a échoué sur la résolution DNS du registre. Aucun avis favorable n’est déduit. Bandit, pip-audit, Gitleaks et Trivy ne sont pas disponibles dans la session. Les alertes de ces outils sont inconnues. Le SBOM frontend CycloneDX est produit depuis le lockfile. Les SBOM des images sont en attente.
- Les journaux de niveau applicatif n’incluent ni identité ni média. Ne jamais activer des journaux HTTP détaillant les URL contenant des jetons. Ne jamais versionner de .env, médias ou poids. Vérifier séparément les répertoires historiques avant tout éventuel ajout à Git.

## Contrôles de livraison

Seule exception au dossier de phase, ../.github/workflows/phase10.yml est l’entrée GitHub Actions demandée. Elle lance tests et lint Python/JavaScript, navigateur synthétique, Gitleaks avec masquage, Bandit, pip-audit, npm audit, validation Compose, construction CPU et tests d’image. infra/scan.sh génère les SBOM CycloneDX et lance Trivy sur des archives locales. Les archives ne sont pas publiées. Les SBOM uniquement sont conservés en CI. Aucune commande de publication ni de mise en production.

La CI doit rester bloquante si un scanner échoue, si des secrets sont présents ou si des vulnérabilités sont détectées. Aucune exception active. Toute éventuelle dérogation de risque faible ou modéré exige identifiant, propriétaire, justification, mesure compensatoire et échéance de 30 jours maximum, avec revue explicite. Aucun secret ou risque critique exploitable accepté. Les versions directes des outils sont spécifiées. Les images de base et dépendances transitives Python devront être verrouillées par empreinte après validation en ligne pour une reconstruction bit à bit. Les images GPU doivent également être contrôlées avant utilisation hors poste.
