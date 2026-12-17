# Prisme — Guide pas à pas de la phase 10

Ce guide explique comment lancer l’application sous Windows 11 avec Ubuntu WSL2, analyser une vidéo et vérifier le résultat. Le modèle EfficientNet-B0 est déjà entraîné et l’interface React est déjà compilée.

**Pour une première utilisation, suis les étapes 1 à 5.** Les étapes 6 à 8 couvrent les tests, Docker et la supervision. Utilise uniquement des vidéos locales de confiance que tu es autorisé à analyser.

## 1. Préparer le terminal Ubuntu

Ouvre Ubuntu depuis le menu Démarrer de Windows. Dans ce premier terminal, copie le bloc suivant. Les deux premières variables désignent les environnements Python déjà présents sur ton poste.

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
export API_PYTHON="$HOME/ns-3-dev/.venv/bin/python"
export MODEL_PYTHON="$HOME/.venvs/deepfake-mtcnn/bin/python"
"$API_PYTHON" -m uvicorn --version
command -v ffprobe
"$MODEL_PYTHON" -B -c 'import torch; print("CUDA disponible", torch.cuda.is_available())'
```

Vérifie que le terminal affiche une version d’Uvicorn et un chemin vers ffprobe. Si tu fermes ce terminal, répète cette étape à la prochaine ouverture.

## 2. Lancer le serveur

Dans le même terminal, choisis **une seule** des deux commandes.

### Option A — RTX 3050

Si la dernière ligne de l’étape 1 affiche `CUDA disponible True`, lance :

```bash
DEVICE=cuda bash run.sh
```

### Option B — Processeur

Si CUDA est indisponible ou que le démarrage GPU échoue, arrête le serveur avec **Ctrl+C** s’il tourne encore, puis lance :

```bash
DEVICE=cpu bash run.sh
```

Attends le message `Application startup complete`. Le serveur contrôle le modèle avant d’accepter les demandes. **Laisse ce terminal ouvert** pendant l’utilisation.

## 3. Vérifier le service

Ouvre un **deuxième terminal Ubuntu** et exécute :

```bash
curl -fsS http://127.0.0.1:8080/health
echo
curl -fsS http://127.0.0.1:8080/ready
echo
```

- `/health` doit renvoyer `{"status":"ok"}`.
- `/ready` indique le périphérique actif, le seuil, la taille maximale et la durée maximale. Vérifie la valeur de `device` pour savoir si l’application utilise `cuda` ou `cpu`.

## 4. Analyser une vidéo dans Windows

1. Ouvre [Prisme dans le navigateur](http://127.0.0.1:8080).
2. Dépose un MP4 dans la zone prévue ou clique sur **Choisissez un fichier**.
3. Vérifie l’aperçu. Les limites initiales sont **100 Mo et 60 secondes**. Utilise une seule piste vidéo H.264 ou MPEG-4.
4. Clique sur **Lancer l’analyse**. La progression indique les étapes du traitement. Elle peut rester à 45 % pendant que le modèle travaille.
5. Consulte le résultat, le score, le nombre d’images traitées, les visages retenus et le temps total.

| Résultat | Signification |
|---|---|
| FAKE | Le score atteint ou dépasse le seuil de 0,6591892287135124. |
| REAL | Le score est inférieur au seuil. Une manipulation reste possible. |
| Indices insuffisants | Moins de cinq portraits sont exploitables. Aucune classe n’est attribuée. |

Le moteur analyse jusqu’à 20 images et retient au maximum un visage principal par image. Un score de 0,90 n’établit pas une probabilité de manipulation de 90 %. Le modèle peut se tromper et n’analyse pas l’audio.

## 5. Surveiller et arrêter

Pour observer l’activité de la RTX 3050 pendant l’analyse, utilise le deuxième terminal :

```bash
watch -n 1 nvidia-smi
```

**Ctrl+C dans le deuxième terminal** arrête la surveillance. **Ctrl+C dans le premier terminal** arrête l’application. Attends la fin des analyses en cours avant de fermer Ubuntu.

## 6. Tester le fonctionnement — facultatif

Laisse le serveur actif. Dans le deuxième terminal, exécute :

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
bash infra/smoke.sh
```

Ce test utilise Node.js et FFmpeg pour envoyer une courte vidéo noire synthétique. Le message attendu est `Synthetic video abstention OK`. Le moteur doit refuser de conclure en l’absence de visage.

Pour exécuter aussi la suite Python avec le modèle local :

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
export API_PYTHON="$HOME/ns-3-dev/.venv/bin/python"
export MODEL_PYTHON="$HOME/.venvs/deepfake-mtcnn/bin/python"
LOCAL_SMOKE=1 "$API_PYTHON" -B -m unittest discover -v
```

## 7. Utiliser Docker et Grafana — facultatif

Arrête d’abord le serveur de l’étape 2 pour libérer le port 8080. Dans Docker Desktop, ouvre **Settings → Resources → WSL Integration**, active Ubuntu puis applique les changements. Dans Ubuntu, vérifie que `docker version` affiche les informations du client et du serveur.

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
docker version
docker compose version
```

### Variante CPU avec supervision

```bash
docker compose --profile monitoring config -q
docker compose --profile monitoring up -d --build
docker compose --profile monitoring ps
docker compose logs --tail=40 backend
```

Ouvre [Prisme](http://127.0.0.1:8080) et [Grafana](http://127.0.0.1:3000). Le tableau suit notamment les requêtes, les erreurs, la file d’attente, la latence, le CPU et la mémoire. Prometheus reste sur le réseau interne.

Pour arrêter cette variante avant de passer au GPU :

```bash
docker compose --profile monitoring down
```

### Variante GPU avec supervision

Cette variante exige la prise en charge NVIDIA dans Docker Desktop. Depuis le même dossier :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile monitoring up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile monitoring ps
```

Après le démarrage, vérifie le champ `device` avec la commande suivante :

```bash
curl -fsS http://127.0.0.1:8080/ready
```

Pour arrêter cette variante :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile monitoring down
```

## 8. Résoudre les problèmes courants

| Symptôme | Action |
|---|---|
| Le navigateur indique une connexion refusée | Vérifie que le premier terminal reste ouvert et que le démarrage est terminé. Relance l’étape 3. |
| Le port 8080 est occupé | Arrête l’autre serveur ou la variante Docker déjà lancée. |
| Une commande Python indique un fichier introuvable | Reprends l’étape 1. Si l’environnement API n’existe plus, suis la procédure d’installation dédiée du [README](README.md). |
| CUDA est indisponible | Utilise l’option CPU de l’étape 2. |
| Le fichier est refusé | Vérifie la durée, la taille, le codec et la présence d’une seule piste vidéo. Renommer une extension ne convertit pas le fichier. |
| Le contrôle d’intégrité échoue | Vérifie les fichiers des phases 8 et 9. Ne modifie pas les empreintes pour forcer le démarrage. |
| Docker est introuvable dans WSL | Lance Docker Desktop et active l’intégration Ubuntu de l’étape 7. |

## État de validation et documentation

Les essais locaux CPU, les tests React et les échanges entre le client JavaScript et FastAPI via ASGI ont réussi. Le navigateur interactif, Docker, Grafana et les scans de sécurité complets restent à vérifier sur le poste. Garde le service accessible uniquement en local.

[Architecture](docs/architecture.md) · [API](docs/api.md) · [Sécurité](docs/security.md) · [Rapport de déploiement](docs/deployment.md)
