# Prisme — Phase 10

Prototype local de détection de manipulations faciales. Il réutilise le checkpoint EfficientNet-B0 de phase 8 et le moteur gelé de phase 9. Il n’entraîne aucun modèle. Les phases 1 à 9 doivent rester à leur emplacement d’origine.

## Démarrage immédiat sur ce poste WSL

Le bundle React est déjà construit. Le terminal de validation possède FastAPI dans un environnement distinct de celui de PyTorch. Les commandes suivantes utilisent ces deux interpréteurs en lecture seule. Aucun sudo nécessaire.

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
export API_PYTHON="$HOME/ns-3-dev/.venv/bin/python"
export MODEL_PYTHON="$HOME/.venvs/deepfake-mtcnn/bin/python"
export DEVICE=cpu
bash run.sh
```

Attendre la fin du contrôle des poids et ouvrir **http://127.0.0.1:8080**. Pour la RTX 3050, arrêter le processus avec Ctrl+C puis relancer dans ce même terminal avec `DEVICE=cuda bash run.sh`. Le service refuse de démarrer si le périphérique choisi ou les poids sont indisponibles. Garder un seul worker Uvicorn. Utiliser uniquement des vidéos autorisées et de confiance.

Pour éviter la dépendance à l’environnement API déjà présent, créer une fois un environnement dédié avec un accès réseau. Le modèle conserve son environnement original.

```bash
python3.12 -m venv ~/.venvs/prisme-api
export API_PYTHON="$HOME/.venvs/prisme-api/bin/python"
"$API_PYTHON" -m pip install -r backend/requirements-test.txt
"$API_PYTHON" -m pip check
command -v ffprobe
bash run.sh
```

## Vérifications depuis un second terminal

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/10_fullstack_devsecops
export MODEL_PYTHON="$HOME/.venvs/deepfake-mtcnn/bin/python"
export API_PYTHON="$HOME/ns-3-dev/.venv/bin/python"
curl -fsS http://127.0.0.1:8080/ready
bash infra/smoke.sh
LOCAL_SMOKE=1 "$API_PYTHON" -B -m unittest discover -v
```

Le test HTTP crée brièvement un MP4 noir synthétique avec FFmpeg et vérifie l’abstention via le client JavaScript. LOCAL_SMOKE active les tests réels sur le checkpoint local, une vidéo de validation autorisée et le clip synthétique. Les tests CI utilisent des données synthétiques et des réponses contrôlées. Pour reconstruire le frontend avec Node 22 ou ultérieur :

```bash
cd frontend
npm ci --ignore-scripts --no-audit
NODE_ENV=production node test.cjs
npm run build
node --check bundle.js
cd ..
```

## Docker Desktop et supervision

Activer dans Docker Desktop l’intégration WSL pour la distribution Ubuntu utilisée. Vérifier que docker version affiche aussi un serveur. Depuis le dossier de la phase 10, choisir une variante à la fois. Les variables facultatives de .env.example sont lues par Compose via un fichier .env local. Pour le lancement sans Docker, exporter directement les variables dans Bash.

```bash
docker version
docker compose --profile monitoring config -q
docker compose --profile monitoring up -d --build
docker compose ps
docker compose logs --tail=40 backend
```

Interface sur http://127.0.0.1:8080 et tableau de bord sur http://127.0.0.1:3000. Prometheus reste sur le réseau privé. Le tableau est en lecture locale anonyme sans mot de passe administrateur. Ne pas transférer les ports vers Internet. Pour arrêter, exécuter `docker compose --profile monitoring down`. Sans monitoring, exécuter `docker compose up -d --build`.

Variante GPU optionnelle avec Docker Desktop configuré pour NVIDIA et WSL2 :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile monitoring config -q
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile monitoring up -d --build
curl -fsS http://127.0.0.1:8080/ready
```

Le montage nécessite le fichier ../08_efficientnet_b0/best_model.pth existant. Aucune donnée privée ne doit être ajoutée aux images. Utiliser exclusivement le contexte et le Dockerfile indiqués dans Compose avec BuildKit.

## Documentation

- [Architecture](docs/architecture.md)
- [API](docs/api.md)
- [Sécurité et contrôles](docs/security.md)
- [Validation et déploiement](docs/deployment.md)
- [SBOM frontend](docs/frontend.cdx.json)
