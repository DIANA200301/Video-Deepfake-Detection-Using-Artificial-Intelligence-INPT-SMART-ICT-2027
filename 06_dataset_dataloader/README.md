# Phase 6 — Dataset et DataLoader

Depuis la racine du projet dans WSL, sans installer de paquet supplémentaire, exécuter les commandes suivantes.

```bash
source ~/.venvs/deepfake-mtcnn/bin/activate
cd 06_dataset_dataloader
export PYTHONDONTWRITEBYTECODE=1
set -eo pipefail
python -m unittest -v test_dataset 2>&1 | tee -a execution.log
python validate_dataset.py 2>&1 | tee -a execution.log
python visualize_batches.py
```

Pour vérifier la RTX 3050 dans le terminal WSL disposant de l’accès GPU, lancer ensuite ces deux commandes.

```bash
nvidia-smi
python validate_dataset.py --gpu
```

Le contrôle transfère un lot de validation sur CUDA, calcule sa moyenne et affiche le périphérique et la mémoire allouée. Il ne mesure pas une accélération d’entraînement. Les DataLoaders livrent des tenseurs CPU avec mémoire épinglée si CUDA est disponible.

## Utilisation depuis ce dossier

```python
from dataset import CFG, records
from dataloader import loaders, weights, criterion

data = records()
cfg = dict(CFG)
batches = loaders(cfg, data)
batch = next(iter(batches["train"]))
print(batch["image"].shape, batch["label"].dtype, batch["video_id"][0])
print(weights(data["train"]))
loss = criterion(cfg, data)
```

Construire les chargeurs une seule fois par expérience. Le constructeur initialise les générateurs Python, NumPy et PyTorch. À chaque époque les tirages évoluent. La reproductibilité suppose les mêmes versions, paramètres, nombre de workers et ordre des appels. Réserver test à l’évaluation finale. Conserver video_id et group_id pour l’agrégation future.

Dans dataset_config.yaml, utiliser normalization: imagenet pour EfficientNet ou la chaîne none pour les seules intensités [0,1]. Les champs mean et std sont personnalisables. Seul train peut être mélangé, pondéré ou tronqué. Garder drop_last à false pour conserver toutes les observations.

- Par défaut, aucun rééquilibrage. Pour pondérer la perte seule, activer weighted_loss puis utiliser criterion. Déplacer ensuite la perte sur le même périphérique que les scores.
- Pour échantillonner avec remise, activer uniquement weighted_sampler. Un tirage par observation en moyenne sur l’ensemble, avec répétitions et omissions possibles. Ne pas utiliser cet échantillonneur pour mesurer la couverture.
- La configuration initiale utilise zéro worker. Pour reproduire la variante multiprocessus testée ici, régler num_workers à 2 et copy_batches à true. En cas de problème de multiprocessing, revenir à zéro. Le benchmark force le transfert par copie pour les workers. Laisser les entrées de lancement sous une garde Python __main__.
