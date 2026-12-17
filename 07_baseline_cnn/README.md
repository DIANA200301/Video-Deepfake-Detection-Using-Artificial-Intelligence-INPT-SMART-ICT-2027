# Phase 7 — Baseline CNN

Les sorties sont identifiées par le champ mode. Les fichiers smoke, y compris les deux .pth, proviennent d’un essai limité. La première exécution complète démarre avec des poids neufs et remplace ces sorties. Aucun poids préentraîné. Aucun accès aux images du test. Les métadonnées globales de la phase 6 servent aux contrôles de provenance.

## Lancer dans le terminal WSL avec accès à la RTX 3050

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/07_baseline_cnn
source ~/.venvs/deepfake-mtcnn/bin/activate
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi && \
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))' && \
python -m unittest -v test_model && \
python train.py --smoke && \
python train.py --full
```

Le mode smoke utilise 32 images d’entraînement et 16 de validation (deux images par vidéo, classes équilibrées). Le mode full exige CUDA et utilise les 17 390 images d’entraînement et 4 360 de validation. Les deux modes effectuent un pas d’optimisation de contrôle, vérifient les gradients et un lot de validation, puis réinitialisent le modèle, l’optimiseur et les graines. Les pics CUDA alloués et réservés figurent dans training_statistics.json pour le contrôle, dans training_history.csv pour chaque époque. La RAM mesurée est le maximum RSS cumulé du processus principal.

Les paramètres viennent de training_config.yaml. Les transformations et le chargement vérifié utilisent la phase 6, avec deux workers spawn, copie NumPy et pin_memory sur CUDA. Le contrôle initial réduit le lot de moitié en cas de mémoire GPU insuffisante, et réessaie avec zéro worker si le chargement échoue. En cas de besoin avant le premier checkpoint complet, utiliser python train.py --full --batch-size 8 --workers 0. Les réglages d’une reprise sont verrouillés. Sur CPU, seule la commande python train.py --smoke est acceptée.

## Reprendre après interruption

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/07_baseline_cnn
source ~/.venvs/deepfake-mtcnn/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python train.py --full --resume
```

Reprise au début de l’époque suivant la dernière époque enregistrée. Si aucune époque complète n’a été enregistrée, relancer la première séquence. Le dernier checkpoint contient poids, meilleur état, AdamW, ReduceLROnPlateau, GradScaler, historique, compteurs, RNG et générateurs de chargement. Les empreintes du code et des manifestes et la configuration sont vérifiées. Ne charger que les checkpoints locaux de confiance. Le mode full empêche d’écraser accidentellement un entraînement complet. Pour une autre expérience, archiver auparavant ses résultats et ses deux checkpoints hors du dossier actif. Un seul processus de lancement à la fois.

## Lecture des résultats

CrossEntropyLoss standard, échantillonnage aléatoire sans remise et sans pondération. Pour une expérience séparée, weighted_loss active les poids calculés uniquement sur train. Le scheduler réduit le LR de moitié après stagnation de l’AUC vidéo (patience 2). Arrêt après cinq époques sans amélioration stricte. L’historique rapporte les scores entraînement en ligne avant chaque mise à jour et les scores validation en mode eval, seuil fixe 0,5. La perte des tableaux est la log-loss non pondérée des probabilités, bornée à 1e-12, même pour une expérience pondérée.

Le fichier best_model.pth conserve les poids dans model, l’époque, l’AUC et les prédictions de validation. Le seuil final est ajouté après la dernière époque. evaluate.py est le module d’inférence et d’export appelé par train.py. Les prédictions et graphiques finaux utilisent la meilleure époque. Les lignes et colonnes des matrices suivent FAKE puis REAL. Les identités partagées documentées en phase 3 limitent les conclusions sur les personnes inconnues. Aucun test officiel ni modèle EfficientNet.
