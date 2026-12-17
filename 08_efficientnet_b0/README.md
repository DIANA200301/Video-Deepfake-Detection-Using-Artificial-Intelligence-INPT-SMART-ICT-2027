# Phase 8 — EfficientNet-B0

## Exécution dans le terminal WSL disposant de CUDA

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/08_efficientnet_b0
source ~/.venvs/deepfake-mtcnn/bin/activate
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi && \
python -m unittest -v test_model && \
python model.py --download && \
python train.py --full
```

Aucune installation. Le téléchargement utilise l’URL fournie par torchvision pour IMAGENET1K_V1 et vérifie le préfixe SHA-256 7f5810bc. Si le cache standard ne contient pas les poids, le fichier est enregistré ici. Un fichier endommagé déclenche une erreur. Le chargement strict du réseau ImageNet précède le remplacement de la couche finale. Seuls les tests synthétiques et l’inventaire des paramètres utilisent une architecture sans poids.

La commande --full effectue obligatoirement un essai CUDA avant les époques. Pour l’essai seul, utiliser python train.py --smoke. Vérifier gpu_smoke.json pour les pertes, les versions et la mémoire. Quatre mises à jour AMP sur des lots de développement couvrent les quatre niveaux de dégel. Un passage de validation suit. Le modèle de contrôle est détruit. Le modèle de production conserve ses poids ImageNet et sa tête neuve. En cas de problème de workers ou de mémoire lors du premier essai, essayer python train.py --full --workers 0 --batch-size 8. Enregistrer ce changement dans l’interprétation de la comparaison.

## Reprise

```bash
python train.py --full --resume
```

Réutiliser les mêmes options de lot et de workers. Avant le premier checkpoint, relancer sans --resume. Une reprise refait le contrôle GPU puis restaure la dernière époque complète, y compris état du modèle, meilleur état global, étape, patience, optimiseur, scheduler, GradScaler, générateurs et RNG. Les empreintes et réglages doivent correspondre. Ne charger que les checkpoints de confiance. Un seul lancement à la fois.

## Protocole

Les chargeurs utilisent FaceDataset, transformations et normalisation ImageNet de phase 6 avec spawn, copie NumPy, mélange standard et aucune pondération. Les métadonnées globales sont vérifiées, puis seules les partitions train et validation sont chargées. Aucune image du test n’est évaluée.

A entraîne seulement la tête pendant cinq époques maximum. B repart du meilleur état de A avec AdamW et scheduler neufs. Le dégel concerne les deux derniers groupes features dès B1, trois dès B4 puis quatre dès B8 si la patience le permet. Les groupes gelés restent en mode évaluation, y compris BatchNorm et profondeur stochastique. Le taux du backbone reste dix fois inférieur à celui de la tête. ReduceLROnPlateau divise les taux par deux après stagnation (patience 2). L’arrêt après cinq époques sans record vidéo peut interrompre B avant B8. Le meilleur modèle global peut rester celui de A.

Les métriques réutilisent le code de phase 7. Les résultats principaux utilisent le seuil exact du CNN, FAKE positif, et la moyenne des probabilités de classe 0 par vidéo. Les matrices sont ordonnées FAKE puis REAL, lignes réelles. Le seuil secondaire maximise la balanced accuracy vidéo sur validation et ses chiffres sont séparés dans training_statistics.json. La sélection sur validation et les identités communes limitent la généralisation. Surveiller auc_gap et les pertes dans training_history.csv. Les scores train sont calculés en ligne avec augmentation.

Durée cumulée des époques hors contrôle et sauvegarde. Latence CUDA moyenne par image sur le même lot de validation résident sur GPU, 5 passages de chauffe puis 30 passages AMP, hors lecture et transferts. Les tailles incluent les métadonnées et prédictions intégrées aux checkpoints. Les courbes, poids et prédictions sont générés par un entraînement réel. Le rapport et la comparaison initiale indiquent pending en l’absence de résultats. Ne pas exécuter --audit après le lancement de la production.
