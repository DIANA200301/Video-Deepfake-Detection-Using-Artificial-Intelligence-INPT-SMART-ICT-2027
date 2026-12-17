# Phase 7 — Entraînement CUDA

Modèle initialisé aléatoirement, 389,410 paramètres entraînables. Quatre convolutions 3×3 sans biais, 32/64/128/256 canaux, BatchNorm, ReLU, MaxPool 2×2, moyenne spatiale globale, dropout 0,3 et deux logits.

Périphérique NVIDIA GeForce RTX 3050 6GB Laptop GPU, AMP True, lots de 16, 2 workers. AdamW, LR initial 0.001, décroissance 0.0001. Perte pondérée activée = False. Graine 42.

Entraînement sur 17390 images de 870 vidéos. Validation sur 4360 images de 218 vidéos. Aucune évaluation du test officiel.

20 époque(s). Meilleure époque 19 selon l’AUC vidéo de validation. Seuil FAKE retenu sur validation 0.659189.

| Mesure de validation | Image | Vidéo |
|---|---:|---:|
| loss | 0.34282 | 0.27124 |
| accuracy | 0.83188 | 0.88532 |
| balanced_accuracy | 0.84471 | 0.90359 |
| precision | 0.93219 | 0.97619 |
| recall | 0.80586 | 0.84828 |
| f1 | 0.86443 | 0.90775 |
| roc_auc | 0.92899 | 0.95484 |
| tp | 2337 | 123 |
| fn | 563 | 22 |
| fp | 170 | 3 |
| tn | 1290 | 70 |

La classe positive est FAKE (0). Moyenne des probabilités de classe 0 par vidéo. Seuil maximisant la balanced accuracy vidéo appliqué aux deux niveaux. La sélection de ce seuil sur les mêmes observations rend les mesures de validation optimistes.

Durée cumulée des époques 2391.35 s. Pic RSS du processus principal 1521.5 Mio (hors workers).
Pics CUDA par époque, maxima alloué 386.4 Mio et réservé 566.0 Mio.

![Historique](training_curves.png)
![ROC](validation_roc_curve.png)
![Confusion](validation_confusion_matrix.png)
