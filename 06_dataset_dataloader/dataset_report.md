# Phase 6 — Résultats

Les 23 750 portraits retenus ont tous été relus et décodés. SHA-256, format PNG, mode RGB et dimensions 224 × 224 conformes. Les dix détections manquées restent exclues sans changement de classe. Les 1 188 vidéos sont représentées. Les 2 000 fichiers du test ont uniquement fait l’objet de contrôles d’intégrité et de couverture. Les essais de transformations d’évaluation utilisent un portrait de validation.

| Partition | FAKE 0 | REAL 1 | Total | Vidéos | Groupes | Lots de 32 | Dernier lot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 11 539 | 5 851 | 17 390 | 870 | 292 | 544 | 14 |
| Validation | 2 900 | 1 460 | 4 360 | 218 | 73 | 137 | 8 |
| Test | 1 240 | 760 | 2 000 | 100 | 42 | 63 | 16 |

Aucun chemin de portrait, SHA-256, identifiant vidéo ou groupe commun entre partitions. Les identités partagées et les identités YouTube inconnues de la phase 3 restent une limite. Les 18 à 20 portraits par vidéo ont un poids individuel égal en échantillonnage standard. L’évaluation future devra aussi donner une voix à chaque vidéo.

Les poids par classe calculés uniquement sur train valent 17 390 / (2 × effectif de classe), soit environ 0,7535 pour FAKE et 1,4861 pour REAL. Le comportement par défaut est sans pondération et sans remise. L’option de perte pondérée et le tirage pondéré sont exclusifs.

## Transformations et contrôles

Images chargées à la demande et vérifiées à chaque lecture. Seul l’entraînement utilise miroir horizontal (50 %), rotation bilinéaire de ±3° maximum (50 %, bords réfléchis), luminosité et contraste de 0,94 à 1,06. La rotation peut lisser des traces fines, son effet sur la performance reste inconnu. Les trois partitions partagent la conversion float32 RGB CHW et la normalisation ImageNet. Les labels int64 conviennent à CrossEntropyLoss. Six tests réussis, dont la reproductibilité du premier lot avec zéro et deux workers. Le premier lot de développement a la forme [32, 3, 224, 224].

![Même portrait, cinq tirages](augmentation_samples.png)

[Lot de 32 portraits](batch_samples.png) · [Distribution](class_distribution.png)

## Mesures de chargement CPU

| Lot | Workers | Images/s | PSS observée (Mio) |
|---:|---:|---:|---:|
| 16 | 0 | 89,99 | 459,5 |
| 32 | 0 | 68,39 | 526,7 |
| 64 | 0 | 102,38 | 565,8 |
| 16 | 2 | 220,21 | 678,3 |
| 32 | 2 | 244,72 | 686,0 |
| 64 | 2 | 239,04 | 769,8 |

Un passage sur les mêmes 512 indices mélangés de train par configuration, graine 42, démarrage inclus. PSS Linux cumulée du processus et de ses enfants, maximum des relevés au premier lot, à 256 et à 512 images. Le pic instantané peut être supérieur. Cache disque, ordre des essais et charge concurrente influencent fortement ces mesures. Aucun calcul de modèle.

Les deux premiers essais multiprocessus ont rencontré des restrictions de partage de tenseurs et du gestionnaire de mémoire partagée. Les six mesures finales figurent dans dataset_statistics.json. Le mode à deux workers passe par une copie des tableaux NumPy via les canaux de communication PyTorch. Python 3.12 a averti du risque de blocage de fork en contexte multithread. Conserver 32 et zéro worker au départ. Refaire les mesures sur le terminal cible avant d’augmenter la concurrence.

PyTorch 2.2.2+cu121 et torchvision 0.17.2+cu121 déjà installés. CUDA indisponible dans la session de mesure. Le README décrit le contrôle sur la RTX 3050. Aucun entraînement ni réglage sur le test.
