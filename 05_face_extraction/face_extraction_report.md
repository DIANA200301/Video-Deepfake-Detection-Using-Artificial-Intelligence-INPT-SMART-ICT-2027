# Phase 5 — Extraction et alignement MTCNN

23 750 PNG RGB de 224 × 224 pixels validés pour 23 760 images (99,958 %). Taille des PNG 1 350 938 108 octets. Les 1 188 vidéos sont représentées. 1 179 ont 20 portraits, huit en ont 19 et une en a 18.

| Ensemble | Détections | Images | Taux |
|---|---:|---:|---:|
| Entraînement | 17 390 | 17 400 | 99,943 % |
| Validation | 4 360 | 4 360 | 100 % |
| Test | 2 000 | 2 000 | 100 % |
| REAL (1) | 8 071 | 8 080 | 99,889 % |
| FAKE (0) | 15 679 | 15 680 | 99,994 % |
| Celeb-real | 3 072 | 3 080 | 99,740 % |
| Celeb-synthesis | 15 679 | 15 680 | 99,994 % |
| YouTube-real | 4 999 | 5 000 | 99,980 % |

## Protocole

Python 3.12.3, torch 2.2.2+cu121, torchvision 0.17.2+cu121 et facenet-pytorch 2.6.0. GPU disponible dans le terminal utilisateur, indisponible dans la session de production. Exécution CPU avec six tâches, lots de deux, 1 198,30 secondes hors vérification finale. Les 30 portraits du test initial ont été réutilisés.

Le test de développement a donné 30 succès sur 30. Inspection visuelle des détections et des portraits dans alignment_samples.png avant gel du seuil 0,95 et de la marge 0,15. Les yeux, le nez, la bouche et le menton sont visibles sur les exemples. Certains portraits restent flous. Aucune adaptation sur le test. Choix par surface visible puis confiance et position. Sur 2 145 images MTCNN a proposé plusieurs candidats avant filtrage. La personne choisie peut varier entre images. La transformation géométrique par cinq points est documentée dans README.md. Aucune augmentation ni normalisation de sortie.

## Analyse des échecs

Dix no_face dans neuf vidéos d’entraînement, dont deux images noires identiques aux indices 63 et 72 de id10_0006. L’inspection de misses.png montre aussi des écrans de transition, des illustrations, des scènes sombres, floues ou sans visage bien visible. Voir failed_detections.csv pour tous les cas. Aucun échec technique. La classe REAL a 0,105 point de pourcentage d’échecs de plus que FAKE. Sur 139 familles avec les deux classes, la moyenne des différences par famille est de 0,216 point en défaveur des originaux. Ces rares observations corrélées et les différences de contenu ne suffisent pas à établir un biais systématique du détecteur. Ne pas utiliser l’absence de visage comme signal de classe.

## Contrôles

Six tests automatisés réussis, pip check sans conflit. Validation exhaustive des chemins, dimensions, SHA-256, paramètres géométriques, partitions, classes, groupes et correspondance des fichiers au manifeste. Aucun PNG supplémentaire ni empreinte de portrait partagée entre partitions. Le taux de détection ne mesure pas l’exactitude du choix du visage. Les limitations de recouvrement des identités en phase 3 demeurent. Pour la suite utiliser uniquement detection_status égal à ok tout en conservant le rattachement aux vidéos et les partitions. Aucune phase 6 exécutée.
