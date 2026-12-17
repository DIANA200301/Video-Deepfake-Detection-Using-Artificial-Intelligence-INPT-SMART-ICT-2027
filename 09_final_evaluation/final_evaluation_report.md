# Phase 9 — Évaluation finale sur Celeb-DF

**EfficientNet-B0 classe correctement 95 vidéos sur 100, contre 84 pour le CNN.** Le candidat et le seuil commun ont été choisis avant le test. Les cinq erreurs du candidat sont des deepfakes manqués, dont quatre dans une même famille. Recommandation limitée à un pilote local supervisé.

## Protocole verrouillé

Le [verrou SHA-256](protocol_lock.json) couvre poids, configurations, manifestes, implémentation et prédictions historiques. Les deux états de poids sont identiques aux meilleurs états de leurs archives de reprise. Les 4 360 scores de validation de chaque modèle concordent avec ses prédictions sauvegardées. Les deux AUC vidéo ont été retrouvées avant le test. Le CNN est celui de l’époque 19 et EfficientNet celui de l’époque 20. Aucun réentraînement. Aucun ajustement sur le test.

La liste locale de 100 chemins et étiquettes concorde exactement avec la sélection. Couverture 100/100 vidéos, 2 000/2 000 portraits vérifiés par empreinte. Une passe CPU en float32 par modèle sur les portraits natifs de phase 5, normalisation de phase 6, sans augmentation. Les métriques de test portent sur ces portraits validés. La chaîne partant des vidéos brutes a été testée séparément sur trois exemples de validation. La précision numérique peut différer de l’AMP de validation.

## Résultats principaux au seuil 0,6591892287135124

Le score vidéo est la moyenne des 20 scores softmax FAKE=0. Un score supérieur ou égal au seuil prédit FAKE. Les chiffres sont en pourcentage.

| Mesure | CNN image | EfficientNet image | CNN vidéo | EfficientNet vidéo |
|---|---:|---:|---:|---:|
| Exactitude | 83,70 | 91,55 | 84,00 | 95,00 |
| Exactitude équilibrée | 84,87 | 92,85 | 85,06 | 95,97 |
| Précision FAKE | 92,71 | 98,81 | 92,59 | 100,00 |
| Rappel FAKE | 80,00 | 87,42 | 80,65 | 91,94 |
| Spécificité | 89,74 | 98,29 | 89,47 | 100,00 |
| F1 | 85,89 | 92,77 | 86,21 | 95,80 |
| ROC-AUC | 94,10 | 98,47 | 95,16 | 98,64 |
| Average Precision | 95,41 | 99,12 | 96,30 | 99,26 |
| Taux de faux positifs | 10,26 | 1,71 | 10,53 | 0,00 |
| Taux de faux négatifs | 20,00 | 12,58 | 19,35 | 8,06 |

ROC-AUC par trapèzes. Average Precision non interpolée, somme de la précision multipliée par chaque augmentation de rappel, à scores égaux regroupés. Les matrices suivent l’ordre FAKE, REAL en lignes réelles et colonnes prédites. Les résultats et les courbes ont été contrôlés à partir des scores. Les valeurs numériques principales ont été vérifiées indépendamment avec scikit-learn.

![Comparaison](model_comparison.png)
![Matrices](confusion_matrices.png)
![ROC](roc_curves.png)
![Précision et rappel](precision_recall_curves.png)

## Incertitude

Bootstrap en grappes avec 2 000 tirages de 42 groupes avec remise, graine 42. Toutes les vidéos et images d’un groupe reçoivent la même multiplicité. Intervalles percentiles à 95 % conditionnels aux groupes observés. Les mêmes tirages permettent de calculer les écarts appariés EfficientNet moins CNN.

| Vidéo | CNN | EfficientNet | Écart en points, IC 95 % |
|---|---:|---:|---:|
| Exactitude | 84,0 [75,0 ; 92,3] | 95,0 [84,6 ; 100] | +11,0 [3,6 ; 16,5] |
| ROC-AUC | 95,16 [91,18 ; 99,17] | 98,64 [94,86 ; 100] | +3,48 [−0,88 ; 7,43] |
| F1 | 86,21 | 95,80 | +9,59 [3,38 ; 14,95] |

L’écart d’AUC reste incertain car son intervalle inclut zéro. Un bootstrap sans faux positif observé ne peut en générer. Aucune garantie de spécificité parfaite, avec 38 vidéos REAL seulement. Les groupes ne corrigent pas la dépendance entre personnes récurrentes. Les intervalles par image et vidéo pour les autres mesures figurent dans [les statistiques](test_statistics.json).

## Expérience secondaire préspécifiée

À 0,30511687536491083, seuil EfficientNet optimisé sur validation, 58 vrais positifs, 4 faux négatifs, 1 faux positif et 37 vrais négatifs. Exactitude 95 %, précision 98,31 %, rappel 93,55 %, spécificité 97,37 %, F1 95,87 %. Le classement, les AUC et l’AP restent inchangés. Le seuil déployable reste celui du protocole principal. Voir [les mesures complètes](model_comparison.csv) et [l’analyse des erreurs](error_analysis.md).

## Coût et limites

WSL2 CPU, PyTorch 2.2.2+cu121, trois threads, lot de 16, trois passages de chauffe puis 20 chronométrés sur des images de validation en mémoire. Pas de lecture ni de détection dans les mesures du modèle seul.

| Modèle | Chargement avec vérification | Taille en octets | ms/image en lot | Images/s | p95 lot | RSS cumulée |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0,102 s | 2 020 578 | 15,30 | 65,34 | 255,9 ms | 746 Mio |
| EfficientNet-B0 | 0,640 s | 16 835 558 | 17,40 | 57,47 | 330,8 ms | 794 Mio |

Initialisation du moteur 0,59 s. Vidéo brute jusqu’à la décision, 1,49 à 2,20 s sur trois vidéos de validation, moyenne 1,73 s, débit 0,58 vidéo/s. Pic RSS cumulé 962 Mio. RSS du processus incluant les bibliothèques, sans isolation de la mémoire propre à chaque modèle. GPU inaccessible dans la session, aucune mesure de VRAM d’inférence. Les essais de développement ne constituent pas un test de charge.

La phase 3 n’avait trouvé aucune collision interpartition de groupe ou de quasi-doublon selon ses empreintes. Les neuf positions et seuils perceptuels peuvent manquer des extraits courts, recadrés ou modifiés. Les 14 identifiants partagés et les personnes non identifiées dans YouTube-real empêchent de conclure à la généralisation hors identité ou hors corpus. [Fiche du modèle](model_card.md).
