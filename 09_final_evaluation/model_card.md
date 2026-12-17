# Fiche modèle — EfficientNet-B0, phase 8

**Statut** — candidat à un pilote local supervisé. L’usage public autonome reste à valider. Le classement de validation avant test (ROC-AUC vidéo 0,99395 contre 0,95484) a déterminé le choix. Poids ImageNet adaptés en deux étapes sur 17 390 portraits d’entraînement. Checkpoint de l’époque 20. SHA-256 du fichier best_model.pth :

```
9d6ced76dcb0aef38b5b5376c1a4382414235e0bbdae06755b970b1d96441b23
```

Entrée prévue pour Predictor — fichier vidéo local de confiance, au plus 512 Mio, 18 000 images et 8 294 400 pixels par image. OpenCV décode séquentiellement et sélectionne 20 indices uniformes distincts, ou tous les indices disponibles pour les vidéos courtes. MTCNN au seuil 0,95, taille minimale 20, plus grande surface visible, puis confiance et position gauche. Alignement à cinq points, marge 0,15 et une interpolation vers RGB 224 × 224. Normalisation ImageNet des phases 6 à 8. Moyenne des scores softmax de classe 0. Décision FAKE=0 si score ≥ 0,6591892287135124, sinon REAL=1. Règle figée de prudence sous cinq portraits utilisables, sans validation spécifique de ce minimum. Un fichier invalide ou une abstention ne reçoit aucune classe.

Sur le test local, 57/62 manipulations détectées et 38/38 vidéos authentiques acceptées. Voir le rapport pour les intervalles. L’alignement et le choix du visage peuvent changer de personne au cours d’une séquence. Pas de suivi d’identité, de son, ni d’analyse de manipulation hors visage. Le score peut être trompeur pour des contenus inconnus. Employer un examen humain et d’autres éléments de preuve. Ne pas utiliser seul pour certifier une vidéo ou incriminer une personne.

Les 14 identifiants communs entraînement/test et les identités YouTube inconnues excluent toute conclusion sur les personnes inédites. Les performances sur d’autres corpus, codecs, générateurs et sous-groupes restent inconnues. Avant toute exposition externe, prévoir une validation indépendante, des contrôles de ressources et d’isolement du décodeur, une gestion des erreurs et des données biométriques et une surveillance des dérives. Aucun serveur déployé.
