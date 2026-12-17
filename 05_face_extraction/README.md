# Phase 5 — Détection et alignement

Environnement installé et validé dans WSL. environment.json décrit le terminal utilisateur avec CUDA et session_environment.json le processus CPU de cette exécution. Ne pas réinstaller les dépendances dans cet environnement.

```bash
cd /mnt/c/Users/moham/Documents/3INE/deepFake/05_face_extraction
source ~/.venvs/deepfake-mtcnn/bin/activate
export PYTHONDONTWRITEBYTECODE=1
set -e
python -m pip check
python -m unittest -v test_faces
```

Pour valider les sorties existantes uniquement, lancer les deux dernières commandes de la section de production. Pour une nouvelle évaluation de développement, utiliser le même environnement.

```bash
python detect_faces.py --smoke
python validate_faces.py --smoke
```

Le choix CPU correspond à la session actuelle. Pour un GPU accessible, choisir dans un environnement neuf la variante CUDA compatible avec le pilote pour [cette paire PyTorch](https://pytorch.org/get-started/previous-versions/). Les versions proposées sont dictées par [facenet-pytorch 2.6.0](https://pypi.org/project/facenet-pytorch/2.6.0/). Utiliser uniquement les poids fournis par le paquet.

Examiner alignment_samples.png et smoke_face_statistics.json. Vérifier les yeux, le nez, la bouche, le menton, le front, la marge, la couleur et le visage principal sur les six combinaisons partition/source. Les 30 images proviennent exclusivement de train et validation. En cas de défaut, corriger la configuration et refaire le test. Le temps du test inclut le démarrage du traitement et ne garantit pas la durée de la passe complète.

Après vérification visuelle satisfaisante uniquement, figer puis exécuter depuis le même dossier et le même environnement.

```bash
python validate_faces.py --smoke --accept-visual
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cpu_run.py
python validate_faces.py
python summarize.py
```

Pour reprendre, relancer cpu_run.py puis les deux validations. Le lanceur CPU emploie six tâches et un seul modèle partagé avec un thread PyTorch par tâche. L’alternative python detect_faces.py utilise le périphérique automatique et exige aussi la signature gelée. Ne pas changer de périphérique en cours de production. Un seul processus à la fois. Les PNG validés sont réutilisés par signature, chemin, SHA-256 et dimensions. Une ligne interrompue est ignorée. Les erreurs techniques sont réessayées au prochain lancement. Consulter face_metadata.csv pour la liste exacte des sorties, sans parcourir les anciennes images de configurations précédentes. Les lignes sans visage conservent le label vidéo et ne constituent pas des prédictions.

Les coordonnées sont en pixels de la trame source. La matrice affine 2×3 applique une similitude sans réflexion. Le paramètre margin ajoute une marge de chaque côté du gabarit normalisé. La transformation RGB est effectuée en une seule interpolation bilinéaire vers 224×224 avec remplissage noir hors champ. Les lots regroupent uniquement des tailles identiques. La sélection privilégie la plus grande surface visible, puis la confiance et la position la plus à gauche.

Le rapport JSON compare les taux d’échec FAKE moins REAL en points de pourcentage et les taux propres aux sources. Comparer aussi Celeb-real à Celeb-synthesis pour limiter la confusion liée à YouTube-real. Les observations sont corrélées par vidéo et les écarts descriptifs ne permettent pas une conclusion causale.
