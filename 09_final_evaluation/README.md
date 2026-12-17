# Phase 9 — Évaluation finale

Le test officiel a été réservé à un passage avec protocole gelé. Les scores sont déjà enregistrés. Pour relire les résultats, utiliser final_evaluation_report.md et error_analysis.md. Pour régénérer les figures sans réévaluer le test, depuis la racine du projet dans WSL :

```bash
source ~/.venvs/deepfake-mtcnn/bin/activate
cd 09_final_evaluation
export PYTHONDONTWRITEBYTECODE=1
python -m unittest -v test_evaluation
python figures.py
```

Pour analyser une vidéo locale de confiance, lancer :

```bash
python inference.py ../data/raw/Celeb-DF/Celeb-real/id0_0004.mp4
```

Ajouter --device cuda dans un terminal où torch.cuda.is_available() vaut vrai. En Python, importer Predictor depuis inference.py et réutiliser une instance par processus. Le résultat contient status, label, score et usable. Ne prendre aucune décision si status diffère de ok. Le score est un indicateur du modèle sans garantie probabiliste. Les erreurs techniques de modèle ou de décodage doivent être traitées comme des erreurs par l’appelant.

## Reproductibilité

Les commandes de la passe initiale sont documentées ici à des fins d’audit. Une nouvelle exécution remplace les mesures correspondantes. Ne pas réutiliser ce jeu pour ajuster les modèles.

```bash
python evaluate_test.py freeze
python -m unittest -v test_evaluation
python evaluate_test.py smoke
python evaluate_test.py evaluate
python figures.py
```

freeze vérifie les états de poids embarqués dans les checkpoints de reprise locaux, les seuils, les empreintes d’entrées historiques et les prédictions de validation. Charger exclusivement les archives d’entraînement locales de confiance. Le verrou initial refuse une configuration ou des fichiers différents. La phase smoke mesure les deux modèles sur validation et vérifie le pipeline vidéo candidat. evaluate vérifie le verrou, la trace du smoke test et les empreintes des PNG avant calcul. scores.json conserve les sorties brutes. test_predictions.csv contient une ligne par modèle et image avec score vidéo répété. Les métriques vidéo utilisent une seule voix par vidéo. Les résultats secondaires partagent les mêmes scores. La colonne label vaut 0 pour FAKE et 1 pour REAL.

Les empreintes SHA-256 du verrou permettent de détecter une modification ultérieure. Il ne s’agit pas de signatures de provenance tierces. Le moteur dépend des sources et poids des phases antérieures. Les portraits d’erreurs restent des données sensibles à conserver en local.
Vérification indépendante facultative avec scikit-learn et intervalles appariés depuis ce dossier : `~/.venvs/deepfake/bin/python -B crosscheck.py`.
