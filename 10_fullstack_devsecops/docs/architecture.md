# Architecture

Le navigateur lit la vidéo sélectionnée via une URL blob locale, révoquée au changement de fichier. Un clic explicite envoie les octets MP4 à la même origine. Aucun service tiers ni stockage navigateur de la vidéo. L’interface emploie React 19 et le client partagé logic.cjs. Le bundle de production inclut les licences MIT.

En mode WSL, FastAPI sert trois fichiers frontend sur une liste fixe. En mode Compose, Nginx sert ces fichiers et relaie les routes de contrôle et d’analyse vers FastAPI. L’API n’a pas de port publié. Les identifiants de tâches sont des capacités aléatoires de 256 bits. Une seule instance conserve la file et les résultats en RAM. Un redémarrage perd les travaux en cours et les résultats.

Le serveur réserve une place avant le premier octet. Trois travaux au maximum peuvent être en réception, en attente ou en analyse. Un seul accède à la fois au contrôle ffprobe et au processus d’inférence. Un timeout détruit le processus enfant. Un nouveau processus par vidéo limite la durée de vie de l’état des décodeurs et de la VRAM au prix d’un surcoût de chargement. Le modèle ne reste pas résident entre deux requêtes.

Le worker vérifie l’empreinte du verrou de phase 9, les sources et configurations gelées et le checkpoint avant chargement. Il appelle Predictor sur le chemin interne. Le pipeline échantillonne au plus vingt images, choisit au plus un visage principal par image avec MTCNN, aligne, normalise et moyenne les scores de classe 0. À partir de cinq portraits, un score supérieur ou égal à 0,6591892287135124 produit FAKE. En dessous de cinq portraits, aucune classe n’est affectée. Le moteur ne suit pas l’identité dans le temps.

Les métriques Prometheus et le tableau Grafana séparent attente et traitement global du temps d’inférence depuis la vidéo brute. Le compteur HTTP exclut les sondes et le scraping. Le processus et ses descendants sont observés par psutil. La RSS est une somme instantanée susceptible de compter des pages partagées plusieurs fois. Le CPU peut dépasser 100 % sur plusieurs cœurs. Les graphiques p95 sont des estimations par histogramme. Le volume Prometheus est configuré pour 48 h.
