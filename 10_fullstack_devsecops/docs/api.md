# Contrat HTTP

Origine locale par défaut : http://127.0.0.1:8080. L’API utilise le corps binaire brut pour éviter la matérialisation multipart et ignore les noms côté client.

| Méthode | Route | Réponse |
|---|---|---|
| GET | /health | 200 si le serveur répond |
| GET | /ready | 200 après initialisation et contrôle du modèle, seuil, device, max_bytes et max_seconds |
| POST | /api/jobs | 202 et objet avec id opaque |
| GET | /api/jobs/{id} | queued, validating, analyzing, done ou failed |
| GET | /metrics | texte Prometheus, accès réseau interne en mode Docker |

```bash
curl -fsS -H 'Content-Type: video/mp4' -H 'X-Analysis: local' \
  --data-binary @/chemin/autorise/video.mp4 http://127.0.0.1:8080/api/jobs
curl -fsS http://127.0.0.1:8080/api/jobs/IDENTIFIANT
```

La longueur est obligatoire. Maximum par défaut 100 000 000 octets, 60 secondes. MP4 avec signature ftyp, une piste vidéo H.264 ou MPEG-4, 7 200 images maximum et six milliards de pixels cumulés décodables. La lecture effective par le moteur complète les contrôles du conteneur. La compatibilité de prévisualisation varie selon le navigateur.

Progression par jalons 10, 20, 45 puis 100. Les jalons n’estiment pas le temps restant. Le champ seconds mesure le délai après réception, file incluse. result contient frames (positions échantillonnées), usable (portraits retenus), duration et inference_seconds en secondes, status, score et label. Le score n’est pas une preuve. Les statuts ok et insufficient_evidence correspondent respectivement à une décision et à une abstention explicite avec score et label nuls.

Les refus immédiats utilisent un objet JSON error. Origine incorrecte 403, type 415, taille 413, expiration d’envoi 408, file pleine 429 et disponibilité 503. Une tâche acceptée peut échouer ensuite avec status failed et un code tel que duration, codec, resolution_or_frames, video_stream, unreadable, timeout ou processing. Un identifiant inconnu ou expiré donne 404. Aucun chemin de fichier, image de visage, contenu binaire ou erreur système n’est fourni dans le résultat. Un résultat est accessible 15 minutes après traitement. Garder son identifiant privé.
