"""Write a mode-specific report from measured results."""
from pathlib import Path


def report(stats: dict, history: list, path: Path) -> None:
    smoke = stats["mode"]=="smoke"
    m = stats["metrics"]
    cfg = stats["config"]
    title = "Essai technique limité" if smoke else "Entraînement CUDA"
    lines = [f"# Phase 7 — {title}", ""]
    if smoke:
        lines += ["**Résultats provisoires sur un petit échantillon.** Les poids et graphiques actuels "
                  "servent à vérifier le pipeline. Aucune performance du modèle complet ne peut en être déduite.", ""]
    lines += [f"Modèle initialisé aléatoirement, {stats['trainable']:,} paramètres entraînables. "
              "Quatre convolutions 3×3 sans biais, 32/64/128/256 canaux, BatchNorm, ReLU, "
              "MaxPool 2×2, moyenne spatiale globale, dropout 0,3 et deux logits.",
              "",f"Périphérique {stats['gpu'] or 'CPU'}, AMP {cfg['amp']}, lots de {cfg['batch_size']}, "
              f"{cfg['num_workers']} workers. AdamW, LR initial {cfg['lr']}, décroissance {cfg['weight_decay']}. "
              f"Perte pondérée activée = {cfg['weighted_loss']}. Graine {cfg['seed']}.",
              "",f"Entraînement sur {stats['frames']['train']} images de {stats['videos']['train']} vidéos. "
              f"Validation sur {stats['frames']['validation']} images de {stats['videos']['validation']} vidéos. "
              "Aucune évaluation du test officiel.",
              "",f"{len(history)} époque(s). Meilleure époque {stats['best_epoch']} selon l’AUC vidéo de validation. "
              f"Seuil FAKE retenu sur validation {stats['threshold']:.6f}.",
              "", "| Mesure de validation | Image | Vidéo |","|---|---:|---:|"]
    for k in ("loss","accuracy","balanced_accuracy","precision","recall","f1","roc_auc","tp","fn","fp","tn"):
        lines.append(f"| {k} | {m['frame_'+k]:.5g} | {m['video_'+k]:.5g} |")
    lines += ["","La classe positive est FAKE (0). Moyenne des probabilités de classe 0 par vidéo. "
              "Seuil maximisant la balanced accuracy vidéo appliqué aux deux niveaux. "
              "La sélection de ce seuil sur les mêmes observations rend les mesures de validation optimistes.",
              "",f"Durée cumulée des époques {sum(h['seconds'] for h in history):.2f} s. "
              f"Pic RSS du processus principal {history[-1]['main_peak_rss_mib']:.1f} Mio (hors workers)."]
    if stats["gpu"]:
        lines.append(f"Pics CUDA par époque, maxima alloué {max(h['allocated_peak_mib'] for h in history):.1f} Mio "
                     f"et réservé {max(h['reserved_peak_mib'] for h in history):.1f} Mio.")
    else:
        lines.append("VRAM non mesurée sur CPU. Le contrôle CUDA reste à effectuer dans le terminal WSL.")
    lines += ["","![Historique](training_curves.png)","![ROC](validation_roc_curve.png)",
              "![Confusion](validation_confusion_matrix.png)"]
    path.write_text("\n".join(lines)+"\n")
