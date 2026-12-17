# EfficientNet-B0

Status — complete

Primary threshold from Phase 7: 0.6591892287135124

| Unfrozen feature groups | Total | Frozen | Trainable |
|---|---|---|---|
|0|4010110|4007548|2562|
|2|4010110|2878156|1131954|
|3|4010110|851808|3158302|
|4|4010110|308660|3701450|

| Validation measure | CNN | EfficientNet-B0 |
|---|---|---|
|threshold|0.6591892287135124|0.6591892287135124|
|parameters|389410|4010110|
|training_seconds|2391.3489585450006|3303.1733218659956|
|peak_allocated_mib|386.4169921875|398.53173828125|
|peak_reserved_mib|566.0|578.0|
|checkpoint_bytes|2020578|16835558|
|ms_per_image|0.587391980489095|1.056541887919108|
|frame_loss|0.3428203273309751|0.22095069656426905|
|frame_accuracy|0.8318807339449541|0.9293577981651376|
|frame_balanced_accuracy|0.8447118564005669|0.9375436939064714|
|frame_precision|0.932189868368568|0.9796447076239823|
|frame_recall|0.8058620689655173|0.9127586206896552|
|frame_f1|0.8644349916774552|0.9450196358443413|
|frame_roc_auc|0.928985238545111|0.9835244449692961|
|frame_tp|2337|2647|
|frame_fn|563|253|
|frame_fp|170|55|
|frame_tn|1290|1405|
|video_loss|0.2712426409956812|0.11083108400058798|
|video_accuracy|0.8853211009174312|0.9541284403669725|
|video_balanced_accuracy|0.9035899858290033|0.9621162021728862|
|video_precision|0.9761904761904762|0.9927007299270073|
|video_recall|0.8482758620689655|0.9379310344827586|
|video_f1|0.9077490774907749|0.9645390070921985|
|video_roc_auc|0.9548417572035901|0.9939537080774682|
|video_tp|123|136|
|video_fn|22|9|
|video_fp|3|1|
|video_tn|70|72|

Best epoch 20 in stage B.
Secondary validation-only threshold 0.30511687536491083. Its metrics are separate in training_statistics.json.
![Curves](training_curves.png)
![ROC](validation_roc_curve.png)
![Confusion](validation_confusion_matrix.png)

FAKE = 0 is positive. Each video score averages its frame probabilities. Model selection uses validation video AUC. No official test evaluation.
Execution details and limitations are in README.md.
