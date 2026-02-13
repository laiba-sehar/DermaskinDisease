# app/ensemble_utils.py
def combine_predictions(eff_label, eff_conf, clip_scores, labels_map, threshold_clip=0.35):
    # clip_scores: dict of phrase -> score
    # labels_map: map between model class names and clip text labels
    clip_for_eff = clip_scores[ labels_map[eff_label] ]
    # simple rule: if clip_for_eff > threshold -> trust, else lower confidence
    combined_conf = eff_conf
    if clip_for_eff < threshold_clip:
        combined_conf *= 0.6  # downweight if CLIP disagrees
    else:
        combined_conf = (combined_conf + clip_for_eff) / 2.0
    return combined_conf, clip_for_eff
