import torch
import torchmetrics.functional as MF
#from tools.metrics import compute_ap_torch, compute_pixel_auc_torch, compute_image_auc_torch, compute_pro_torch

def compute_image_auc_torch(gts, preds):
    return MF.auroc(preds, gts, task='binary').item()

def metrics_fast(test_scores, test_segs, test_gts, test_anomaly_label):
    from adeval import EvalAccumulator, EvalAccumulatorCuda

    # Determine score bounds for image- and pixel-level accumulation.
    score_min, score_max = torch.min(test_scores).item(), torch.max(test_scores).item()

    anomap_min, anomap_max = torch.min(test_segs).item(), torch.max(test_segs).item()
    if score_max == score_min:
        score_max = score_min + 0.000001
    if anomap_max == anomap_min:
        anomap_max = anomap_min + 0.000001

    accumulator_class = EvalAccumulatorCuda if test_scores.is_cuda else EvalAccumulator
    accum = accumulator_class(score_min, score_max, anomap_min, anomap_max)
    accum.add_anomap_batch(test_segs, test_gts * 255)
    accum.add_image(test_scores, test_anomaly_label.to(test_scores.device))

    metrics = accum.summary()
    pixel_ap = metrics['p_aupr']
    pixel_pro = metrics['p_aupro']
    pixel_auc = metrics['p_auroc']
    image_auc = compute_image_auc_torch(test_anomaly_label.to(test_scores.device), test_scores)
    return pixel_ap, pixel_pro, pixel_auc, image_auc
