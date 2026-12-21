import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import evaluate_dataset
from obr_dg.losses import aux_consistency_loss, detection_loss
from obr_dg.methods import augmix_jsd_loss, relation_loss, update_ema
from obr_dg.models import make_model
from obr_dg.utils.io import write_json
from obr_dg.utils.seed import set_seed


RELATION_METHODS = {
    "obr_dg", "object_relation", "obr_dg_no_ema", "obr_dg_no_object", "obr_dg_no_background",
    "relation_rgb_t_object", "relation_rgb_t_f_object", "relation_object_background",
}
CONSISTENCY_METHODS = {"prediction_consistency", "feature_l1", "direct_rgbt", "full_gram"}
AUGMIX_METHODS = {"augmix"}


def method_for_dataset(method: str) -> str:
    mcpda_variants = {"mcpda", "mcpda_rgb_only", "mcpda_thermal_only", "mcpda_shared"}
    if method in mcpda_variants | RELATION_METHODS | CONSISTENCY_METHODS | AUGMIX_METHODS:
        if method == "augmix":
            return "augmix"
        if method in mcpda_variants:
            return method
        return "mcpda"
    return method


def rel_weight(epoch: int, cfg) -> float:
    if epoch < cfg.warmup_epochs:
        return 0.0
    if epoch < cfg.warmup_epochs + cfg.ramp_epochs:
        return cfg.lambda_rel * (epoch - cfg.warmup_epochs + 1) / max(1, cfg.ramp_epochs)
    return cfg.lambda_rel


def resolve_mode(method: str) -> str:
    if method == "rgb_only":
        return "rgb"
    if method == "thermal_only":
        return "thermal"
    return "rgbt"


def progress_line(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def train_one(cfg) -> Dict[str, object]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    mode = resolve_mode(cfg.method)
    train_ds = RGBTDetectionDataset(
        cfg.dataset_root,
        cfg.source_name,
        "train",
        cfg.image_size,
        cfg.max_train_samples,
        mode,
        True,
        method_for_dataset(cfg.method),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    detector = getattr(cfg, "detector", "icafusion")
    student = make_model(cfg.method, mode, detector).to(device)
    teacher = make_model(cfg.method, mode, detector).to(device)
    teacher.load_state_dict(student.state_dict())
    for param in teacher.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    start = time.time()
    next_progress = start + max(1, int(getattr(cfg, "progress_interval_sec", 30)))
    total_batches = len(train_loader)
    progress_line(
        "TRAIN START "
        f"method={cfg.method} detector={detector} source={cfg.source_name} "
        f"targets={','.join(cfg.target_list)} seed={cfg.seed} epochs={cfg.epochs} "
        f"batch_size={cfg.batch_size} image_size={cfg.image_size} device={device} "
        f"train_samples={len(train_ds)} batches_per_epoch={total_batches}"
    )

    for epoch in range(cfg.epochs):
        epoch_start = time.time()
        student.train()
        sums: Dict[str, float] = {}
        count = 0
        last_logs: Dict[str, float] = {}
        for batch_index, batch in enumerate(train_loader, start=1):
            rgb = batch["rgb"].to(device)
            tir = batch["tir"].to(device)
            labels = batch["labels"]
            pred_s, feat_s = student(rgb, tir)
            det_loss, logs = detection_loss(pred_s, labels)
            aux = pred_s.sum() * 0.0
            aux_weight = 0.0
            logs.update({"loss_aux": 0.0, "rel_var": 0.0})

            if cfg.method in AUGMIX_METHODS:
                pred_clean, _ = student(batch["clean_rgb"].to(device), batch["clean_tir"].to(device))
                pred_augmix2, _ = student(batch["augmix_rgb2"].to(device), batch["augmix_tir2"].to(device))
                aux = augmix_jsd_loss(pred_clean, pred_s, pred_augmix2)
                aux_weight = cfg.augmix_jsd_weight
                logs["loss_aux"] = float(aux.detach())
            elif cfg.method in RELATION_METHODS | CONSISTENCY_METHODS:
                with torch.no_grad():
                    pred_t, feat_t = teacher(batch["clean_rgb"].to(device), batch["clean_tir"].to(device))
                if cfg.method in RELATION_METHODS:
                    graph_design = {
                        "object_relation": "rgb_t_f_object",
                        "relation_rgb_t_object": "rgb_t_object",
                        "relation_rgb_t_f_object": "rgb_t_f_object",
                        "relation_object_background": "object_background",
                    }.get(cfg.method, cfg.relation_graph)
                    use_background = (
                        graph_design in {"object_background", "full"}
                        and cfg.method != "obr_dg_no_background"
                    )
                    aux, rel_logs = relation_loss(
                        feat_s,
                        feat_t,
                        labels,
                        cfg.bg_eta,
                        use_object=cfg.method != "obr_dg_no_object",
                        use_background=use_background,
                        graph_design=graph_design,
                    )
                    logs.update(rel_logs)
                else:
                    aux = aux_consistency_loss(cfg.method, pred_s, pred_t, feat_s, feat_t)
                    logs["loss_aux"] = float(aux.detach())
                aux_weight = rel_weight(epoch, cfg)

            loss = det_loss + aux_weight * aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema_decay = 0.0 if cfg.method == "obr_dg_no_ema" else cfg.ema_decay
            update_ema(teacher, student, ema_decay)

            logs["loss_total"] = float(loss.detach())
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            count += 1
            last_logs = {k: float(v) for k, v in logs.items()}
            now = time.time()
            if now >= next_progress:
                avg_loss = sums.get("loss_total", 0.0) / max(1, count)
                progress_line(
                    "TRAIN PROGRESS "
                    f"epoch={epoch + 1}/{cfg.epochs} batch={batch_index}/{total_batches} "
                    f"avg_loss={avg_loss:.6f} current_loss={last_logs.get('loss_total', 0.0):.6f} "
                    f"elapsed_sec={now - start:.1f} epoch_sec={now - epoch_start:.1f}"
                )
                next_progress = now + max(1, int(getattr(cfg, "progress_interval_sec", 30)))

        row = {k: v / max(1, count) for k, v in sums.items()}
        history.append(row)
        progress_line(f"EPOCH DONE epoch={epoch + 1}/{cfg.epochs} epoch_sec={time.time() - epoch_start:.1f} metrics={row}")

    out_dir = Path(cfg.output_root) / cfg.table / f"{cfg.method}_{cfg.source_name}_seed{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.pt"
    torch.save({"model": student.state_dict(), "cfg": asdict(cfg), "history": history}, checkpoint)

    metrics: Dict[str, object] = {
        "method": cfg.method,
        "detector": detector,
        "epochs": cfg.epochs,
        "bg_eta": cfg.bg_eta,
        "relation_graph": cfg.relation_graph,
        "source": cfg.source_name,
        "seed": cfg.seed,
        "train_seconds": time.time() - start,
        "checkpoint": str(checkpoint),
    }
    progress_line(f"EVAL START dataset={cfg.source_name} split=test")
    source_metrics = evaluate_dataset(student, cfg, cfg.source_name, "test", device, mode)
    progress_line(f"EVAL DONE dataset={cfg.source_name} metrics={source_metrics}")
    metrics.update({f"source_{k}": v for k, v in source_metrics.items()})
    target_ap50 = []
    for target in cfg.target_list:
        progress_line(f"EVAL START dataset={target} split=test")
        target_metrics = evaluate_dataset(student, cfg, target, "test", device, mode)
        progress_line(f"EVAL DONE dataset={target} metrics={target_metrics}")
        metrics.update({f"{target}_{k}": v for k, v in target_metrics.items()})
        target_ap50.append(target_metrics.get("AP50", 0.0))
    if target_ap50:
        metrics["Target Avg"] = float(np.mean(target_ap50))
        metrics["Target Worst"] = float(np.min(target_ap50))
    write_json(metrics, out_dir / "metrics.json")
    progress_line(f"TRAIN DONE checkpoint={checkpoint} metrics_json={out_dir / 'metrics.json'}")
    return metrics
