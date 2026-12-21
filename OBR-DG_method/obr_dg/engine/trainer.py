import math
import random
import re
import time
from copy import copy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import evaluate_ap, evaluate_dataset
from obr_dg.losses import aux_consistency_loss, detection_loss, pedestrian_loss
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
    if method == "obr_dg":
        return method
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


def learning_rate(step: int, batches: int, cfg) -> float:
    """Short optimizer warmup independent of the longer relation warmup."""
    total = batches * cfg.epochs
    warmup = min(2 * batches, total // 10)
    if step < warmup:
        return cfg.lr * (0.05 + 0.95 * (step + 1) / warmup)
    progress = (step - warmup) / max(1, total - warmup - 1)
    return cfg.lr * (0.05 + 0.475 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def initialize_pedestrian_head(model: torch.nn.Module) -> None:
    # Grid order is objectness, x/y offsets, normalized width/height and quality.
    head = model.head[-1] if isinstance(model.head, torch.nn.Sequential) else model.head
    torch.nn.init.normal_(head.weight, std=0.01)
    prior = head.bias.new_tensor([0.01, 0.5, 0.5, 0.05, 0.18, 0.5])
    head.bias.copy_(prior.logit())


def source_validation_loader(train_ds, cfg):
    """Hold out clean pairs from the source train split before shuffling or augmentation."""
    fraction = cfg.val_fraction
    if fraction == 0:
        return None
    if not 0 < fraction < 1 or cfg.val_interval < 1 or len(train_ds) < 2:
        raise ValueError("Source validation needs 0 < val_fraction < 1, val_interval >= 1 and at least two pairs")
    n_val = min(len(train_ds) - 1, max(1, round(len(train_ds) * fraction)))
    # Hold adjacent numbered frames together when the source contains sequences.
    groups = {}
    for i, (_, _, _, stem) in enumerate(train_ds.samples):
        match = re.search(r"(\d+)$", stem)
        key = (stem[:match.start()], int(match.group()) // 100) if match else (stem, None)
        groups.setdefault(key, []).append(i)
    rng = random.Random(cfg.seed)
    if len(groups) == 1:
        indices = set(rng.sample(range(len(train_ds)), n_val))
    else:
        chunks = list(groups.values())
        rng.shuffle(chunks)
        # Consider oversized groups last, preserving seeded order among ordinary groups.
        chunks.sort(key=lambda chunk: max(0, len(chunk) - n_val))
        indices = set()
        for chunk in chunks:
            after = len(indices) + len(chunk)
            if after >= len(train_ds):
                break
            if indices and abs(after - n_val) >= abs(len(indices) - n_val):
                continue
            indices.update(chunk)
            if len(indices) >= n_val:
                break
    val_ds = copy(train_ds)
    val_ds.augment = False
    val_ds.samples = [pair for i, pair in enumerate(train_ds.samples) if i in indices]
    train_ds.samples = [pair for i, pair in enumerate(train_ds.samples) if i not in indices]
    return DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers,
                      collate_fn=collate_fn, generator=torch.Generator().manual_seed(cfg.seed))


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
    val_loader = source_validation_loader(train_ds, cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.workers > 0,
    )

    detector = getattr(cfg, "detector", "icafusion")
    full = cfg.method == "obr_dg"
    criterion = pedestrian_loss if full else detection_loss
    student = make_model(cfg.method, mode, detector).to(device)
    if full:
        initialize_pedestrian_head(student)
    teacher = make_model(cfg.method, mode, detector).to(device)
    teacher.load_state_dict(student.state_dict())
    teacher.requires_grad_(False).eval()

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    start = time.time()
    next_progress = start + max(1, int(getattr(cfg, "progress_interval_sec", 30)))
    total_batches = len(train_loader)
    out_dir = Path(cfg.output_root) / cfg.table / f"{cfg.method}_{cfg.source_name}_seed{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.pt"
    best_score = -1.0
    selected_epoch = cfg.epochs
    progress_line(
        "TRAIN START "
        f"method={cfg.method} detector={detector} source={cfg.source_name} "
        f"targets={','.join(cfg.target_list)} seed={cfg.seed} epochs={cfg.epochs} "
        f"batch_size={cfg.batch_size} image_size={cfg.image_size} device={device} "
        f"train_samples={len(train_ds)} val_samples={len(val_loader.dataset) if val_loader is not None else 0} "
        f"batches_per_epoch={total_batches}"
    )

    for epoch in range(cfg.epochs):
        epoch_start = time.time()
        student.train()
        consistency_weight = rel_weight(epoch, cfg)
        sums: Dict[str, float] = {}
        count = 0
        last_logs: Dict[str, float] = {}
        for batch_index, batch in enumerate(train_loader, start=1):
            step = epoch * total_batches + batch_index - 1
            if full:
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, total_batches, cfg)
            optimizer.zero_grad(set_to_none=True)
            rgb = batch["rgb"].to(device)
            tir = batch["tir"].to(device)
            labels = batch["labels"]
            pred_s, feat_s = student(rgb, tir)
            det_loss, logs = criterion(pred_s, labels)
            aux = pred_s.new_zeros(())
            aux_weight = 0.0
            logs.update({"loss_aux": 0.0, "rel_var": 0.0})

            if cfg.method in AUGMIX_METHODS:
                pred_clean, _ = student(batch["clean_rgb"].to(device), batch["clean_tir"].to(device))
                pred_augmix2, _ = student(batch["augmix_rgb2"].to(device), batch["augmix_tir2"].to(device))
                aux = augmix_jsd_loss(pred_clean, pred_s, pred_augmix2)
                aux_weight = cfg.augmix_jsd_weight
                logs["loss_aux"] = float(aux.detach())
            elif consistency_weight > 0 and cfg.method in RELATION_METHODS | CONSISTENCY_METHODS:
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
                        bg_expand=cfg.bg_expand,
                    )
                    logs.update(rel_logs)
                    logs["loss_aux"] = rel_logs["loss_rel"]
                else:
                    aux = aux_consistency_loss(cfg.method, pred_s, pred_t, feat_s, feat_t)
                    logs["loss_aux"] = float(aux.detach())
                aux_weight = consistency_weight

            loss = det_loss + aux_weight * aux
            loss.backward()
            if full:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            if cfg.method in RELATION_METHODS | CONSISTENCY_METHODS:
                # Do not let random initialization dominate the first updates.
                decay = 0.0 if cfg.method == "obr_dg_no_ema" else min(cfg.ema_decay, step / (step + 1))
                update_ema(teacher, student, decay)

            logs["lr"] = optimizer.param_groups[0]["lr"]
            logs["aux_weight"] = aux_weight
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
        # Always include the last epoch, even for runs shorter than the warmup.
        if val_loader is not None and (
            epoch + 1 == cfg.epochs or (epoch >= cfg.warmup_epochs and (epoch + 1) % cfg.val_interval == 0)
        ):
            scores = evaluate_ap(student, val_loader, device, (0.5, 0.75))
            row.update(val_AP50=scores["AP50"], val_AP75=scores["AP75"])
            score = (scores["AP50"] + scores["AP75"]) / 2
            if score >= best_score:
                best_score = score
                selected_epoch = epoch + 1
                torch.save({"model": student.state_dict(), "cfg": asdict(cfg), "history": history,
                            "selected_epoch": selected_epoch}, checkpoint)
                progress_line(f"SOURCE VALIDATION selected_epoch={selected_epoch} score={score:.4f}")
        progress_line(f"EPOCH DONE epoch={epoch + 1}/{cfg.epochs} epoch_sec={time.time() - epoch_start:.1f} metrics={row}")

    del train_loader, teacher, optimizer
    if val_loader is not None:
        student.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
    else:
        torch.save({"model": student.state_dict(), "cfg": asdict(cfg), "history": history,
                    "selected_epoch": selected_epoch}, checkpoint)
    write_json(history, out_dir / "history.json")

    metrics: Dict[str, object] = {
        "method": cfg.method,
        "detector": detector,
        "epochs": cfg.epochs,
        "selected_epoch": selected_epoch,
        "val_fraction": cfg.val_fraction,
        "val_samples": len(val_loader.dataset) if val_loader is not None else 0,
        "train_samples": len(train_ds),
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
