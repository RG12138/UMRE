import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score
from datetime import datetime
from pathlib import Path
import os
import logging
from loss import AdaptiveMSELoss


def train_model(
    model, criterion, optimizer, train_loader, val_loader, test_loader, writer, args
):
    best_auc = 0.0
    best_ndcg = 0.0
    best_hr = 0.0
    best_epoch = 0
    patience_counter = 0
    min_loss = 100000

    model = model.to(args.device)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_u_loss = 0.0

        logging.info(f"\n=== Epoch [{epoch+1}/{args.epochs}] ===")
        progress_bar = tqdm(
            enumerate(train_loader), total=len(train_loader), desc="Training"
        )

        for i, batch in progress_bar:
            # move data to device
            # labels = batch["label"].to(args.device)
            inputs = {
                k: v.to(args.device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }

            # forward
            outputs, pxtr_weight, u_loss = model(inputs)
            loss = criterion(outputs, inputs, writer) + u_loss

            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_u_loss += u_loss
            if i % args.log_interval == 0:
                progress_bar.set_postfix(loss=loss.item())

        if isinstance(criterion, AdaptiveMSELoss):
            criterion.global_step += 1
            criterion.finalize_epoch(writer=writer)

        avg_loss = total_loss / len(train_loader)
        avg_u_loss = total_u_loss / len(train_loader)
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("U_Loss/train", avg_u_loss, epoch)
        logging.info(
            f"[Epoch {epoch+1}] Training Loss: {avg_loss:.4f} UMNN Loss: {avg_u_loss:.4f}"
        )

        # ===== Validation =====
        val_metrics = validate(model, val_loader, criterion, args, topk=[3, 5, 10])
        val_click_auc = val_metrics["per_task"]["auc"][0]
        val_click_hr = (
            val_metrics["per_task"]["hr"]["hr@3"][0]
            + val_metrics["per_task"]["hr"]["hr@5"][0]
        )
        val_click_ndcg = val_metrics["per_task"]["ndcg"]["ndcg@3"][0]
        writer.add_scalar("val_click_auc/val", val_click_auc, epoch)
        writer.add_scalar(
            "val_click_hr_3/val", val_metrics["per_task"]["hr"]["hr@3"][0], epoch
        )
        writer.add_scalar(
            "val_click_hr_5/val", val_metrics["per_task"]["hr"]["hr@5"][0], epoch
        )
        writer.add_scalar(
            "val_click_hr_10/val", val_metrics["per_task"]["hr"]["hr@10"][0], epoch
        )
        writer.add_scalar(
            "val_click_ndcg_3/val", val_metrics["per_task"]["ndcg"]["ndcg@3"][0], epoch
        )
        writer.add_scalar(
            "val_click_ndcg_5/val", val_metrics["per_task"]["ndcg"]["ndcg@5"][0], epoch
        )
        writer.add_scalar(
            "val_click_ndcg_10/val",
            val_metrics["per_task"]["ndcg"]["ndcg@10"][0],
            epoch,
        )

        # ===== Save best model =====
        if val_click_ndcg > best_ndcg:
            best_ndcg = val_click_ndcg
            best_epoch = epoch
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
            logging.info(f"✅ Best model updated and saved at epoch {epoch+1}.")
            patience_counter = 0
        else:
            patience_counter += 1
            logging.info(
                f"⚠️ No improvement. Patience: {patience_counter}/{args.patience}"
            )

        # ===== Early stopping =====
        if patience_counter >= args.patience:
            logging.info("⏹️ Early stopping triggered.")
            break

    # ===== Load best model and test =====
    logging.info(
        f"🏁 Training complete. Loading best model from epoch {best_epoch+1}..."
    )
    model.load_state_dict(torch.load(args.model_path))
    model.eval()

    evaluate(model, test_loader, criterion, args, topk=[3, 5, 10])


def validate(model, val_loader, criterion, args, topk=[3, 5, 10]):
    model.eval()
    total_loss = 0

    labels = ["click", "like", "follow", "comment", "forward", "long_view"]
    num_tasks = len(labels)

    auc_by_task = [[] for _ in range(num_tasks)]
    hr_by_task = [{k: [] for k in topk} for _ in range(num_tasks)]
    ndcg_by_task = [{k: [] for k in topk} for _ in range(num_tasks)]

    auc_avg_list = []
    hr_avg_list = {k: [] for k in topk}
    ndcg_avg_list = {k: [] for k in topk}

    with torch.no_grad():
        progress_bar = tqdm(
            enumerate(val_loader), total=len(val_loader), desc="validate"
        )

        for _, batch in progress_bar:
            inputs = {
                k: v.to(args.device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            outputs, pxtr_weight = model(inputs)
            # loss = criterion(outputs, inputs)
            # total_loss += loss.item()
            metrics = compute_metrics(outputs, inputs, topk)

            for task_idx in range(num_tasks):
                auc_by_task[task_idx].append(metrics["auc"][task_idx])
                for k in topk:
                    hr_by_task[task_idx][k].append(metrics["hr"][k][task_idx])
                    ndcg_by_task[task_idx][k].append(metrics["ndcg"][k][task_idx])

            auc_avg_list.append(metrics["auc_avg"])
            for k in topk:
                hr_avg_list[k].append(metrics["hr_avg"][k])
                ndcg_avg_list[k].append(metrics["ndcg_avg"][k])

    # avg_loss = total_loss / len(val_loader)
    final_auc = sum(auc_avg_list) / len(auc_avg_list)
    final_hr = {k: sum(hr_avg_list[k]) / len(hr_avg_list[k]) for k in topk}
    final_ndcg = {k: sum(ndcg_avg_list[k]) / len(ndcg_avg_list[k]) for k in topk}

    # logging.info(f"Validation Loss: {avg_loss:.4f}")
    # logging.info(f"Overall AUC: {final_auc:.4f}")
    # for k in topk:
    #     logging.info(f"HR@{k}: {final_hr[k]:.4f}, NDCG@{k}: {final_ndcg[k]:.4f}")
    overall_str = f"Overall AUC: {final_auc:.4f}"
    overall_str += " | " + " | ".join(
        [f"HR@{k}: {final_hr[k]:.4f}, NDCG@{k}: {final_ndcg[k]:.4f}" for k in topk]
    )
    logging.info(overall_str)

    logging.info("Per-Task Averages:")
    for idx, label in enumerate(labels):
        task_auc = sum(auc_by_task[idx]) / len(auc_by_task[idx])
        """
        logging.info(f"{label:<10} | AUC: {task_auc:.4f}")
        for k in topk:
            task_hr = sum(hr_by_task[idx][k]) / len(hr_by_task[idx][k])
            task_ndcg = sum(ndcg_by_task[idx][k]) / len(ndcg_by_task[idx][k])
            logging.info(f"{' ' * 11} HR@{k}: {task_hr:.4f} | NDCG@{k}: {task_ndcg:.4f}")
        """
        metrics_str = f"{label:<10} | AUC: {task_auc:.4f}"
        metrics_str += " | " + " | ".join(
            [
                f"HR@{k}: {sum(hr_by_task[idx][k]) / len(hr_by_task[idx][k]):.4f}, "
                f"NDCG@{k}: {sum(ndcg_by_task[idx][k]) / len(ndcg_by_task[idx][k]):.4f}"
                for k in topk
            ]
        )
        logging.info(metrics_str)

    return {
        # "loss": avg_loss,
        "auc": final_auc,
        "hr": {f"hr@{k}": final_hr[k] for k in topk},
        "ndcg": {f"ndcg@{k}": final_ndcg[k] for k in topk},
        "per_task": {
            "labels": labels,
            "auc": [sum(lst) / len(lst) for lst in auc_by_task],
            "hr": {
                f"hr@{k}": [sum(lst[k]) / len(lst[k]) for lst in hr_by_task]
                for k in topk
            },
            "ndcg": {
                f"ndcg@{k}": [sum(lst[k]) / len(lst[k]) for lst in ndcg_by_task]
                for k in topk
            },
        },
    }


def evaluate(model, test_loader, criterion, args, topk=[3, 5, 10]):
    model.eval()
    total_loss = 0

    labels = ["click", "like", "follow", "comment", "forward", "long_view"]
    num_tasks = len(labels)

    auc_by_task = [[] for _ in range(num_tasks)]
    hr_by_task = [{k: [] for k in topk} for _ in range(num_tasks)]
    ndcg_by_task = [{k: [] for k in topk} for _ in range(num_tasks)]

    auc_avg_list = []
    hr_avg_list = {k: [] for k in topk}
    ndcg_avg_list = {k: [] for k in topk}

    with torch.no_grad():
        progress_bar = tqdm(
            enumerate(test_loader), total=len(test_loader), desc="evaluate"
        )

        for _, batch in progress_bar:
            inputs = {
                k: v.to(args.device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            outputs, pxtr_weight = model(inputs)
            # loss = criterion(outputs, inputs)
            # total_loss += loss.item()

            # import pdb
            # pdb.set_trace()

            metrics = compute_metrics(outputs, inputs, topk=topk)

            for task_idx in range(num_tasks):
                auc_by_task[task_idx].append(metrics["auc"][task_idx])
                for k in topk:
                    hr_by_task[task_idx][k].append(metrics["hr"][k][task_idx])
                    ndcg_by_task[task_idx][k].append(metrics["ndcg"][k][task_idx])

            auc_avg_list.append(metrics["auc_avg"])
            for k in topk:
                hr_avg_list[k].append(metrics["hr_avg"][k])
                ndcg_avg_list[k].append(metrics["ndcg_avg"][k])

    # avg_loss = total_loss / len(test_loader)
    final_auc = sum(auc_avg_list) / len(auc_avg_list)
    final_hr = {k: sum(hr_avg_list[k]) / len(hr_avg_list[k]) for k in topk}
    final_ndcg = {k: sum(ndcg_avg_list[k]) / len(ndcg_avg_list[k]) for k in topk}

    # logging.info(f"✅ Test evaluate Loss: {avg_loss:.4f}")
    # logging.info(f"✅ Test AUC: {final_auc:.4f}")
    # for k in topk:
    #     logging.info(f"✅ HR@{k}: {final_hr[k]:.4f}, NDCG@{k}: {final_ndcg[k]:.4f}")
    # logging.info(f"✅ Test evaluate Loss: {avg_loss:.4f}")
    # logging.info(f"Overall AUC: {final_auc:.4f}")
    # for k in topk:
    #     logging.info(f"HR@{k}: {final_hr[k]:.4f}, NDCG@{k}: {final_ndcg[k]:.4f}")
    overall_str = f"✅ Test Overall AUC: {final_auc:.4f}"
    overall_str += " | " + " | ".join(
        [f"HR@{k}: {final_hr[k]:.4f}, NDCG@{k}: {final_ndcg[k]:.4f}" for k in topk]
    )
    logging.info(overall_str)

    logging.info("Per-Task Averages:")
    for idx, label in enumerate(labels):
        task_auc = sum(auc_by_task[idx]) / len(auc_by_task[idx])
        # logging.info(f"✅ Test {label:<10} | AUC: {task_auc:.4f}")
        # for k in topk:
        #     task_hr = sum(hr_by_task[idx][k]) / len(hr_by_task[idx][k])
        #     task_ndcg = sum(ndcg_by_task[idx][k]) / len(ndcg_by_task[idx][k])
        #     logging.info(f"{' ' * 16} HR@{k}: {task_hr:.4f} | NDCG@{k}: {task_ndcg:.4f}")
        metrics_str = f"✅ Test {label:<10} | AUC: {task_auc:.4f}"
        metrics_str += " | " + " | ".join(
            [
                f"HR@{k}: {sum(hr_by_task[idx][k]) / len(hr_by_task[idx][k]):.4f}, "
                f"NDCG@{k}: {sum(ndcg_by_task[idx][k]) / len(ndcg_by_task[idx][k]):.4f}"
                for k in topk
            ]
        )
        logging.info(metrics_str)


def compute_metrics(enscore, data, topk=[3, 5, 10]):
    if isinstance(topk, int):
        topk = [topk]

    labels = data["label"]  # [B, T, 6]
    session_len = data["session_len"]  # [B]
    batch_size, seq_len, num_tasks = labels.shape

    mask = torch.arange(seq_len, device=session_len.device).unsqueeze(
        0
    ) < session_len.unsqueeze(1)

    enscore_np = enscore.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    metrics = {
        "auc": [],
        "hr": {k: [] for k in topk},
        "ndcg": {k: [] for k in topk},
    }

    for task in range(num_tasks):
        task_labels = labels_np[:, :, task]
        aucs = []
        hrs = {k: [] for k in topk}
        ndcgs = {k: [] for k in topk}

        for i in range(batch_size):
            valid_len = session_len[i].item()
            if valid_len == 0:
                continue

            true_labels = task_labels[i, :valid_len]
            scores = enscore_np[i, :valid_len]
            if np.sum(true_labels) == 0:
                continue

            try:
                aucs.append(roc_auc_score(true_labels, scores))
            except:
                pass

            for k in topk:
                topk_indices = np.argsort(-scores)[:k]
                hits = true_labels[topk_indices]

                hr = 1.0 if np.sum(hits) > 0 else 0.0
                # hr = np.sum(hits) / k

                hrs[k].append(hr)
                # import pdb
                # pdb.set_trace()
                dcg = np.sum([rel / np.log2(idx + 2) for idx, rel in enumerate(hits)])
                ideal_hits = np.sort(true_labels)[::-1][:k]
                idcg = np.sum(
                    [rel / np.log2(idx + 2) for idx, rel in enumerate(ideal_hits)]
                )
                ndcg = dcg / idcg if idcg > 0 else 0.0
                ndcgs[k].append(ndcg)

        metrics["auc"].append(np.mean(aucs) if aucs else 0.0)
        for k in topk:
            metrics["hr"][k].append(np.mean(hrs[k]) if hrs[k] else 0.0)
            metrics["ndcg"][k].append(np.mean(ndcgs[k]) if ndcgs[k] else 0.0)

    metrics["auc_avg"] = np.mean(metrics["auc"])
    metrics["hr_avg"] = {k: np.mean(metrics["hr"][k]) for k in topk}
    metrics["ndcg_avg"] = {k: np.mean(metrics["ndcg"][k]) for k in topk}

    return metrics
