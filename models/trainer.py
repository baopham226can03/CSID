"""
Training module for CSID model.
Implements the full training pipeline with multi-view supervision and contrastive learning.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support as score
from sklearn.metrics import accuracy_score
from transformers import AdamW, get_linear_schedule_with_warmup

from models.csid_model import RobertaClassifierCSI
from models.losses import contrastive_loss_hard
from models.utils import create_train_loader, create_eval_loader
from utils.load_data import load_articles, load_reframing


def train_model(tokenizer, max_len, n_epochs, batch_size, datasetname, iter, 
                prev_model_path=None, device='cuda'):
    """
    Train CSID model with semantic anchoring and contrastive stabilization.
    
    Training procedure:
        1. Load data and create augmented training set
        2. Initialize model (optionally from checkpoint)
        3. For each epoch:
           - Train with multi-view supervision
           - Apply contrastive loss for representation stabilization
           - Evaluate on original and restyle test sets
        4. Return best model and metrics
    
    Args:
        tokenizer: HuggingFace tokenizer
        max_len: Maximum sequence length
        n_epochs: Number of training epochs
        batch_size: Batch size
        datasetname: Dataset name (politifact/gossipcop/lun)
        iter: Current iteration number for checkpointing
        prev_model_path: Path to previous checkpoint for warm start
        device: Device to train on ('cuda' or 'cpu')
        
    Returns:
        Tuple of (acc, precision, recall, f1, acc_res, prec_res, rec_res, f1_res, ckpt_path)
    """
    # Load data
    x_train, x_test, x_test_res, y_train, y_test = load_articles(datasetname)
    test_loader = create_eval_loader(x_test, y_test, tokenizer, max_len, batch_size)
    test_loader_res = create_eval_loader(x_test_res, y_test, tokenizer, max_len, batch_size)

    # Initialize model
    model = RobertaClassifierCSI(n_classes=4).to(device)

    # Carry-over from previous checkpoint (for iterative training)
    if prev_model_path is not None and os.path.exists(prev_model_path):
        print(f"Loading weights from {prev_model_path} for carry-over...")
        model.load_state_dict(torch.load(prev_model_path, map_location=device))
        lr = 1e-5  # Lower learning rate for fine-tuning
    else:
        lr = 2e-5

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = len(x_train) // batch_size * n_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=int(0.1*total_steps), 
        num_training_steps=total_steps
    )

    best_acc = 0.0
    ckpt_path = f'checkpoints/{datasetname}_iter{iter}.m'
    os.makedirs('checkpoints', exist_ok=True)

    # Training loop
    for epoch in range(n_epochs):
        model.train()
        
        # Load style augmentations
        x_train_res1, x_train_res2, y_train_fg, y_train_fg_m, y_train_fg_t = load_reframing(datasetname)
        train_loader = create_train_loader(
            x_train, x_train_res1, x_train_res2, y_train, 
            y_train_fg, y_train_fg_m, y_train_fg_t, 
            tokenizer, max_len, batch_size
        )

        avg_loss, avg_acc = [], []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            input_ids_aug1 = batch["input_ids_aug1"].to(device)
            attn_aug1 = batch["attention_mask_aug1"].to(device)
            input_ids_aug2 = batch["input_ids_aug2"].to(device)
            attn_aug2 = batch["attention_mask_aug2"].to(device)
            targets = batch["labels"].to(device)
            fg = batch["fg_label"].to(device)
            fg1 = batch["fg_label_aug1"].to(device)
            fg2 = batch["fg_label_aug2"].to(device)

            # Forward pass for all views
            out_labels, out_labels_bi, z = model(input_ids, attn)
            out_labels_aug1, out_labels_bi_aug1, z_aug1 = model(input_ids_aug1, attn_aug1)
            out_labels_aug2, out_labels_bi_aug2, z_aug2 = model(input_ids_aug2, attn_aug2)

            # Loss 1: Content attribute prediction (fine-grained)
            fg_criterion = nn.BCELoss()
            fine_loss = 0.3 * (fg_criterion(torch.sigmoid(out_labels), fg) +
                               fg_criterion(torch.sigmoid(out_labels_aug1), fg1) +
                               fg_criterion(torch.sigmoid(out_labels_aug2), fg2)) / 3

            # Loss 2: Semantic anchoring (veracity classification)
            sup_loss_orig = nn.CrossEntropyLoss()(out_labels_bi, targets)
            sup_loss_aug = 0.5 * (nn.CrossEntropyLoss()(out_labels_bi_aug1, targets) +
                                  nn.CrossEntropyLoss()(out_labels_bi_aug2, targets))

            # Loss 3: Style alignment (prediction consistency)
            cons_loss = 0.5 * (nn.KLDivLoss(reduction='batchmean')(
                F.log_softmax(out_labels_bi_aug1, dim=-1),
                F.softmax(out_labels_bi, dim=-1)) +
                nn.KLDivLoss(reduction='batchmean')(
                    F.log_softmax(out_labels_bi_aug2, dim=-1),
                    F.softmax(out_labels_bi, dim=-1))
            )

            # Loss 4: Contrastive representation stabilization
            contrast_loss = 0.3 * (contrastive_loss_hard(z, z_aug1) + contrastive_loss_hard(z, z_aug2))

            # Total loss
            loss = sup_loss_orig + sup_loss_aug + cons_loss + fine_loss + contrast_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # Track metrics
            _, pred = out_labels_bi.max(dim=-1)
            acc = (pred == targets).float().mean().item()
            avg_acc.append(acc)
            avg_loss.append(loss.item())

        print(f"Iter {iter:03d} | Epoch {epoch:03d} | Train Acc: {np.mean(avg_acc):.4f}")

        # Evaluate after each epoch
        model.eval()
        y_pred, y_test_list = [], []
        for batch in test_loader:
            with torch.no_grad():
                ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                _, out, _ = model(ids, attn)
                _, pred = out.max(dim=-1)
                y_pred.append(pred)
                y_test_list.append(batch["labels"].to(device))
        y_pred = torch.cat(y_pred, 0)
        y_test_list = torch.cat(y_test_list, 0)
        acc = accuracy_score(y_test_list.cpu(), y_pred.cpu())
        
        # Save best model
        if acc > best_acc:
            torch.save(model.state_dict(), ckpt_path)
            best_acc = acc

    # Final evaluation on best checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Evaluate on original test set
    y_pred, y_test_list = [], []
    for batch in test_loader:
        with torch.no_grad():
            ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            _, out, _ = model(ids, attn)
            _, pred = out.max(dim=-1)
            y_pred.append(pred)
            y_test_list.append(batch["labels"].to(device))
    y_pred = torch.cat(y_pred, 0)
    y_test_list = torch.cat(y_test_list, 0)
    acc = accuracy_score(y_test_list.cpu(), y_pred.cpu())
    precision, recall, f1, _ = score(y_test_list.cpu(), y_pred.cpu(), average='macro')

    # Evaluate on restyle test set
    y_pred_res = []
    for batch in test_loader_res:
        with torch.no_grad():
            ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            _, out, _ = model(ids, attn)
            _, pred = out.max(dim=-1)
            y_pred_res.append(pred)
    y_pred_res = torch.cat(y_pred_res, 0)
    acc_res = accuracy_score(y_test_list.cpu(), y_pred_res.cpu())
    precision_res, recall_res, f1_res, _ = score(y_test_list.cpu(), y_pred_res.cpu(), average='macro')

    # Print results
    print(f"--- End Iter {iter:03d} ---")
    print(f"Original Test - Accuracy:{acc:.4f} | Precision:{precision:.4f} | Recall:{recall:.4f} | F1:{f1:.4f}")
    print(f"Restyle Test - Accuracy:{acc_res:.4f} | Precision:{precision_res:.4f} | Recall:{recall_res:.4f} | F1:{f1_res:.4f}")

    return acc, precision, recall, f1, acc_res, precision_res, recall_res, f1_res, ckpt_path
