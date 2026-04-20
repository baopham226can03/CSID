"""
Loss functions for CSID training.
Includes contrastive loss with hard negative mining.
"""

import torch
import torch.nn.functional as F


def contrastive_loss_hard(z_anchor, z_pos, temperature=0.1):
    """
    Contrastive loss with hard negative suppression.
    
    This implements Contrastive Representation Stabilization (CRS) from the paper.
    Forces semantically similar samples (same content, different style) to cluster
    together while pushing apart hard negatives (different content, similar style).
    
    Args:
        z_anchor: Normalized embeddings of anchor samples [batch_size, proj_dim]
        z_pos: Normalized embeddings of positive samples [batch_size, proj_dim]
        temperature: Temperature parameter for softmax (default: 0.1)
        
    Returns:
        Contrastive loss scalar
    """
    batch_size = z_anchor.size(0)
    
    # Compute similarity matrix
    sim = torch.matmul(z_anchor, z_pos.T) / temperature
    
    # Hard negative mining: find hardest negatives within batch
    with torch.no_grad():
        mask = torch.eye(batch_size).to(z_anchor.device)
        sim_neg = sim * (1 - mask) - mask * 1e9
        topk_neg, _ = sim_neg.topk(k=min(3, batch_size-1), dim=-1)
    
    # InfoNCE loss + hard negative suppression
    labels = torch.arange(batch_size).to(z_anchor.device)
    loss = F.cross_entropy(sim, labels) + F.cross_entropy(sim - topk_neg.mean(dim=1, keepdim=True), labels)
    
    return loss
