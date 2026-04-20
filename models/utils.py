"""
Utility functions for CSID training.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from models.dataset import NewsDatasetAug, NewsDataset


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def create_train_loader(contents, contents_aug1, contents_aug2, labels, 
                       fg_label, aug_fg1, aug_fg2, tokenizer, max_len, batch_size):
    """
    Create DataLoader for training with augmented data.
    
    Args:
        contents: Original article texts
        contents_aug1: First style variant (reliable style)
        contents_aug2: Second style variant (unreliable style)
        labels: Binary veracity labels
        fg_label: Content attributes for original
        aug_fg1: Content attributes for variant 1
        aug_fg2: Content attributes for variant 2
        tokenizer: HuggingFace tokenizer
        max_len: Maximum sequence length
        batch_size: Batch size
        
    Returns:
        DataLoader instance
    """
    ds = NewsDatasetAug(contents, contents_aug1, contents_aug2, labels, 
                       fg_label, aug_fg1, aug_fg2, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def create_eval_loader(contents, labels, tokenizer, max_len, batch_size):
    """
    Create DataLoader for evaluation without augmentation.
    
    Args:
        contents: Article texts
        labels: Binary veracity labels
        tokenizer: HuggingFace tokenizer
        max_len: Maximum sequence length
        batch_size: Batch size
        
    Returns:
        DataLoader instance
    """
    ds = NewsDataset(contents, labels, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, num_workers=0)
