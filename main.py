"""
Main training script for CSID model.

Usage:
    python main.py --dataset_name politifact --n_epochs 5 --batch_size 4 --iters 2
"""

import os
import argparse
import warnings
import torch
import numpy as np
from transformers import RobertaTokenizer

from models.trainer import train_model
from models.utils import set_seed

warnings.filterwarnings("ignore")


def main():
    """Main training entry point."""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train CSID model')
    parser.add_argument('--dataset_name', default='politifact', type=str,
                       choices=['politifact', 'gossipcop', 'lun'],
                       help='Dataset name')
    parser.add_argument('--model_name', default='CSID', type=str,
                       help='Model name for logging')
    parser.add_argument('--iters', default=2, type=int,
                       help='Number of training iterations')
    parser.add_argument('--batch_size', default=4, type=int,
                       help='Batch size')
    parser.add_argument('--n_epochs', default=5, type=int,
                       help='Number of epochs per iteration')
    parser.add_argument('--max_len', default=512, type=int,
                       help='Maximum sequence length')
    
    args = parser.parse_args()

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Iterations: {args.iters} | Epochs: {args.n_epochs} | Batch size: {args.batch_size}")
    
    # Set global seed for first iteration
    set_seed(0)
    
    # Load tokenizer
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    
    # Create checkpoint directory
    os.makedirs('checkpoints', exist_ok=True)
    
    # Tracking metrics across iterations
    test_accs, test_accs_res = [], []
    prec_all, rec_all, f1_all = [], [], []
    prec_all_res, rec_all_res, f1_all_res = [], [], []
    
    prev_ckpt = None
    
    # Multi-iteration training
    for iter in range(args.iters):
        set_seed(iter)
        print(f"\n{'='*60}")
        print(f"Starting Iteration {iter+1}/{args.iters}")
        print(f"{'='*60}")
        
        acc, prec, rec, f1, acc_res, prec_res, rec_res, f1_res, ckpt_path = train_model(
            tokenizer=tokenizer,
            max_len=args.max_len,
            n_epochs=args.n_epochs,
            batch_size=args.batch_size,
            datasetname=args.dataset_name,
            iter=iter,
            prev_model_path=prev_ckpt,
            device=device
        )
        
        # Update tracking
        prev_ckpt = ckpt_path
        test_accs.append(acc)
        prec_all.append(prec)
        rec_all.append(rec)
        f1_all.append(f1)
        test_accs_res.append(acc_res)
        prec_all_res.append(prec_res)
        rec_all_res.append(rec_res)
        f1_all_res.append(f1_res)
    
    # Final results
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Original Test Set:")
    print(f"  Accuracy:  {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")
    print(f"  Precision: {np.mean(prec_all):.4f} ± {np.std(prec_all):.4f}")
    print(f"  Recall:    {np.mean(rec_all):.4f} ± {np.std(rec_all):.4f}")
    print(f"  F1 Score:  {np.mean(f1_all):.4f} ± {np.std(f1_all):.4f}")
    print(f"\nRestyle Test Set:")
    print(f"  Accuracy:  {np.mean(test_accs_res):.4f} ± {np.std(test_accs_res):.4f}")
    print(f"  Precision: {np.mean(prec_all_res):.4f} ± {np.std(prec_all_res):.4f}")
    print(f"  Recall:    {np.mean(rec_all_res):.4f} ± {np.std(rec_all_res):.4f}")
    print(f"  F1 Score:  {np.mean(f1_all_res):.4f} ± {np.std(f1_all_res):.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
