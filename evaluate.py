#!/usr/bin/env python
"""
Evaluation script for trained CSID models.
Usage:
    python evaluate.py --dataset politifact --model_path checkpoints/politifact_iter1.m
"""

import torch
import argparse
import numpy as np
from transformers import RobertaTokenizer
from models import RobertaClassifierCSI
from models.utils import create_eval_loader
from utils.load_data import load_articles
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

def evaluate(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    y_pred, y_true = [], []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()
            
            _, out_bi, _ = model(input_ids, attention_mask)
            _, pred = out_bi.max(dim=-1)
            
            y_pred.extend(pred.cpu().numpy())
            y_true.extend(labels)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary'
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate CSID model')
    parser.add_argument('--dataset', default='politifact', 
                       choices=['politifact', 'gossipcop', 'lun'],
                       help='Dataset name')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for evaluation')
    parser.add_argument('--max_len', type=int, default=512,
                       help='Maximum sequence length')
    parser.add_argument('--test_restyle', action='store_true',
                       help='Evaluate on restyle adversarial test set')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    # Load data
    print(f"\nLoading {args.dataset} dataset...")
    x_train, x_test, x_test_res, y_train, y_test = load_articles(args.dataset)
    
    # Create data loader
    if args.test_restyle:
        print("Using restyle adversarial test set...")
        test_loader = create_eval_loader(x_test_res, y_test, tokenizer, 
                                        args.max_len, args.batch_size)
    else:
        print("Using standard test set...")
        test_loader = create_eval_loader(x_test, y_test, tokenizer, 
                                        args.max_len, args.batch_size)
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model = RobertaClassifierCSI(n_classes=4).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    
    # Evaluate
    print("\nEvaluating...")
    metrics = evaluate(model, test_loader, device)
    
    # Print results
    print("\n" + "="*50)
    print(f"Dataset: {args.dataset}")
    print(f"Test Set: {'Restyle' if args.test_restyle else 'Standard'}")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("="*50)

if __name__ == '__main__':
    main()
