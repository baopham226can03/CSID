"""
CSID Model Architecture.
RoBERTa-based classifier with contrastive learning components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel


class RobertaClassifierCSI(nn.Module):
    """
    Content-Style Invariant Detector (CSID) model.
    
    Architecture:
        - RoBERTa encoder for semantic representation
        - Attribute head for content feature prediction (4 classes)
        - Binary veracity head for fake/real classification (2 classes)
        - Projection head for contrastive learning
    """
    def __init__(self, n_classes=4, proj_dim=128):
        super(RobertaClassifierCSI, self).__init__()
        
        # Backbone encoder
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        
        # Regularization
        self.dropout = nn.Dropout(p=0.5)
        
        # Classification heads
        self.fc_out = nn.Linear(self.roberta.config.hidden_size, n_classes)  # Attribute head
        self.binary_transform = nn.Linear(self.roberta.config.hidden_size, 2)  # Veracity head
        
        # Contrastive projection head
        self.proj_head = nn.Sequential(
            nn.Linear(self.roberta.config.hidden_size, self.roberta.config.hidden_size),
            nn.ReLU(),
            nn.Linear(self.roberta.config.hidden_size, proj_dim)
        )

    def forward(self, input_ids, attention_mask):
        """
        Forward pass.
        
        Args:
            input_ids: Tokenized input [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            out_labels: Attribute predictions [batch_size, n_classes]
            out_labels_bi: Binary veracity predictions [batch_size, 2]
            z: Normalized contrastive embeddings [batch_size, proj_dim]
        """
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs[1]  # CLS token representation
        pooled = self.dropout(pooled)
        
        # Multi-task outputs
        out_labels = self.fc_out(pooled)
        out_labels_bi = self.binary_transform(pooled)
        z = F.normalize(self.proj_head(pooled), dim=-1)
        
        return out_labels, out_labels_bi, z
