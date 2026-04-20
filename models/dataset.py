"""
Dataset classes for CSID model.
Handles data loading and preprocessing for news articles with style augmentations.
"""

import torch
from torch.utils.data import Dataset


class NewsDatasetAug(Dataset):
    """
    Dataset for training with style augmentations.
    Returns original article + 2 augmented versions + content attributes.
    """
    def __init__(self, texts, aug_texts1, aug_texts2, labels, fg_label, aug_fg1, aug_fg2, tokenizer, max_len):
        self.texts = texts
        self.aug_texts1 = aug_texts1
        self.aug_texts2 = aug_texts2
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = labels
        self.fg_label = fg_label
        self.aug_fg1 = aug_fg1
        self.aug_fg2 = aug_fg2

    def __getitem__(self, item):
        text = self.texts[item]
        aug1 = self.aug_texts1[item]
        aug2 = self.aug_texts2[item]
        label = self.labels[item]
        fg = self.fg_label[item]
        fg1 = self.aug_fg1[item]
        fg2 = self.aug_fg2[item]

        enc = self.tokenizer.encode_plus(text, add_special_tokens=True, max_length=self.max_len,
                                         pad_to_max_length=True, truncation=True, return_token_type_ids=False,
                                         return_attention_mask=True, return_tensors='pt')
        enc1 = self.tokenizer.encode_plus(aug1, add_special_tokens=True, max_length=self.max_len,
                                          pad_to_max_length=True, truncation=True, return_token_type_ids=False,
                                          return_attention_mask=True, return_tensors='pt')
        enc2 = self.tokenizer.encode_plus(aug2, add_special_tokens=True, max_length=self.max_len,
                                          pad_to_max_length=True, truncation=True, return_token_type_ids=False,
                                          return_attention_mask=True, return_tensors='pt')

        return {
            'input_ids': enc['input_ids'].flatten(),
            'input_ids_aug1': enc1['input_ids'].flatten(),
            'input_ids_aug2': enc2['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'attention_mask_aug1': enc1['attention_mask'].flatten(),
            'attention_mask_aug2': enc2['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'fg_label': torch.FloatTensor(fg),
            'fg_label_aug1': torch.FloatTensor(fg1),
            'fg_label_aug2': torch.FloatTensor(fg2),
        }

    def __len__(self):
        return len(self.texts)


class NewsDataset(Dataset):
    """
    Standard dataset for evaluation without augmentations.
    Returns only original articles with labels.
    """
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, item):
        text = self.texts[item]
        label = self.labels[item]
        enc = self.tokenizer.encode_plus(text, add_special_tokens=True, max_length=self.max_len,
                                         pad_to_max_length=True, truncation=True, return_token_type_ids=False,
                                         return_attention_mask=True, return_tensors='pt')
        return {
            'news_text': text,
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

    def __len__(self):
        return len(self.texts)
