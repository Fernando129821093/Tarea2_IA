import kagglehub
import os, json, random, math, time, functools, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

from transformers import AutoTokenizer, AutoModel

# Download latest version
# base_dir = kagglehub.dataset_download("parthplc/facebook-hateful-meme-dataset")

base_dir = r"C:\Users\fayal\Desktop\Tarea 2 IA\data\datasets\parthplc\facebook-hateful-meme-dataset\versions\1"

print("Path to dataset files:", base_dir)

import os, json
import pandas as pd
from sklearn.model_selection import train_test_split

data_dir = os.path.join(base_dir, "data")

def read_jsonl(path):
    """Lee un archivo JSONL y lo convierte en DataFrame."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

# Leer dataset completo
train_path = os.path.join(data_dir, "train.jsonl")
full_df = read_jsonl(train_path)

# Dividir en train/test
train_df, test_df = train_test_split(
    full_df,
    test_size=0.2,
    stratify=full_df["label"],  # mantiene proporciones de clases
    random_state=42,
)

print("Train:", train_df.shape, "| Test:", test_df.shape)
print("Distribución de clases:")
print("Train:\n", train_df["label"].value_counts(normalize=True))
print("Test:\n", test_df["label"].value_counts(normalize=True))

train_df.head()
