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

data_dir = os.path.join(base_dir, "data") #concatena la direccion de path de data con /data

def read_jsonl(path):
    """Lee un archivo JSONL y lo convierte en DataFrame."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

# Leer dataset completo
train_path = os.path.join(data_dir, "train.jsonl") #concatena la direccion exacta de los datos con /train.json que son los datos de entranamiento
full_df = read_jsonl(train_path) #transforma .json a dataframes para poder utilizar los datos de mejor manera

# Dividir en train/test
train_df, test_df = train_test_split(
    full_df,
    test_size=0.2,
    stratify=full_df["label"],  # mantiene proporciones de clases
    random_state=42,
)


from torchvision import transforms

IMG_SIZE = 224

# Transformaciones de las imagenes a un formato estanadar
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

class HatefulMemesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: str,
                 tokenizer=None, image_tf=None, use_text=False, max_length=64):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.image_tf = image_tf
        self.use_text = use_text
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Imagen
        img_path = str(row["img"])
        img_path = os.path.join(self.data_dir, img_path)
        img = Image.open(img_path).convert("RGB")
        if self.image_tf is not None:
            img = self.image_tf(img)

        # Label binaria (float para BCEWithLogitsLoss)
        y = torch.tensor(int(row["label"]), dtype=torch.float32)

        if self.use_text:
            text = str(row["text"])
            tok = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            return {
                "pixel_values": img,
                "input_ids": tok["input_ids"][0],
                "attention_mask": tok["attention_mask"][0],
                "labels": y,
            }

        return {"pixel_values": img, "labels": y}


# Tokenizer de BERT
BERT_NAME = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)

# Datasets
train_ds_img = HatefulMemesDataset(train_df, data_dir, tokenizer=None, image_tf=train_tf, use_text=False)
test_ds_img  = HatefulMemesDataset(test_df,  data_dir, tokenizer=None, image_tf=test_tf, use_text=False)

train_ds_mm  = HatefulMemesDataset(train_df, data_dir, tokenizer=tokenizer, image_tf=train_tf, use_text=True)
test_ds_mm   = HatefulMemesDataset(test_df,  data_dir, tokenizer=tokenizer, image_tf=test_tf, use_text=True)

# DataLoaders
BATCH_SIZE = 32
train_dl_img = DataLoader(train_ds_img, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
test_dl_img  = DataLoader(test_ds_img,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

train_dl_mm  = DataLoader(train_ds_mm,  batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
test_dl_mm   = DataLoader(test_ds_mm,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device
