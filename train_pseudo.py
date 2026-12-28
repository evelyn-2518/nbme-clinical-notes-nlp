import os, gc, ast, json, random, re, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig
from transformers import get_cosine_schedule_with_warmup
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'true'
os.environ["WANDB_DISABLED"] = "true" 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class CFG:
    member = 'C'
    
    # 預訓練模型骨架
    model_name = 'microsoft/deberta-v3-large'
    
    # 偽標籤設定
    use_pseudo = True
    real_ratio = 9        
    pseudo_ratio = 1      
    
    # 指向您預先推論好的偽標籤檔案路徑
    pseudo_data_path = './input/pseudo_train_v4.csv' 
    
    output_dir = './output/output_C_v3large_Pseudo_Pooled_v4'
    seed = 42
    
    # 正式訓練請保持 False
    debug = False  
    
    data_dir = './input/nbme_data'
    n_folds = 5
    train_folds = [0, 1, 2, 3, 4]
    epochs = 3
    max_len = 512
    
    batch_size = 2      
    grad_accum = 16      
    
    lr = 2e-5
    weight_decay = 0.01
    warmup_ratio = 0.1
    max_grad_norm = 1.0

# 初始化與通用函數

os.makedirs(CFG.output_dir, exist_ok=True)

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

set_seed(CFG.seed)
print(f'=== Member {CFG.member} | Model: {CFG.model_name} | Seed: {CFG.seed} ===')
print(f'Device: {device}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

# 1. 前處理
RAW = Path(CFG.data_dir)
train = pd.read_csv(RAW / 'train.csv')
features = pd.read_csv(RAW / 'features.csv')
patient_notes = pd.read_csv(RAW / 'patient_notes.csv')

def clean_pn(text):
    text = str(text).replace('\r\n', '  ').replace('\n', ' ').replace('\r', ' ')
    for w, r in {'attcak': 'attack', 'paun': 'pain'}.items():
        text = text.replace(w, r)
    return text

def clean_ft(text):
    text = str(text).replace('-OR-', ' or ').replace('-AND-', ' and ').replace('-', ' ')
    return re.sub(r'\s+', ' ', text).lower().strip()

def parse_loc(s):
    if pd.isna(s) or s == '[]': return []
    spans = []
    # 處理偽標籤可能為字串或 list 的狀況
    if isinstance(s, str):
        try:
            s_eval = ast.literal_eval(s)
        except:
            s_eval = s
    else:
        s_eval = s

    if isinstance(s_eval, list):
        for loc in s_eval:
            for sp in str(loc).split(';'):
                p = sp.strip().split()
                if len(p) == 2: spans.append((int(p[0]), int(p[1])))
    return spans

patient_notes['pn_history_clean'] = patient_notes['pn_history'].apply(clean_pn)
features['feature_text_clean'] = features['feature_text'].apply(clean_ft)
train['location_list'] = train['location'].apply(parse_loc)

# 準備真實訓練資料
train_df = train.merge(features, on=['feature_num', 'case_num'], how='left')
train_df = train_df.merge(patient_notes, on=['pn_num', 'case_num'], how='left')

# 準備偽標籤資料
pseudo_df = None
if CFG.use_pseudo:
    if os.path.exists(CFG.pseudo_data_path):
        print(f"\n載入偽標籤資料: {CFG.pseudo_data_path}")
        pseudo_df = pd.read_csv(CFG.pseudo_data_path)
        pseudo_df['location_list'] = pseudo_df['location'].apply(parse_loc)
        pseudo_df = pseudo_df.merge(features, on=['feature_num', 'case_num'], how='left')
        pseudo_df = pseudo_df.merge(patient_notes, on=['pn_num', 'case_num'], how='left')
    else:
        print(f"\n找不到偽標籤檔案 {CFG.pseudo_data_path}，將僅使用真實標籤進行訓練！")

if CFG.debug:
    print("\n[注意] 目前為 DEBUG 模式，將大幅縮減資料量進行測試！")
    train_df = train_df.groupby('case_num').head(10).reset_index(drop=True)
    if pseudo_df is not None:
        pseudo_df = pseudo_df.head(20).reset_index(drop=True)

# 分 Fold (GroupKFold 確保同一個 Case 不會同時出現在 Train/Val)
gkf = GroupKFold(n_splits=CFG.n_folds)
train_df['fold'] = -1
for fold, (_, vi) in enumerate(gkf.split(train_df, groups=train_df['case_num'])):
    train_df.loc[vi, 'fold'] = fold
print(f'Train data: {train_df.shape}')

# 2. Tokenizer + Dataset + Model
tokenizer = AutoTokenizer.from_pretrained(CFG.model_name)

def create_labels(tok, loc_list, seq_ids):
    labels = np.zeros(len(tok['input_ids']), dtype=np.float32)
    for i, (s, e) in enumerate(tok['offset_mapping']):
        if seq_ids[i] != 1 or (s == 0 and e == 0):
            labels[i] = -1; continue
        for ls, le in loc_list:
            if s < le and e > ls: labels[i] = 1; break
    return labels

class NBMEDataset(Dataset):
    def __init__(self, df, tokenizer, max_len, is_train=True):
        self.df = df.reset_index(drop=True)
        self.tokenizer, self.max_len, self.is_train = tokenizer, max_len, is_train

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tok = self.tokenizer(
            str(row['feature_text_clean']), str(row['pn_history_clean']),
            max_length=self.max_len, padding='max_length',
            truncation='only_second', return_offsets_mapping=True, return_tensors=None)
        seq_ids = [s if s is not None else -1 for s in tok.sequence_ids()]
        labels = create_labels(tok, row['location_list'], seq_ids) if self.is_train else np.zeros(self.max_len, dtype=np.float32)
        return {
            'input_ids': torch.tensor(tok['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(tok['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.float),
            'offset_mapping': torch.tensor(tok['offset_mapping'], dtype=torch.long),
            'sequence_ids': torch.tensor(seq_ids, dtype=torch.long),
        }

class NBMEModel(nn.Module):
    def __init__(self, model_name_or_path):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name_or_path)
        self.config.output_hidden_states = True
        self.backbone = AutoModel.from_pretrained(model_name_or_path, config=self.config, use_safetensors=True)
        self.dropout = nn.Dropout(0.1)

        self.layer_weights = nn.Parameter(torch.ones(4) / 4)
        self.classifier = nn.Linear(self.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        hidden_states = out.hidden_states
        last_4_layers = [hidden_states[-i] for i in range(1, 5)]

        # 將每個 layer 轉為 float32，保證 weighted_sum 是 float32
        weighted_sum = sum(w * layer.to(torch.float32) for w, layer in zip(self.layer_weights, last_4_layers))
        dropped = self.dropout(weighted_sum)

        return self.classifier(dropped).squeeze(-1)

# 3. 評估工具
def get_char_preds(preds, offsets, seq_ids, th=0.5):
    all_spans = []
    for pred, off, sid in zip(preds, offsets, seq_ids):
        chars = [(int(s), int(e)) for p, (s, e), si in zip(pred, off, sid)
                 if si == 1 and not (s == 0 and e == 0) and p > th]
        merged = []
        for s, e in sorted(chars):
            if merged and s <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else: merged.append((s, e))
        all_spans.append(';'.join(f'{s} {e}' for s, e in merged))
    return all_spans

def eval_f1(preds, offs, sids, val_df, th=0.5):
    tp = fp = fn = 0
    spans = get_char_preds(preds, offs, sids, th)
    for span_str, (_, row) in zip(spans, val_df.iterrows()):
        note = str(row['pn_history_clean'])
        pc = set()
        if span_str:
            for sp in span_str.split(';'):
                p = sp.strip().split()
                if len(p) == 2:
                    for c in range(int(p[0]), min(int(p[1]), len(note))): pc.add(c)
        tc = set()
        for s, e in row['location_list']:
            for c in range(s, min(e, len(note))): tc.add(c)
        tp += len(pc & tc); fp += len(pc - tc); fn += len(tc - pc)
    p = tp/(tp+fp) if tp+fp else 0
    r = tp/(tp+fn) if tp+fn else 0
    return 2*p*r/(p+r) if p+r else 0, p, r

def search_th(preds, offs, sids, val_df):
    best_f1, best_th = 0, 0.5
    for th in np.arange(0.05, 0.70, 0.02):
        f1, _, _ = eval_f1(preds, offs, sids, val_df, th)
        if f1 > best_f1: best_f1, best_th = f1, th
    return best_th, best_f1

# 4. 訓練
def train_epoch(model, loader, optimizer, scheduler):
    model.train(); total = 0; optimizer.zero_grad()
    for step, b in enumerate(tqdm(loader, desc='Train')):
        ids, mask, labels = b['input_ids'].to(device), b['attention_mask'].to(device), b['labels'].to(device)

        # 強制使用 float32 運算，完全避開 FP16/Half 的型別錯誤
        logits = model(ids, mask)

        act = labels != -1
        if logits[act].numel() == 0: continue

        # 數值保護
        logits = torch.clamp(logits, min=-50, max=50)
        loss = nn.BCEWithLogitsLoss()(logits[act].float(), labels[act].float()) / CFG.grad_accum

        loss.backward()

        if (step+1) % CFG.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        total += loss.item() * CFG.grad_accum
    return total / len(loader)

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); all_p, all_o, all_s, total = [], [], [], 0
    for b in tqdm(loader, desc='Eval'):
        ids, mask, labels = b['input_ids'].to(device), b['attention_mask'].to(device), b['labels'].to(device)

        with torch.cuda.amp.autocast(enabled=True):
            logits = model(ids, mask)
            act = labels != -1
            if act.sum() > 0:
                total += nn.BCEWithLogitsLoss()(logits[act].float(), labels[act].float()).item()

        all_p.append(torch.sigmoid(logits).float().cpu().numpy())
        all_o.append(b['offset_mapping'].numpy())
        all_s.append(b['sequence_ids'].numpy())
    return np.concatenate(all_p), np.concatenate(all_o), np.concatenate(all_s), total/len(loader)

def run_fold(fold):
    print(f'\n{"="*50}\n Fold {fold} \n{"="*50}')

    # 準備該 Fold 的真實資料
    trn = train_df[train_df['fold'] != fold].reset_index(drop=True)
    val = train_df[train_df['fold'] == fold].reset_index(drop=True)

    # 9:1 偽標籤資料混合邏輯
    if CFG.use_pseudo and pseudo_df is not None:
        # 計算所需的偽標籤數量 (9 份真實 : 1 份偽標籤)
        num_pseudo = int(len(trn) * (CFG.pseudo_ratio / CFG.real_ratio))

        if num_pseudo > len(pseudo_df):
            sampled_pseudo = pseudo_df.sample(frac=1.0, random_state=CFG.seed + fold).reset_index(drop=True)
            print(f"偽標籤數量不足，將全數使用 ({len(pseudo_df)} 筆)")
        else:
            sampled_pseudo = pseudo_df.sample(n=num_pseudo, random_state=CFG.seed + fold).reset_index(drop=True)

        print(f"注入偽標籤: 真實 {len(trn)} 筆 : 偽標籤 {len(sampled_pseudo)} 筆 (比例約 {CFG.real_ratio}:{CFG.pseudo_ratio})")

        # 僅在 Training Set 加入偽標籤並打亂，Validation Set 保持全為真實資料
        trn = pd.concat([trn, sampled_pseudo], ignore_index=True)
        trn = trn.sample(frac=1, random_state=CFG.seed + fold).reset_index(drop=True)

    tl = DataLoader(NBMEDataset(trn, tokenizer, CFG.max_len), batch_size=CFG.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    vl = DataLoader(NBMEDataset(val, tokenizer, CFG.max_len), batch_size=CFG.batch_size*2, shuffle=False, num_workers=2, pin_memory=True)

    model = NBMEModel(CFG.model_name)
    model.float()
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        print(f"偵測到 {torch.cuda.device_count()} 張 GPU，啟動平行訓練")
        model = nn.DataParallel(model)

    if hasattr(model, 'module'):
        model.module.backbone.gradient_checkpointing_enable()
    else:
        model.backbone.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

    steps = len(tl) * CFG.epochs // CFG.grad_accum
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * CFG.warmup_ratio), steps)

    best_f1, best_th = 0, 0.5
    for ep in range(CFG.epochs):
        print(f'\n--- Epoch {ep+1}/{CFG.epochs} ---')
        tl_loss = train_epoch(model, tl, optimizer, scheduler)
        preds, offs, sids, vl_loss = evaluate(model, vl)
        th, f1 = search_th(preds, offs, sids, val)
        print(f'TrLoss={tl_loss:.4f} VlLoss={vl_loss:.4f} F1={f1:.4f} Th={th:.2f}')

        if f1 > best_f1:
            best_f1, best_th = f1, th
            torch.save(model.state_dict(), f'{CFG.output_dir}/model_fold{fold}.pth')
            print(f'  → Saved! F1={best_f1:.4f}')

    del model, optimizer, scheduler; gc.collect(); torch.cuda.empty_cache()
    return best_f1, best_th

# ============================================================
# 5. 主程式
# ============================================================
if __name__ == '__main__':
    results = {}
    for fold in CFG.train_folds:
        f1, th = run_fold(fold)
        results[fold] = {'f1': f1, 'threshold': th}

    f1s = [r['f1'] for r in results.values()]
    ths = [r['threshold'] for r in results.values()]
    print(f'\n{"="*50}\nMember {CFG.member} Results:\n{"="*50}')
    for fold, r in results.items():
        print(f'  Fold {fold}: F1={r["f1"]:.4f} Th={r["threshold"]:.2f}')
    print(f'  Mean F1: {np.mean(f1s):.4f} | Mean Th: {np.mean(ths):.2f}')

    cfg = {
        'member': CFG.member,
        'model_name': CFG.model_name,
        'max_len': CFG.max_len,
        'use_pseudo_label': CFG.use_pseudo,
        'mean_f1': float(np.mean(f1s)),
        'mean_threshold': float(np.mean(ths)),
        'folds': {str(k): v for k, v in results.items()},
    }
    with open(f'{CFG.output_dir}/config.json', 'w') as f:
        json.dump(cfg, f, indent=2)

    tokenizer.save_pretrained(CFG.output_dir)
    AutoConfig.from_pretrained(CFG.model_name).save_pretrained(CFG.output_dir)

    print(f'\nAll saved to {CFG.output_dir}/')
    print(f'  模型: model_fold0~4.pth')
    print(f'  設定: config.json')
    print(f'  Tokenizer: tokenizer files')
    print(f'\n訓練完成！您可以透過 Kaggle 右側的 "Data -> Output" 區塊打包下載模型權重。')