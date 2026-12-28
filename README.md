# 臨床病歷特徵擷取（NBME）

大三下「自然語言處理」期末專題，四人小組合作。給定一個臨床特徵，在醫學生撰寫的病歷中標出對應文字的位置。

題目來自 Kaggle 競賽 [NBME - Score Clinical Patient Notes](https://www.kaggle.com/competitions/nbme-score-clinical-patient-notes)，以字元層級的 micro F1 評分。

**最佳 Kaggle 成績：Private F1 0.85892、Public F1 0.85322（DeBERTa-v3-large + 偽標籤）**

## 目錄

- [任務說明](#任務說明)
- [資料](#資料)
- [方法](#方法)
- [結果](#結果)
- [結果分析](#結果分析)
- [專案結構](#專案結構)
- [執行方式](#執行方式)
- [限制與改進](#限制與改進)
- [參考資料](#參考資料)

## 任務說明

| | 內容 | 自編範例 |
|---|---|---|
| 輸入 | 臨床特徵 | `shortness of breath` |
| 輸入 | 病歷全文 | `Pt reports SOB for 2 days` |
| 輸出 | 對應文字的起訖位置 | `11 14`（即 `SOB`） |

主要難點：

- **寫法多樣**：difficulty breathing、SOB、dyspnea 都是同一個症狀
- **錯字與縮寫**：病歷由醫學生撰寫，常有拼字錯誤和自創縮寫
- **否定句**：看到關鍵字不代表病人有該症狀
- **答案很少**：多數 token 都不是答案，正負樣本極不平衡

## 資料

| 項目 | 數量 |
|---|---|
| 有標註的訓練資料 | 14,300 筆 |
| 其中有答案 | 9,901 筆（69.2%） |
| 其中沒有答案 | 4,399 筆（30.8%） |
| 病歷 | 42,146 份 |
| 臨床特徵 | 143 個 |
| 病例（case） | 10 個 |
| 病歷平均長度 | 約 818 字元 |

大部分病歷沒有標註，因此適合用來做 MLM 預訓練與偽標籤。

## 方法

### 1. 前處理

- 把字串格式的標註解析成起訖位置
- 病歷的換行統一換成空格，並維持字元長度，避免答案位置跑掉
- 特徵文字的連字號換成空格並轉為小寫

### 2. DeBERTa-v3-large

把特徵和病歷組成一組輸入，對病歷中的每個 token 預測是否屬於答案：

```
[CLS] 臨床特徵 [SEP] 病歷全文 [SEP] ──> DeBERTa ──> 最後 4 層加權融合 ──> 每個 token 的機率
```

- 用可學習的權重融合最後四層 hidden states
- 在驗證集搜尋最佳門檻，再把相鄰的 token 合併成答案區段

### 3. MLM 預訓練

先遮住病歷中 15% 的 token 讓模型還原，學習醫療縮寫與病歷寫法，再微調特徵擷取任務。

### 4. 偽標籤

1. 用已訓練的模型預測未標註的病歷
2. 只採用機率高於 0.85 的 token 作為偽標籤
3. 以真實資料 9：偽標籤 1 的比例混合訓練
4. 驗證集只使用真實標註
5. 用 v1 訓練出的模型重複一次，得到 v2

### 5. LLM 對照組

用提示詞讓 Llama 直接擷取原文，比較 zero-shot 與 few-shot：

- 透過 Groq API 使用 Llama 3.1 8B、Llama 3.3 70B
- 在 Kaggle 離線執行 Llama 3.2 1B、3B

## 結果

### Kaggle 提交成績

| 方法 | Private F1 | Public F1 |
|---|---|---|
| MLM 預訓練 + 微調 | 0.79769 | 0.79110 |
| 偽標籤 v1 | 0.85248 | 0.84704 |
| 偽標籤 v2（用 v1 的模型重新產生偽標籤） | **0.85892** | **0.85322** |

Kaggle 提交截圖（左為 Private、右為 Public），由上而下是 MLM、偽標籤 v1、偽標籤 v2：

![MLM 成績](docs/images/kaggle_mlm.png)

![偽標籤 v1 成績](docs/images/kaggle_pseudo_v1.png)

![偽標籤 v2 成績](docs/images/kaggle_pseudo_v2.png)

### LLM 小規模測試

隨機抽取 100 筆有答案的訓練資料；few-shot 使用 3 個範例。

| 模型 | 提示方式 | Precision | Recall | F1 |
|---|---|---|---|---|
| Llama 3.1 8B | Zero-shot | 0.2436 | 0.6397 | 0.3528 |
| Llama 3.1 8B | Few-shot | 0.2834 | 0.3441 | 0.3108 |
| Llama 3.3 70B | Zero-shot | 0.3954 | 0.8083 | 0.5310 |
| Llama 3.3 70B | Few-shot | 0.5135 | 0.6917 | **0.5894** |
| Llama 3.1 8B（改良提示 + 模糊比對） | Zero-shot | 0.4315 | 0.6224 | 0.5097 |
| Llama 3.1 8B（改良提示 + 模糊比對） | Few-shot | 0.3370 | 0.5676 | 0.4229 |

這張表和 Kaggle 成績使用不同資料，**不能直接比較**。

### 本機交叉驗證

`01_deberta_baseline` 的 5-fold 平均 F1 為 0.5833。這裡依病例分組，驗證時遇到的是訓練中沒看過的病例與特徵，比 Kaggle 測試的情境更難，因此數字低很多。

## 結果分析

- **偽標籤的進步最明顯**：Private F1 從 0.798 提升到 0.852，第二輪再提升到 0.859，未標註的病歷確實有幫助。
- **LLM 容易多抓**：Llama 的 recall 普遍高於 precision，常擷取過長或不相關的文字。
- **Few-shot 不一定有效**：70B 模型受惠於範例，8B 模型反而變差。
- **提示與後處理很重要**：8B 模型改良提示並加入模糊比對後，zero-shot F1 從 0.35 提升到 0.51。

## 專案結構

| 檔案 | 說明 |
|---|---|
| `notebooks/01_deberta_baseline.ipynb` | DeBERTa 基準模型 |
| `notebooks/02_deberta_mlm.ipynb` | MLM 預訓練與微調 |
| `notebooks/03_make_pseudo_labels.ipynb` | 產生偽標籤 |
| `notebooks/04_pseudo_label_inference.ipynb` | 多個 fold 平均後推論、產生提交檔 |
| `notebooks/05_llm_groq_zero_few_shot.ipynb` | Llama 3.1 / 3.3 實驗 |
| `notebooks/06_llama3.2_*.ipynb` | Llama 3.2 1B、3B 的 zero-shot 與 few-shot |
| `train_pseudo.py` | 偽標籤混合訓練（5-fold） |

## 執行方式

需要 GPU；原本在 Google Colab 與 Kaggle（T4 × 2）執行。

1. 安裝套件

   ```bash
   pip install -r requirements.txt
   ```

2. 到[競賽頁面](https://www.kaggle.com/competitions/nbme-score-clinical-patient-notes/data)同意規則並下載資料，放到：

   ```
   input/nbme_data/
   ├── train.csv
   ├── test.csv
   ├── features.csv
   └── patient_notes.csv
   ```

   在 Kaggle 執行 notebook 時，直接掛載競賽資料即可。

3. 依序執行：

   ```
   02 MLM 預訓練與微調 ──> 03 產生偽標籤 ──> train_pseudo.py ──> 04 推論
   ```

4. `train_pseudo.py` 會讀取 `input/pseudo_train_v4.csv`，請把步驟 03 的輸出放到這個位置，或修改 `CFG.pseudo_data_path`。

各 notebook 的資料與模型路徑是當時的環境，執行前請改成自己的路徑。

執行 `05` 前要設定 Groq API key，**不要直接寫在程式裡**：

```powershell
$env:GROQ_API_KEY = "你的 key"
```

競賽資料、病歷內容與模型權重都沒有收錄。

## 限制與改進

- 輸入上限為 512 tokens，過長的病歷會被截斷；可加入滑動視窗
- LLM 只測試 100 筆，而且都有答案，沒有評估「沒有答案」的情況
- 期末報告提到的 Multi-Sample Dropout 與 AWP，沒有包含在這份程式碼中
- 可以整合不同模型的預測，並針對各病例調整門檻

## 參考資料

- [NBME 第 1 名解法](https://www.kaggle.com/competitions/nbme-score-clinical-patient-notes/writeups/ryuichi-currypurin-1st-solution)
- [NBME 第 3 名解法：Meta Pseudo Labels](https://www.kaggle.com/competitions/nbme-score-clinical-patient-notes/writeups/lakecity-3rd-place-solution-meta-pseudo-labels-kno)
- [NBME Detailed EDA](https://www.kaggle.com/code/odins0n/nbme-detailed-eda)
- [NBME EDA + DeBERTa Train](https://www.kaggle.com/code/huchlatymon/nbme-eda-deberta-train-cv-0-85)
