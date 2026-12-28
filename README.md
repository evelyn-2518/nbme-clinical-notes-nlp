# 臨床病歷特徵擷取（NBME）

大三下「自然語言處理」期末專題，四人小組合作。題目是 Kaggle 競賽
[NBME - Score Clinical Patient Notes](https://www.kaggle.com/competitions/nbme-score-clinical-patient-notes)：
給定一個臨床特徵，在醫學生撰寫的病歷中標出對應文字的位置，以字元層級 micro F1 評分。

難點是同一症狀有多種寫法（例如 difficulty breathing、SOB、dyspnea），還有錯字、縮寫與否定句。

## 方法

1. **DeBERTa-v3-large**：把「特徵 + 病歷」一起輸入，對每個 token 判斷是否屬於答案；融合最後四層 hidden states，並搜尋最佳門檻
2. **MLM 預訓練**：先用未標註病歷做 15% 遮蔽的克漏字訓練，讓模型熟悉醫療用語
3. **偽標籤**：保留信心度高於 0.85 的預測，以真實 9：偽標籤 1 混合訓練
4. **LLM 對照組**：Llama 的 zero-shot 與 few-shot 擷取

## 結果

Kaggle 提交成績：

| 方法 | Private F1 | Public F1 |
|---|---|---|
| MLM | 0.79769 | 0.79110 |
| 偽標籤（v1） | **0.85892** | **0.85322** |

LLM 對照組的數據保留在 `notebooks/05_llm_groq_zero_few_shot.ipynb`。
它只用 100 筆有標註的樣本測試，和上表的評估方式不同，不能直接比較。

## 檔案

| 檔案 | 說明 |
|---|---|
| `notebooks/01`～`02` | DeBERTa baseline、MLM 預訓練與微調 |
| `notebooks/03`～`04` | 產生偽標籤、推論與提交 |
| `notebooks/05`～`06` | LLM zero-shot / few-shot |
| `train_pseudo.py` | 偽標籤混合訓練（5-fold） |

## 執行方式

1. `pip install -r requirements.txt`，需要 GPU
2. 到競賽頁面同意規則並下載資料，放到 `input/nbme_data/`；在 Kaggle 執行 notebook 時直接掛載競賽資料
3. 執行 `05` 前先設定環境變數 `GROQ_API_KEY`

競賽資料、病歷內容與模型權重都沒有收錄。
