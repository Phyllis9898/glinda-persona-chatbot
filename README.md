# 🌸 Glinda Persona Chatbot｜Glinda 風格對話機器人與記憶系統優化

> A **persona-consistent conversational agent** built on a tiny 0.5B language model, featuring a decoupled long-term memory architecture, zero-shot voice cloning, and a bilingual (Chinese ↔ English) interface.
>
> 以僅 **0.5B 參數的小型語言模型** 打造、具備長期記憶、零樣本語音克隆與中英雙語介面的角色對話機器人。

**中原大學 智慧運算與大數據學士班｜深度學習期末專題**
Author / 作者：龔昱昇 (Yu-Sheng Kung) ｜ Chung Yuan Christian University

---

## 📖 Overview｜專題簡介

This project explores a core research question: **Without relying on large commercial APIs, can a tiny locally-run model (Qwen2.5-0.5B) maintain a consistent persona *and* long-term memory?**

本專題探討一個核心問題：**在不依賴大型商用 API 的前提下，僅用本地端的小型模型（Qwen2.5-0.5B），能否同時維持角色一致性與長期記憶能力？**

角色原型選用音樂劇《Wicked》的主角 Glinda（葛琳達）——她浮誇、戲劇化、充滿歌唱感的鮮明人設，最能凸顯角色一致性與語音克隆的表現力。

---

## ✨ Key Features｜五大模組

| # | Module | 說明 |
|---|---|---|
| 1 | **Persona Consistency** | Qwen2.5-0.5B-Instruct；以正面高密度重複奧茲世界觀鎖定角色，避免小模型的否定句失效問題 |
| 2 | **Long-term Memory (core)** | 10 槽位結構化 Dict，採「Store → Extract (RegEx) → Inject」**記憶與生成解耦**設計 |
| 3 | **Voice Cloning** | Chatterbox 零樣本語音克隆，賦予角色戲劇化的歌唱式音色 |
| 4 | **Bilingual Interface** | 中文輸入 → 翻英處理 → 中英雙輸出（opus-mt + zhconv） |
| 5 | **Local Inference** | 全程於本機 NVIDIA GPU 推論，不依賴雲端 API |

---

## 🔬 Core Finding｜核心研究發現

我們將系統拆成兩個獨立指標評估，以區分「記憶有沒有存進去」與「模型有沒有把事實講出來」：

| 指標 | 有記憶 Dict | 純對話歷史 |
|---|---|---|
| **記憶層準確率**（直接驗 Dict） | **100%** | N/A |
| **端到端回憶率**（模型有無正確回答） | 60% | 40% |

**結論：記憶儲存層 100% 可靠，系統瓶頸在 0.5B 的生成層，而非記憶架構。** 換更大的模型即可逼近上限。這項「記憶層 vs 生成層」的拆解，是本專題最重要的學術貢獻。

> ⚠️ 樣本數偏小，呈現的是正向趨勢。

---

## 🛠️ Tech Stack｜技術棧

`Python` · `PyTorch` · `Transformers` · `Qwen2.5-0.5B-Instruct` · `Chatterbox TTS` · `Helsinki-NLP opus-mt` · `Gradio` · `zhconv`

---

## 🚀 How to Run｜如何執行

```bash
# 1. 啟用虛擬環境
glinda_env\Scripts\activate

# 2. 安裝套件（首次）
pip install chatterbox-tts transformers accelerate gradio soundfile zhconv sentencepiece sacremoses
pip install --force-reinstall torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "numpy<2.0" --force-reinstall

# 3. 執行
python glinda_chatbot_v3.py
```

開啟瀏覽器 `http://127.0.0.1:7860` 即可對話。

> 💡 語音克隆需提供參考音色檔；若未提供，程式會自動退回內建聲音，仍可正常執行。

---

## 📂 Repository Structure｜檔案結構

```
.
├── glinda_chatbot_v3.py   # 主程式（Persona + 記憶 + 語音 + 雙語介面）
├── glinda.jpg             # 角色頭貼
└── README.md
```

---

## 📝 Notes｜備註

本專題為課程作業之學術研究與技術展示，不作任何商業用途。
