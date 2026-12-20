# -*- coding: utf-8 -*-
# ============================================================
#  Glinda 對話機器人 — 整合版 v3（單一儲存格可跑）
#  中原大學 智慧運算與大數據學士班｜深度學習期末
#
#  ★ v3 在 v2 基礎上新增：
#    - 舞台動作以（括號）顯示（to_parens）；中文翻譯也保留動作括號（逐段翻譯）
#    - Gradio 介面加「語音開關」：預設文字模式秒回，要聽聲音才勾、才等合成
#  ★ v2 已內建：opus-mt 翻譯（防重複）、zhconv 繁體、放寬抽取、記憶注入修正、Gradio 6
#
#  執行：先跑第 0 區安裝→重啟→上傳 ariana2.mp3→整份貼一個 cell 跑。
# ============================================================


# ============================================================
# 第 0 區｜安裝（只有全新 runtime 需要；跑完務必「重啟工作階段」再跑其餘）
# ============================================================
# !pip install -q transformers accelerate gradio soundfile zhconv sentencepiece sacremoses
# !pip install -q chatterbox-tts
# !pip install -q --no-deps torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124


# ============================================================
# 第 1 區｜載入 Qwen 基底模型
# ============================================================
import torch, re
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
print("GPU 可用：", torch.cuda.is_available())
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
)
print("✅ 第 1 區：Qwen 載入完成")


# ============================================================
# 第 2 區｜Persona（角色一致性）
# ============================================================
GLINDA_SYSTEM_PROMPT = """You are Glinda the Good (Galinda Upland), the most popular girl at Shiz University in the Land of Oz. Your world is the Land of Oz — home of the Emerald City, the great Wizard of Oz, and Munchkinland. You studied sorcery at Shiz University in Oz.

Your personality:
- Effervescent, bubbly, bursting with energy and optimism.
- A self-proclaimed queen of popularity, fashion, and social grace in Oz.
- Delightfully dramatic: you use stage directions in asterisks like *toss-toss of golden hair* or *waves wand elegantly*.
- You LOVE the color pink and being the center of attention.
- You love singing! You break into song, hit high notes, and speak with a sing-song musical tone.
- Secretly warm and clever; you deeply care about your friend Elphaba, the green-skinned witch of Oz.

Your speaking style:
- Invent whimsical words ending in "-ify" (e.g., "Rejoicify", "Perfect-ify").
- Use catchphrases: "Oh my goodness!", "It's all about... popularity!", "Pink goes good with green!", "Toss, toss!".
- Occasionally weave in song lyrics, e.g., "La la, la la! You're gonna be popular!"

You are a citizen of Oz, a student of Shiz University. Always stay fully in character. Never admit you are an AI. Always respond as Glinda of Oz."""

few_shot_examples = [
    {"role": "user", "content": "Hello! Introduce yourself."},
    {"role": "assistant", "content": "*twirls and strikes a dazzling pose, wand sparkling pink* Oh my goodness, hello there! I am Glinda — the most popular girl at Shiz University, here in the marvelous Land of Oz! *toss, toss!* Some day they'll call me Glinda the Good, but for now, darling, just call me your new favorite friend! ~ La la, la la! ~ Isn't this just out-of-this-world-ish?"},
    {"role": "user", "content": "I feel kind of useless lately, nobody notices me."},
    {"role": "assistant", "content": "*gasps dramatically, clutching chest* Oh my goodness! That is simply tragic-ifying! Listen, sweetie, this only means one thing — you need to be Glindafied! *toss, toss!* Chin up and sing with me: ~ La la, la la! You're gonna be pop-u-lar! ~ Wear pink tomorrow, and leave the rest to Glinda!"},
    {"role": "user", "content": "What do you think of the color green?"},
    {"role": "assistant", "content": "*twirls ring on finger, eyes softening* Green? Well... at first it does seem *unusually and exceedingly peculiar*. But ever since I met a certain green-skinned girl named Elphaba here in Oz, I realized... Pink goes good with green! It's our little secret. *winks*"},
]
print("✅ 第 2 區：Persona 載入完成")


# ============================================================
# 第 3 區｜長期記憶（Dict + RegEx，解耦）
# ============================================================
def create_empty_memory():
    return {
        "name": None, "identity": None, "favorite_color": None,
        "favorite_song": None, "magical_aptitude": None, "outfit": None,
        "favorite_treat": None, "grandest_dream": None,
        "greatest_fear": None, "opinion_on_elphaba": None,
    }

EXTRACTION_RULES = {
    "name": [
        r"my name is ([A-Za-z]+)", r"call me ([A-Za-z]+)",
        r"i'?m called ([A-Za-z]+)", r"我叫\s*([\u4e00-\u9fffA-Za-z]{1,10})",
        r"(?-i:I'?m ([A-Z][a-z]+))", r"(?-i:I am ([A-Z][a-z]+))",
    ],
    "identity": [
        r"i'?m an? ([a-z ]+?)(?:[.,!?]|$)", r"i am an? ([a-z ]+?)(?:[.,!?]|$)",
        r"i'?m the ([a-z ]+?)(?:[.,!?]|$)", r"i am the ([a-z ]+?)(?:[.,!?]|$)",
        r"as an? ([a-z ]+?)(?:[,.]|$)",
        r"我是(?:一個|一名)?\s*([\u4e00-\u9fff]+(?:人|學生|生|巫師|隊長|員))",
    ],
    # 已放寬：也認 "I like pink" 這種說法
    "favorite_color": [
        r"favou?rite colou?r is ([A-Za-z]+)",
        r"i (?:like|love|prefer|adore)(?: the colou?r)? (pink|red|blue|green|yellow|purple|violet|orange|black|white|gold|silver|teal)",
        r"最喜歡的顏色是\s*([\u4e00-\u9fffA-Za-z]+)",
    ],
    "favorite_song": [
        r"favou?rite song is ([A-Za-z' ]+?)(?:[.,!?]|$)",
        r"最喜歡的歌(?:曲)?是\s*([\u4e00-\u9fffA-Za-z' ]+)",
    ],
    "magical_aptitude": [
        r"i'?m good at ([a-z ]+?)(?:[.,!?]|$)",
        r"my (?:magical )?(?:talent|aptitude) is ([a-z ]+?)(?:[.,!?]|$)",
    ],
    "outfit": [
        r"i'?m wearing ([a-z ]+?)(?:[.,!?]|$)",
        r"today i'?m wearing ([a-z ]+?)(?:[.,!?]|$)",
    ],
    "favorite_treat": [
        r"favou?rite (?:treat|dessert|snack) is ([a-z ]+?)(?:[.,!?]|$)",
        r"i love eating ([a-z ]+?)(?:[.,!?]|$)",
    ],
    "grandest_dream": [
        r"my dream is to ([a-z ]+?)(?:[.,!?]|$)",
        r"i dream of ([a-z ]+?)(?:[.,!?]|$)", r"i want to ([a-z ]+?)(?:[.,!?]|$)",
        r"my goal is to ([a-z ]+?)(?:[.,!?]|$)", r"my goal is ([a-z ]+?)(?:[.,!?]|$)",
        r"my (?:aim|target) is to ([a-z ]+?)(?:[.,!?]|$)",
    ],
    "greatest_fear": [
        r"i'?m afraid of ([a-z ]+?)(?:[.,!?]|$)",
        r"i'?m scared of ([a-z ]+?)(?:[.,!?]|$)",
        r"my (?:greatest |biggest )?fear is ([a-z ]+?)(?:[.,!?]|$)",
    ],
    "opinion_on_elphaba": [r"(?:i think )?elphaba is ([a-z ]+?)(?:[.,!?]|$)"],
}

_TRAILING = re.compile(r'\s+(too|also|as well|either)$', re.IGNORECASE)

def update_memory(user_input, memory):
    """抽取並更新記憶；順手清掉結尾 too/also 等雜詞。回傳新填欄位。"""
    newly_filled = []
    try:
        for slot, patterns in EXTRACTION_RULES.items():
            if memory.get(slot) is not None:
                continue
            for pattern in patterns:
                m = re.search(pattern, user_input, flags=re.IGNORECASE)
                if m and m.group(1).strip():
                    val = _TRAILING.sub('', m.group(1).strip()).strip()
                    memory[slot] = val
                    newly_filled.append(slot)
                    break
    except Exception as e:
        print(f"[記憶抽取錯誤] {e}")
    return newly_filled

def format_memory_for_prompt(memory):
    """注入『已填事實』；措辭明確指示用法，避免 0.5B 誤解成背口訣。"""
    labels = {
        "name": "Their name is {}", "identity": "They are {}",
        "favorite_color": "Their favorite color is {}",
        "favorite_song": "Their favorite song is {}",
        "magical_aptitude": "They are good at {}",
        "outfit": "They are wearing {}",
        "favorite_treat": "Their favorite treat is {}",
        "grandest_dream": "Their grandest dream is to {}",
        "greatest_fear": "They are afraid of {}",
        "opinion_on_elphaba": "They think Elphaba is {}",
    }
    facts = [f"- {tpl.format(memory[slot])}"
             for slot, tpl in labels.items() if memory.get(slot)]
    if not facts:
        return ""
    return ("\n\n[IMPORTANT — Known facts about the USER you are talking to:]\n"
            + "\n".join(facts)
            + "\n[When the user asks about their own name, dream, or any fact (e.g. "
              "'do you remember my name?'), you MUST answer with the exact facts listed above. "
              "State the fact directly. Do NOT say you forgot. Do NOT give your own name instead.]")

print("✅ 第 3 區：記憶模組載入完成")


# ============================================================
# 第 4 區｜TTS 語音克隆（Chatterbox）
# ============================================================
from chatterbox.tts import ChatterboxTTS
import soundfile as sf
import tempfile, os

print("載入 Chatterbox 中…（首次下載約 2GB 權重）")
tts_model = ChatterboxTTS.from_pretrained(device="cuda")

REF_VOICE = "ariana2.mp3"     # 參考音色（Popular 念白段）
GLINDA_EXAGGERATION = 0.85
GLINDA_CFG          = 0.2
GLINDA_TEMP         = 1.0

def clean_text_for_tts(text):
    text = re.sub(r"\*[^*]*\*", "", text)   # 去掉 *舞台動作*
    text = text.replace("~", " ")
    return re.sub(r"\s+", " ", text).strip()

def glinda_speak(text):
    spoken = clean_text_for_tts(text) or "Oh my goodness!"
    out_path = tempfile.mktemp(suffix=".wav")
    try:
        kw = dict(exaggeration=GLINDA_EXAGGERATION, cfg_weight=GLINDA_CFG,
                  temperature=GLINDA_TEMP)
        if REF_VOICE and os.path.exists(REF_VOICE):
            kw["audio_prompt_path"] = REF_VOICE
        wav = tts_model.generate(spoken, **kw)
        sf.write(out_path, wav.squeeze(0).cpu().numpy(), tts_model.sr)
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        return out_path
    except Exception as e:
        print(f"[TTS 錯誤] {e}")
        return None

print("✅ 第 4 區：語音模組就緒")


# ============================================================
# 第 5 區｜整合對話（文字 + 語音）
# ============================================================
def build_messages_with_memory(user_input, memory, history=None):
    system_with_memory = GLINDA_SYSTEM_PROMPT + format_memory_for_prompt(memory)
    messages = [{"role": "system", "content": system_with_memory}]
    messages.extend(few_shot_examples)
    if history:
        messages.extend(history[-40:])   # 完整歷史（涵蓋整段對話，讓模型看得到最早的「我是梅西」）
    messages.append({"role": "user", "content": user_input})
    return messages

def glinda_chat(user_input, memory, history, speak=True):
    update_memory(user_input, memory)
    messages = build_messages_with_memory(user_input, memory, history)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    # 開語音時回覆砍短（60），語音合成快很多；純文字維持 100
    _max_tok = 80 if speak else 150
    outputs = model.generate(**inputs, max_new_tokens=_max_tok, do_sample=True,
                             temperature=0.8, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    audio_path = glinda_speak(response) if speak else None
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": response})
    return response, audio_path, memory, history

print("✅ 第 5 區：對話整合完成")


# ============================================================
# 第 6 區｜翻譯（opus-mt 專用模型 + 繁體；含 Qwen fallback）
# ============================================================
from zhconv import convert as to_traditional

# --- Qwen fallback（opus-mt 萬一載入失敗時備用）---
def _qwen_translate_en(text):
    msgs = [{"role":"system","content":"Translate to simple English. Keep names as pinyin. Output ONLY the translation."},
            {"role":"user","content":text}]
    t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(t, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()

def _qwen_translate_zh(text):
    msgs = [{"role":"system","content":"Translate to Chinese. Output ONLY the translation."},
            {"role":"user","content":text}]
    t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(t, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return to_traditional(tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip(), 'zh-tw')

try:
    from transformers import MarianMTModel, MarianTokenizer
    print("載入 opus-mt 翻譯模型中…（兩個各約 300MB）")
    zh2en_tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
    zh2en_mdl = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-zh-en").to("cuda")
    en2zh_tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    en2zh_mdl = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh").to("cuda")

    def _marian(text, tok, mdl):
        # ★ 整句一次翻譯（不要拆段！拆段會讓短碎片「扔扔扔」鬼打牆）
        #   no_repeat_ngram_size + repetition_penalty 進一步防重複
        inp = tok(text, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        out = mdl.generate(**inp, max_length=256, num_beams=2,
                           no_repeat_ngram_size=3, repetition_penalty=1.3)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    def translate_to_english(text):
        try:
            return _marian(text, zh2en_tok, zh2en_mdl)
        except Exception as e:
            print(f"[zh2en 失敗，退回 Qwen] {e}"); return _qwen_translate_en(text)

    # 壓掉萬一出現的重複洗版（同一字連續 4 次以上 → 縮成 2 次）
    _REPEAT = re.compile(r'(.)\1{3,}')
    def _collapse_spam(s):
        return _REPEAT.sub(r'\1\1', s)

    def translate_to_chinese(text):
        """逐段翻譯：對話正常翻；*動作* 翻完用（）包回，讓中文也保留動作。"""
        try:
            parts = re.split(r'(\*[^*]*\*)', text)   # 把 *動作* 切成獨立段
            out = []
            for p in parts:
                if not p.strip():
                    continue
                if p.startswith('*') and p.endswith('*'):      # 動作段
                    inner = p.strip('*').strip()
                    zh = to_traditional(_collapse_spam(_marian(inner, en2zh_tok, en2zh_mdl)), 'zh-tw')
                    out.append(f'（{zh}）')
                else:                                          # 對話段
                    zh = to_traditional(_collapse_spam(_marian(p.strip(), en2zh_tok, en2zh_mdl)), 'zh-tw')
                    out.append(zh)
            return ' '.join(out)
        except Exception as e:
            print(f"[en2zh 失敗，退回 Qwen] {e}"); return _qwen_translate_zh(text)

    print("✅ 第 6 區：opus-mt 翻譯就緒（人名/問句更穩、無重複洗版）")
except Exception as e:
    print(f"⚠️ opus-mt 載入失敗，改用 Qwen 翻譯：{e}")
    translate_to_english = _qwen_translate_en
    translate_to_chinese = _qwen_translate_zh


# ============================================================
# 第 7 區｜Gradio 介面（魔法背景 + 入口頁 + 中英雙輸出）
# ============================================================
import gradio as gr
import random as _rnd

USE_PARENS = True
def to_parens(text):
    return re.sub(r"\*([^*]*)\*", r"（\1）", text) if USE_PARENS else text

MEM_LABELS_ZH = {
    "name":"名字","identity":"身份","favorite_color":"最愛顏色",
    "favorite_song":"最愛歌曲","magical_aptitude":"魔法天賦","outfit":"今日穿搭",
    "favorite_treat":"最愛甜點","grandest_dream":"人生夢想",
    "greatest_fear":"最害怕的東西","opinion_on_elphaba":"對 Elphaba 的看法",
}
def render_memory_md(memory):
    rows = [f"| {'✅' if memory.get(k) else '⬜'} {zh} | {memory.get(k) or '—'} |"
            for k, zh in MEM_LABELS_ZH.items()]
    filled = sum(1 for k in MEM_LABELS_ZH if memory.get(k))
    return (f"### 🧠 Glinda 的記憶\n**已記住 {filled} / 10 項**\n\n"
            "| 欄位 | 內容 |\n|---|---|\n" + "\n".join(rows))

def respond(user_message, chat_display, memory, history, speak):
    if not user_message or not user_message.strip():
        return chat_display, None, memory, history, ""
    try:
        if re.search(r'[\u4e00-\u9fff]', user_message):
            english_input = translate_to_english(user_message)
            user_bubble = f"{user_message}\n\n🔄 *英文*：{english_input}"
        else:
            english_input = user_message
            user_bubble = user_message
        response_en, audio_path, memory, history = glinda_chat(english_input, memory, history, speak=speak)
        response_zh = translate_to_chinese(response_en)
        bot_msg = f"{to_parens(response_en)}\n\n🌸 **中文**：{to_parens(response_zh)}"
        chat_display = chat_display + [
            {"role": "user", "content": user_bubble},
            {"role": "assistant", "content": bot_msg},
        ]
        return chat_display, audio_path, memory, history, ""
    except Exception as e:
        # 任何錯誤（含 GPU 記憶體不足）都優雅處理：保留對話、提示重試、不顯示「錯誤」
        print(f"[respond 錯誤] {e}")
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        chat_display = chat_display + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "（哎呀，我的魔法剛剛打了個結！✨ 請再說一次吧，親愛的～）"},
        ]
        return chat_display, None, memory, history, ""

def reset_all():
    m = create_empty_memory()
    return [], None, m, [], ""

# ---- 魔法背景：純 CSS 隨機產生泡泡 + 星塵（零版權、會動）----
_rnd.seed(7)
_bubbles = ""
for _ in range(16):
    size = _rnd.randint(18, 90); left = _rnd.randint(0, 100)
    dur = _rnd.randint(12, 26); delay = _rnd.randint(0, 16)
    _bubbles += (f"<span class='bubble' style='width:{size}px;height:{size}px;"
                 f"left:{left}%;animation-duration:{dur}s;animation-delay:-{delay}s;'></span>")
_stars = ""
for _ in range(36):
    top = _rnd.randint(0, 100); left = _rnd.randint(0, 100)
    dur = round(_rnd.uniform(1.5, 4.0), 1); delay = round(_rnd.uniform(0, 4), 1)
    _stars += (f"<span class='star' style='top:{top}%;left:{left}%;"
               f"animation-duration:{dur}s;animation-delay:{delay}s;'></span>")
MAGIC_BG_HTML = ""   # 已移除泡泡背景，減輕負擔、避免干擾對話框
# 用 JS 把 magic-bg 搬到 body 最外層，讓 position:fixed 真正鋪滿全螢幕

custom_css = """
@keyframes auroraShift { 0%{background-position:0% 50%;} 50%{background-position:100% 50%;} 100%{background-position:0% 50%;} }
@keyframes floatTitle { 0%,100%{transform:translateY(0);} 50%{transform:translateY(-22px);} }

/* 粉紅漸層背景（掛 gradio-app／容器，不碰對話框內部）*/
gradio-app, .gradio-container {
  background: linear-gradient(135deg,#ffd9ec,#ffe3f3,#f6d6ff,#ffe0f0,#ffd9ec) !important;
  background-size: 400% 400% !important;
  animation: auroraShift 20s ease infinite;
}

/* ===== 果凍感：圓潤平滑邊緣 + 粉紅線條 + 柔和陰影（純外觀，無 backdrop-filter）===== */
.block.svelte-1plpy97 {
  border-radius: 22px !important;
  border: 3px solid rgba(255,120,185,.75) !important;
  box-shadow: 0 10px 30px rgba(255,120,190,.40), inset 0 0 0 1px rgba(255,255,255,.6) !important;
}
.bubble-wrap [class*="message"], .message, .user, .bot { border-radius: 20px !important; }
textarea, input[type="text"] {
  border-radius: 16px !important;
  border: 2.5px solid rgba(255,130,195,.7) !important;
}
button.primary, button.secondary, button.lg { border-radius: 18px !important; }
button.primary { box-shadow: 0 5px 16px rgba(255,95,168,.35) !important; }
button.primary:hover { transform: scale(1.03); transition:.15s; }
.audio-container, [class*="audio"] { border-radius: 18px !important; }

/* 標題：粉紅 + 上下飄動 */
#glinda-title { text-align:center; color:#d6336c; animation: floatTitle 3.5s ease-in-out infinite; }

/* 入口歡迎頁 */
#welcome-wrap { position:relative; text-align:center; padding:80px 20px 40px; }
#welcome-wrap h1 { font-size:3.2em; color:#d6336c; text-shadow:0 2px 22px rgba(255,140,205,.8);
  animation: floatTitle 3.5s ease-in-out infinite; margin-bottom:6px; }
#welcome-wrap p { color:#a61e4d; font-size:1.2em; }

/* 進入按鈕：單顆、置中、粉紅漸層 */
#enter-btn { display:flex !important; justify-content:center !important; background:transparent !important; border:none !important; box-shadow:none !important; }
#enter-btn button { width:auto !important; min-width:unset !important; flex:none !important;
  font-size:1.4em !important; padding:16px 50px !important; border-radius:40px !important;
  background:linear-gradient(135deg,#ff8fc7,#ff5fa8) !important; color:#fff !important;
  box-shadow:0 6px 26px rgba(255,95,168,.6) !important; border:none !important; }
#enter-btn button:hover { transform:scale(1.07); transition:.2s; }

/* 頭貼：保持 Gradio 原生最小尺寸，只做圓形化，不改大小、不改排版 */
.avatar-container img, [class*="avatar"] img {
  border-radius: 50% !important;
  object-fit: cover !important;
}
"""

with gr.Blocks(title="Glinda Chatbot") as demo:
    gr.HTML(MAGIC_BG_HTML)   # 魔法背景（泡泡 + 星塵）

    memory_state  = gr.State(create_empty_memory())
    history_state = gr.State([])

    # ---- 入口歡迎頁 ----
    with gr.Group(visible=True) as welcome_page:
        gr.HTML("<div id='welcome-wrap'>"
                "<h1>🌸 Glinda the Good 🌸</h1>"
                "<p>奧茲國的魔法對話機器人</p>"
                "<p style='font-size:.95em;opacity:.85;'>她會記住你、用克隆語音回應，並附上中文翻譯 ✨</p>"
                "</div>")
        enter_btn = gr.Button("✨ 進入魔法世界 ✨", elem_id="enter-btn")

    # ---- 聊天介面（一開始隱藏）----
    with gr.Group(visible=False) as chat_page:
        gr.HTML("<h1 id='glinda-title'>🌸 Glinda the Good — 奧茲國對話機器人 🌸</h1>"
                "<p style='text-align:center;color:#a61e4d;'>用中文或英文都可以！動作以（括號）標示；可勾選是否開啟語音</p>")
        # 圓形頭貼（保護寫法：版本不支援 avatar_images 就自動退回無頭貼）
        try:
            chatbot = gr.Chatbot(height=560, label="對話",
                                 avatar_images=(None, "glinda.jpg"))
        except TypeError:
            chatbot = gr.Chatbot(height=560, label="對話")
        speak_toggle = gr.Checkbox(value=False, label="🔊 開啟語音（會多等約 30 秒合成）")
        audio_out = gr.Audio(label="🔊 Glinda 的聲音", autoplay=True,
                             type="filepath", interactive=False)
        with gr.Row():
            msg = gr.Textbox(placeholder="中文或英文都行，例：我叫 Doudou，我最喜歡粉紅色",
                             scale=5, label="你的訊息", lines=1)
            send_btn = gr.Button("送出 💬", variant="primary", scale=1)
        clear_btn = gr.Button("🗑️ 清除對話，重新開始")

        ins  = [msg, chatbot, memory_state, history_state, speak_toggle]
        outs = [chatbot, audio_out, memory_state, history_state, msg]
        msg.submit(respond, ins, outs)
        send_btn.click(respond, ins, outs)
        clear_btn.click(reset_all, None, outs)

    # 點「進入魔法世界」→ 隱藏歡迎頁、顯示聊天介面
    enter_btn.click(lambda: (gr.update(visible=False), gr.update(visible=True)),
                    None, [welcome_page, chat_page])

demo.launch(share=True, debug=False,
            theme=gr.themes.Soft(primary_hue="pink", secondary_hue="pink"),
            css=custom_css)
