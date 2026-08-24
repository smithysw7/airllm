# -*- coding: utf-8 -*-
"""
AirLLM 中文网页聊天界面
========================
基于本项目（AirLLM）的推理代码 (air_llm/airllm) + Gradio 新增的一个傻瓜式网页聊天界面。
AirLLM 原本只提供 Python API，没有图形界面；本文件为其补充了一个浏览器可用的 UI。
目标用户：无技术背景，不想碰命令行。

用法（开发机）：
    .venv\Scripts\python.exe app.py
然后浏览器打开 http://localhost:7860

功能：
    1. 从下拉菜单选想用的模型（如 Qwen3.8-27B / Kimi K3 / DeepSeek-V3 …）
    2. 点「下载选中模型」—— 把大模型文件拉到本地（几十 GB，按需点击，不自动下载）
    3. 点「加载并启动」—— 把模型装进显存
    4. 在下方面板像聊天一样提问

注意：
    - 模型文件默认放在 D:\airllm_models 下，请确认该盘有足够空间。
    - 本界面只负责“程序”，不自动下载模型；下载由上面的按钮触发。
"""

import os
import sys

# 项目根目录（用于定位本仓库内的 air_llm 包与默认模型目录）
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 0. 路径与缓存目录（在 import torch 之前设置 HF_HOME，控制模型下载位置） ----
# 模型文件存放位置（默认放在项目同级目录下的 airllm_models 文件夹，避免占满系统盘）。
# 想换盘/换目录，启动前设置环境变量 AIRLLM_MODELS_ROOT 即可，例如：
#   Windows:  set AIRLLM_MODELS_ROOT=E:\my_models
#   macOS/Linux:  export AIRLLM_MODELS_ROOT=/data/my_models
MODELS_ROOT = os.environ.get("AIRLLM_MODELS_ROOT", os.path.join(PROJECT_DIR, "airllm_models"))
os.makedirs(MODELS_ROOT, exist_ok=True)
# HuggingFace 缓存（模型原始文件会先下到这里，再被 airllm 分层）
os.environ.setdefault("HF_HOME", os.path.join(MODELS_ROOT, ".cache"))

# 把项目本体的 air_llm 包加进搜索路径（让界面直接用仓库内的推理代码，而非 pip 安装的版本）
AIRLLM_PKG_DIR = os.path.join(PROJECT_DIR, "air_llm")
if AIRLLM_PKG_DIR not in sys.path:
    sys.path.insert(0, AIRLLM_PKG_DIR)

import gradio as gr

# ---- 可选模型清单（airllm 支持的主流模型，用户下载/加载时从中选） ----
# 结构: 显示名 -> HuggingFace 仓库 ID
MODEL_CHOICES = {
    "Qwen3.8-27B（27B，运行时约 3.3GB 显存，推荐）": "Qwen/Qwen3.8-27B",
    "Qwen3-32B（32B，约 2GB 显存）": "Qwen/Qwen3-32B",
    "Qwen3-235B（235B MoE，约 3GB 显存）": "Qwen/Qwen3-235B-A22B",
    "DeepSeek-V3（671B，约 12GB 显存）": "deepseek-ai/DeepSeek-V3",
    "Llama-3.1-405B（405B，约 8GB 显存）": "meta-llama/Llama-3.1-405B",
    "Kimi K3（2.8T，约 3.7GB 显存）": "moonshotai/Kimi-K3",
    "Phi-4（14B）": "microsoft/phi-4",
    "Gemma-2-27B（27B）": "google/gemma-2-27b-it",
}
DEFAULT_LABEL = "Qwen3.8-27B（27B，运行时约 3.3GB 显存，推荐）"

# 特殊模型的额外依赖提示
SPECIAL_NOTE = {
    "moonshotai/Kimi-K3": "Kimi K3 额外需要：pip install compressed-tensors flash-attn，且需 CUDA12 版 torch。",
    "deepseek-ai/DeepSeek-V3": "DeepSeek-V3 为 671B MoE，文件很大（数百 GB），下载前请确认硬盘空间。",
}

# ---- 全局状态 ----
MODEL = None                # airllm 的 AutoModel 实例
MODEL_LOADING = False       # 是否正在加载（防止重复点击）
DOWNLOAD_CANCEL = False     # 取消下载标志
MODEL_REPO_ID = None       # 当前加载的模型 ID（供 chat 读取原生上下文）
# 小白不用管的默认值（隐藏，不出现在界面上）
DEFAULT_MAX_NEW_TOKENS = 4096   # 每次回答最多生成的长度，够写代码


def get_native_context(model_id: str) -> int:
    """读取模型原生上下文长度（config 里的 max_position_embeddings）。
    读不到时回退到一个稳妥的默认值 32768。"""
    try:
        from transformers import AutoConfig
        try:
            cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True,
                                             local_files_only=True)
        except Exception:
            cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        for obj in (cfg, getattr(cfg, "text_config", None)):
            if obj is None:
                continue
            val = getattr(obj, "max_position_embeddings", None)
            if val:
                return int(val)
    except Exception:
        pass
    return 32768


def resolve_local_path(model_id: str) -> str:
    """把 HF repo id 转换成本地缓存路径（如果已下载）。未下载则返回原始 id（让 airllm 去下载）。"""
    safe = model_id.replace("/", "--")
    cand = os.path.join(MODELS_ROOT, ".cache", "hub", f"models--{safe}")
    if os.path.isdir(cand):
        return cand
    return model_id


def download_model(label: str, progress=gr.Progress()):
    """下载选中的模型文件到本地（仅权重，不装显存）。支持进度显示与取消。
    下载完成后会自动触发加载。"""
    global DOWNLOAD_CANCEL
    DOWNLOAD_CANCEL = False
    model_id = MODEL_CHOICES.get(label, label)
    try:
        from huggingface_hub import HfApi, hf_hub_download
        note = SPECIAL_NOTE.get(model_id, "")

        # 先列出仓库所有文件，逐个下载以显示进度并支持取消
        api = HfApi()
        files = api.model_info(model_id, files_metadata=True).siblings
        total = len(files)
        progress(0, desc=f"准备下载 {model_id}（共 {total} 个文件，可能几十 GB）…")
        done = 0
        for f in files:
            if DOWNLOAD_CANCEL:
                return ("🛑 已取消下载。\n已下载的部分会保留在缓存中，"
                        "下次点下载会接着来。"), gr.update(interactive=True), gr.update(interactive=True, value=model_id)
            # 跳过文档类小文件
            if f.rfilename.endswith((".md", ".txt")) or f.rfilename.startswith("docs/"):
                done += 1
                continue
            hf_hub_download(
                repo_id=model_id,
                filename=f.rfilename,
                local_dir=None,
                local_dir_use_symlinks=False,
            )
            done += 1
            progress(done / total, desc=f"下载中 {done}/{total}：{f.rfilename}")

        gb = get_model_size_gb(model_id)
        msg = (f"✅ 下载完成！\n模型 ID：{model_id}\n占用空间：约 {gb:.1f} GB\n\n正在自动加载模型，请稍候…")
        # 下载完自动触发加载：返回后由前端接力调用 load
        return msg, gr.update(interactive=False), gr.update(interactive=False, value=model_id)
    except Exception as e:
        return (f"❌ 下载失败：{e}\n\n常见原因：\n1) 网络中断；\n"
                "2) 该模型需要 HuggingFace 登录 token（gated 模型），"
                "可在 run.bat 里设置 HF_TOKEN 后重试。"), gr.update(interactive=True), gr.update(interactive=True, value=model_id)


def get_model_size_gb(model_id: str) -> float:
    """估算已下载模型占用（遍历本地缓存）。"""
    try:
        import huggingface_hub as hh
        path = hh.snapshot_download(model_id, local_dir=None, local_dir_use_symlinks=False,
                                    allow_patterns=["*.safetensors", "*.bin", "*.gguf"])
        total = 0
        for root, _, fs in os.walk(path):
            for f in fs:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total / (1024 ** 3)
    except Exception:
        return 0.0


def cancel_download():
    global DOWNLOAD_CANCEL
    DOWNLOAD_CANCEL = True
    return "🛑 取消请求已发送，下载将在下一个文件处停止…"


def load_model(label: str, progress=gr.Progress()):
    """把选中的模型加载进显存（底层调用本地 airllm 的 AutoModel）。"""
    global MODEL, MODEL_LOADING
    model_id = MODEL_CHOICES.get(label, label)
    if MODEL_LOADING:
        return "⏳ 正在加载中，请稍候…", gr.update(interactive=False), gr.update(value=model_id)
    if MODEL is not None:
        return "✅ 模型已经在运行了，直接对话即可。", gr.update(interactive=False), gr.update(value=model_id)

    MODEL_LOADING = True
    try:
        progress(0.05, desc="导入 airllm …")
        from airllm import AutoModel
        progress(0.15, desc=f"加载模型 {model_id}（首次会分层处理，需几分钟）…")
        target = resolve_local_path(model_id)
        MODEL = AutoModel.from_pretrained(
            target,
            layer_shards_saving_path=os.path.join(MODELS_ROOT, "shards", model_id.replace("/", "--")),
        )
        MODEL_REPO_ID = model_id
        ctx = get_native_context(model_id)
        MODEL_LOADING = False
        return ("✅ 模型已加载，可以开始聊天了！\n"
                "在下方输入你的问题，按回车或点「发送」。\n"
                f"上下文长度：原生 {ctx} token（已自动采用模型默认值）。\n"
                f"模型：{model_id}"), gr.update(interactive=False), gr.update(value=model_id)
    except Exception as e:
        MODEL_LOADING = False
        return (f"❌ 加载失败：{e}\n\n常见原因：\n"
                "1) 还没下载模型，请先点「下载模型」；\n"
                "2) 显存不足或被占用；\n3) 依赖版本不对（Kimi K3 需额外装包）。"), \
               gr.update(interactive=True), gr.update(value=model_id)


def chat(message: str, history: list):
    """与模型对话。history 是 Gradio 的 [{"role":..,"content":..}, ...] 列表。"""
    global MODEL
    if MODEL is None:
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "⚠️ 模型还没加载。请先在上方选模型并点「下载模型」。"})
        yield history
        return

    try:
        tok = MODEL.tokenizer
        # 用模型原生上下文作为单次输入上限（不写死 2048）
        ctx = get_native_context(MODEL_REPO_ID) if (MODEL_REPO_ID := getattr(MODEL, "repo_id", None)) else 32768
        max_in = min(ctx, 200000)  # 留上限保护，避免极端值
        messages = []
        for turn in (history or []):
            if isinstance(turn, dict):
                if turn.get("role") == "user" and turn.get("content"):
                    messages.append({"role": "user", "content": turn["content"]})
                elif turn.get("role") == "assistant" and turn.get("content"):
                    messages.append({"role": "assistant", "content": turn["content"]})
        messages.append({"role": "user", "content": message})

        try:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            input_ids = tok(text, return_tensors="pt", truncation=True, max_length=max_in).input_ids
        except Exception:
            input_ids = tok(message, return_tensors="pt", truncation=True, max_length=max_in).input_ids

        import torch
        out = MODEL.generate(
            input_ids.cuda(),
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            use_cache=True,
            return_dict_in_generate=True,
        )
        reply = tok.decode(out.sequences[0], skip_special_tokens=True)
        try:
            new_part = reply[len(tok.decode(input_ids[0], skip_special_tokens=True)):]
        except Exception:
            new_part = reply
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": new_part.strip()})
        yield history
    except Exception as e:
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"❌ 出错了：{e}"})
        yield history


# ---------------- 界面 ----------------
with gr.Blocks(title="AirLLM 本地大模型聊天界面") as demo:
    gr.Markdown(
        "# 🤖 AirLLM 本地大模型聊天界面\n"
        "用小显卡跑大模型的工具。两步搞定：**选模型 → 点下载（自动加载）→ 聊天**。\n"
        "模型默认存到项目目录下的 `airllm_models/` 文件夹"
        "（可用环境变量 `AIRLLM_MODELS_ROOT` 修改；Qwen3.8-27B 约 53GB，请确认空间足够）"
    )

    with gr.Row():
        model_select = gr.Dropdown(
            label="选择要使用的模型",
            choices=list(MODEL_CHOICES.keys()),
            value=DEFAULT_LABEL,
            interactive=True,
            scale=4,
        )
        btn_download = gr.Button("⬇️ 下载模型", variant="primary", scale=1)
        btn_cancel = gr.Button("🛑 取消下载", variant="stop", scale=1)

    status = gr.Textbox(label="状态 / 日志", value="尚未下载模型。选好模型后点「下载模型」。", lines=4, interactive=False)
    # 隐藏框：记录当前选中的模型 ID
    model_id_box = gr.Textbox(label="当前模型 ID", value=MODEL_CHOICES[DEFAULT_LABEL], interactive=False, visible=False)

    gr.Markdown("---")
    chatbot = gr.Chatbot(label="对话窗口", height=420)
    with gr.Row():
        msg = gr.Textbox(label="输入你的问题，回车发送", placeholder="你好，介绍一下你自己", scale=4)
        btn_send = gr.Button("发送", variant="primary", scale=1)

    # 事件绑定：下载 →（完成后自动）加载
    btn_download.click(
        fn=download_model,
        inputs=[model_select],
        outputs=[status, btn_download, model_id_box],
    ).then(
        fn=load_model,
        inputs=[model_select],
        outputs=[status, btn_download, model_id_box],
    )
    btn_cancel.click(fn=cancel_download, inputs=None, outputs=[status])

    btn_send.click(fn=chat, inputs=[msg, chatbot], outputs=[chatbot]).then(lambda: "", None, [msg])
    msg.submit(fn=chat, inputs=[msg, chatbot], outputs=[chatbot]).then(lambda: "", None, [msg])

    gr.Markdown(
        "ℹ️ 说明：AirLLM 原本只提供 Python API、没有图形界面。本界面是新增的网页 UI，\n"
        "底层复用仓库内 `air_llm/` 的推理代码（已支持 Qwen3.8-27B 等）。\n"
        "上下文长度自动采用模型原生值（如 Qwen3.8 为 256K），无需手动设置。\n"
        "首次加载会很慢（要把模型分层处理），属正常现象。运行时显存很小，但模型文件本身很大。"
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True,
                theme=gr.themes.Soft())
