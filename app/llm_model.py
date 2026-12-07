# 加载 train_llm.py 微调好的 GPT-2，供 /generate_with_llm 使用
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2_qa"
device = torch.device("cpu")

_model = None
_tokenizer = None


def _load():
    """第一次调用时才加载模型（GPT-2 约 500MB），避免拖慢 API 启动"""
    global _model, _tokenizer
    if _model is None:
        if not os.path.isdir(MODEL_DIR):
            raise FileNotFoundError(
                f"{MODEL_DIR} not found. Run `uv run python train_llm.py` first."
            )
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).to(device)
        _model.eval()
    return _model, _tokenizer


def generate_with_llm(question: str, length: int) -> str:
    model, tokenizer = _load()
    # 用和训练数据（Nectar）一样的格式包装问题
    prompt = f"\n\nHuman: {question} \n\nAssistant: "
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=length,          # length = 最多生成多少个 token
            do_sample=True, top_k=50, temperature=0.7,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    # 只返回模型新生成的部分（去掉前面的 prompt）
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
