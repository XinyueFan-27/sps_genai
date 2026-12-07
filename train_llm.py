# Module 9 Activity: Fine-tune GPT-2 (openai-community/gpt2) for question answering
# 结构对照 Module 9 Practical GPT notebook（TextDataset / DataLoader / train_gpt），
# 改动处用 # [改动] 标出。
EPOCHS = 1
SEQ_LEN = 256            # [改动] notebook 是 30 个词；这里是 GPT-2 的 token 数，问答需要更长
BATCH_SIZE = 8           # [改动] notebook 是 64；GPT-2 比小 GPT 大很多，batch 调小防止内存不够
NUM_EXAMPLES = 6000      # [改动] Nectar 有约 18 万条，只取一个子集，Mac 上几分钟能训完
LR = 5e-5                # [改动] 微调预训练模型要用很小的学习率，太大会把原有能力"冲掉"
MODEL_DIR = "models/gpt2_qa"

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset                                   # [改动] 用 HuggingFace datasets 下载 Nectar
from transformers import AutoModelForCausalLM, AutoTokenizer        # [改动] 用 transformers 加载预训练 GPT-2

torch.manual_seed(42)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)
print(f"Using device: {device}")

# ---------------------------------------------------------------
# 1. Prepare the Data
# ---------------------------------------------------------------
# [改动] notebook 自己建词表（vocab）；这里直接用 GPT-2 自带的 tokenizer
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
tokenizer.pad_token = tokenizer.eos_token   # GPT-2 没有 padding token，用结束符代替

# [改动] notebook 从 Gutenberg 下载小说；这里用 streaming 方式读 Nectar，只取需要的条数，
#        不用把整个数据集下载下来
stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)

texts = []
for row in stream:
    # 只保留单轮对话、且被标为 good_natured 的问题，数据更干净
    if row["turns"] != 1 or not row["good_natured"]:
        continue
    # 7 个回答中取排名第 1（质量最好）的那个
    best_answer = min(row["answers"], key=lambda a: a["rank"])["answer"]
    # prompt 本身的格式是 "\n\nHuman: 问题 \n\nAssistant: "，直接把回答接在后面，
    # 最后加上结束符，让模型学会"答完就停"
    texts.append(row["prompt"] + best_answer.strip() + tokenizer.eos_token)
    if len(texts) >= NUM_EXAMPLES:
        break
print(f"Loaded {len(texts)} question-answer pairs")
print("Example:\n", texts[0][:400])

# 按 9:1 切分 train / test
split = int(0.9 * len(texts))
train_texts, test_texts = texts[:split], texts[split:]


class TextDataset(Dataset):
    # [改动] notebook 把一整本书切成很多 30 词的滑动窗口；
    #        这里每条问答是一个独立样本，所以每个 index 对应一条对话
    def __init__(self, texts):
        self.data = [tokenizer.encode(t)[: SEQ_LEN + 1] for t in texts]   # 编码 + 截断

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids = self.data[idx]
        # 和 notebook 一样：输入是序列，目标是"往后错一位"的序列（预测下一个 token）
        inputs = ids[:-1]
        targets = ids[1:]
        # [改动] 每条长度不同，需要补齐到 SEQ_LEN；
        #        补齐部分的 target 设为 -100，CrossEntropyLoss 会忽略它，不计入 loss
        pad_len = SEQ_LEN - len(inputs)
        inputs = inputs + [tokenizer.pad_token_id] * pad_len
        targets = targets + [-100] * pad_len
        return torch.tensor(inputs), torch.tensor(targets)


train_dataset = TextDataset(train_texts)
test_dataset = TextDataset(test_texts)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------------------------------------------------------
# 2. Get the "base model"
# ---------------------------------------------------------------
# [改动] notebook 是 model = GPT(...) 从零搭建；这里加载预训练好的 GPT-2
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device)


def ask(question, max_new_tokens=60):
    """用当前模型回答一个问题，训练前后各跑一次做对比"""
    model.eval()
    prompt = f"\n\nHuman: {question} \n\nAssistant: "
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True, top_k=50, temperature=0.7,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


TEST_QUESTION = "What are some tips for staying healthy?"
print("\n[Before fine-tuning]", ask(TEST_QUESTION))

# ---------------------------------------------------------------
# 3. Setup the training loop（照 notebook 的 train_gpt）
# ---------------------------------------------------------------
criterion = nn.CrossEntropyLoss(ignore_index=-100)            # [改动] 忽略补齐部分
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)      # [改动] Adam → AdamW，微调 Transformer 的常用选择


def train_gpt(model, dataloader, optimizer, criterion, epochs, device):
    model.to(device)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        data_loader_with_progress = tqdm(
            iterable=dataloader, ncols=120, desc=f"Epoch {epoch+1}/{epochs}"
        )
        for batch_number, (inputs, targets) in enumerate(data_loader_with_progress):
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs).logits    # [改动] notebook: logits, _ = model(inputs)；HF 模型返回对象，取 .logits
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if (batch_number % 20 == 0) or (batch_number == len(dataloader) - 1):
                data_loader_with_progress.set_postfix(
                    {"avg loss": f"{total_loss/(batch_number+1):.4f}"}
                )


# [改动] 新增：在 test set 上算平均 loss，检查有没有学到东西
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs).logits
            total_loss += criterion(logits.view(-1, logits.size(-1)), targets.view(-1)).item()
    return total_loss / len(dataloader)


print(f"\nTest loss before fine-tuning: {evaluate(model, test_loader, criterion, device):.4f}")
train_gpt(model, train_loader, optimizer, criterion, EPOCHS, device)
print(f"Test loss after fine-tuning:  {evaluate(model, test_loader, criterion, device):.4f}")

print("\n[After fine-tuning]", ask(TEST_QUESTION))

# 保存微调后的模型和 tokenizer（一个文件夹），API 和作业 5 都从这里加载
os.makedirs(MODEL_DIR, exist_ok=True)
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"Model saved to {MODEL_DIR}")
