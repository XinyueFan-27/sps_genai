# Assignment 5: Post-training the fine-tuned GPT-2 (Module 9 Activity) with Reinforcement Learning
# 目标格式：回答以 "That is a great question" 开头，以 "let me know if you have any other questions" 结尾
#
# 流程（对应 Module 11 课件的 SFT → RL）：
#   Stage 1  格式热身 SFT：SFT 模型几乎从不自己说出目标开头/结尾，也几乎不会自己结束回答，
#            纯 RL 探索不到目标，没有学习信号（试过：会坍塌成一句固定的话）。
#            所以先用少量样本做一次"弱"SFT，让目标格式偶尔出现。
#   Stage 2  RL 后训练（Module 11 的 policy gradient）：把"偶尔出现"推到"稳定出现"。
#
# 结构对照 Module 11 notebook（shaped_reward / Environment / Policy.train_one_epoch / 训练循环 / plot_rewards），
# 改动处用 # [改动] 标出。
#
#   Module 11 玩具例子                 →  本作业
#   state  = 最近 3 个词的 one-hot     →  问题 prompt + 已经生成的 token
#   action = 从 1000 个词里选下一个    →  从 GPT-2 的 50257 个 token 里选下一个
#   reward = 词链规则 + 以 m 结尾      →  回答的开头/结尾是否符合目标格式
#   policy = SimpleNet                 →  Module 9 Activity 微调好的 GPT-2（models/gpt2_qa）

import os
import re
import random
import numpy as np
import copy
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

SFT_MODEL_DIR = "models/gpt2_qa"     # Module 9 Activity 的输出（起点）
RL_MODEL_DIR = "models/gpt2_qa_rl"   # RL 后训练的输出

# Stage 1: 格式热身 SFT
WARMUP_EXAMPLES = 64     # 热身样本数
WARMUP_STEPS = 20        # 热身更新步数（故意很少，只让格式"偶尔"出现，主要靠 RL）
WARMUP_LR = 3e-5        # 云端测试：20 步后格式出现率约 8%，24 步就跳到约 46%，所以停在 20 步

# Stage 2: RL
EPOCHS = 150             # 参数更新次数
QUESTIONS_PER_EPOCH = 4  # 每次更新抽几个问题
SAMPLES_PER_QUESTION = 4 # 每个问题生成几个回答 → 每次更新 16 个 episode
MAX_NEW_TOKENS = 64      # 每个回答最多生成多少 token（episode 最长长度）
LR = 1e-5                # 很小的学习率；5e-5 时试过会坍塌
KL_BETA = 0.05           # KL 惩罚系数：不让模型离热身后的模型太远，防止坍塌成一句话

TARGET_START = "That is a great question"
TARGET_END = "let me know if you have any other questions"

random.seed(42)
torch.manual_seed(42)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"   # 生成时 prompt 左补齐，保证新 token 接在每条 prompt 后面

# [改动] Module 11 的 start word 是随机抽的单词；这里是随机抽的问题。
#        训练和测试用不同的问题，检查格式能不能泛化到没见过的问题。
TRAIN_QUESTIONS = [
    "What are some tips for staying healthy?", "How do I learn Python?",
    "What is the best way to save money?", "How can I improve my sleep?",
    "What should I pack for a beach vacation?", "How do I write a good resume?",
    "What is machine learning?", "How can I be more productive at work?",
    "What are the benefits of reading books?", "How do I make a cup of coffee?",
    "Why is the sky blue?", "How can I reduce stress?",
    "What is the capital of France?", "How do I start running?",
    "What are good habits for students?", "How do plants grow?",
    "What is a healthy breakfast?", "How do I prepare for a job interview?",
    "What is climate change?", "How can I learn a new language?",
    "What are some fun weekend activities?", "How do I take care of a dog?",
    "What is the internet?", "How can I make new friends?",
    "What should I know before buying a car?", "How do I cook rice?",
    "What is the difference between weather and climate?", "How can I improve my writing?",
    "What are some good hobbies?", "How do I stay motivated?",
    "What is photosynthesis?", "How do I plan a trip?",
]
TEST_QUESTIONS = [
    "How do I get better at public speaking?", "What is a good way to learn math?",
    "How can I eat more vegetables?", "What are the benefits of exercise?",
    "How do I organize my desk?", "What is artificial intelligence?",
]


def build_prompt(question):
    # 和 SFT 训练数据（Nectar）完全一样的格式
    return f"\n\nHuman: {question} \n\nAssistant: "


# ---------------------------------------------------------------
# Reward（对应 Module 11 的 shaped_reward）
# ---------------------------------------------------------------
def _words(text):
    return re.findall(r"[a-z']+", text.lower())


START_WORDS = _words(TARGET_START)   # ['that', 'is', 'a', 'great', 'question']
END_WORDS = _words(TARGET_END)       # ['let', 'me', 'know', ..., 'questions']


def shaped_reward(response):
    """
    [改动] Module 11: 每个合法词链 +1、违规 -3、以 m 结尾 +50。
    这里同样"分段给分"，按词计算：
      - 开头：从第 1 个词起，连续对上目标开头的词数比例（0~1）× 2，全部对上再 +1
      - 结尾：从最后 1 个词往前，连续对上目标结尾的词数比例（0~1）× 2，全部对上再 +1
      - 回答太短（中间几乎没内容）-1，防止只输出两句客套话
    注意：必须是"从第一个词起连续"对上才给分。试过按字符相似度给分，
    模型学会说 "it is a great way..." 来骗开头分（reward hacking）。
    """
    w = _words(response)
    reward = 0.0

    k = 0
    while k < len(START_WORDS) and k < len(w) and w[k] == START_WORDS[k]:
        k += 1
    reward += 2.0 * k / len(START_WORDS) + (1.0 if k == len(START_WORDS) else 0.0)

    k = 0
    while k < len(END_WORDS) and k < len(w) and w[-1 - k] == END_WORDS[-1 - k]:
        k += 1
    reward += 2.0 * k / len(END_WORDS) + (1.0 if k == len(END_WORDS) else 0.0)

    if len(w) < len(START_WORDS) + len(END_WORDS) + 4:
        reward -= 1.0
    return reward


def follows_format(response):
    w = _words(response)
    return w[: len(START_WORDS)] == START_WORDS and w[-len(END_WORDS):] == END_WORDS


# ---------------------------------------------------------------
# Environment（对应 Module 11 的 Environment）
# ---------------------------------------------------------------
class Environment:
    # [改动] Module 11 用 step(action) 一个词一个词地走，到结束时才给 reward。
    #        这里把一整个 episode（逐 token 生成直到 <eos> 或 MAX_NEW_TOKENS）交给 model.generate 完成，
    #        效果相同，只是快得多；reward 也同样只在 episode 结束时给一次。
    def __init__(self, questions):
        self.questions = questions

    def reset(self):
        self.question = random.choice(self.questions)
        return build_prompt(self.question)   # 初始 state = 问题

    def reward(self, response):
        return shaped_reward(response)


env = Environment(TRAIN_QUESTIONS)


# ---------------------------------------------------------------
# Policy（对应 Module 11 的 Policy：get_action / compute_loss / train_one_epoch）
# ---------------------------------------------------------------
class Policy:
    def __init__(self, model, ref_model, optimizer, questions_per_epoch, samples_per_question):
        self.model = model
        self.ref_model = ref_model   # [改动] 冻结的参考模型（热身后的模型），用来算 KL 惩罚
        self.optimizer = optimizer
        self.questions_per_epoch = questions_per_epoch
        self.samples_per_question = samples_per_question

    def get_action(self, prompts):
        # [改动] 一次为一批 prompt 采样完整回答（每一步的 action = 按模型概率抽下一个 token）
        self.model.eval()
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True, top_k=0, top_p=1.0, temperature=1.0,  # 纯按策略概率采样（探索）
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        return enc, out, prompt_len

    def log_probs(self, enc, out, prompt_len, model=None):
        # [改动] 重新前向一次（带梯度），取出每个被选中 token 的 log π(a|s)。
        #        Module 11 是在 get_action 里顺手返回 logp；GPT-2 用 generate 采样时没有梯度，所以要补这一步。
        model = model or self.model
        attn = torch.cat(
            [enc["attention_mask"], torch.ones_like(out[:, prompt_len:])], dim=1
        )
        # 生成部分：第一个 <eos> 之后的 token 不算 action（episode 已经结束）
        gen = out[:, prompt_len:]
        is_eos = (gen == tokenizer.eos_token_id).int()
        after_eos = (is_eos.cumsum(dim=1) - is_eos) > 0
        action_mask = (~after_eos).float()
        attn[:, prompt_len:] = action_mask.long()

        # 左补齐时要手动给 position_ids，和 generate 采样时的位置编码保持一致
        position_ids = (attn.cumsum(dim=1) - 1).clamp(min=0)
        logits = model(out, attention_mask=attn, position_ids=position_ids).logits[:, prompt_len - 1 : -1]
        logp_all = torch.log_softmax(logits.float(), dim=-1)
        logp = logp_all.gather(-1, gen.unsqueeze(-1)).squeeze(-1)
        return logp, action_mask

    # make loss function whose gradient, for the right data, is policy gradient
    def compute_loss(self, logp, weights, mask):
        # Module 11: -(logp * weights).mean()
        # [改动] 只对真正的 action（mask=1）取平均，补齐部分不算
        return -(logp * weights.unsqueeze(1) * mask).sum() / mask.sum()

    def train_one_epoch(self):
        # 收集经验：抽问题 → 每个问题采样几个回答（episodes）
        prompts = []
        for _ in range(self.questions_per_epoch):
            p = env.reset()
            prompts += [p] * self.samples_per_question

        enc, out, prompt_len = self.get_action(prompts)
        responses = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        format_rets = [env.reward(r) for r in responses]

        # [改动] KL 惩罚：当前模型和参考模型对这段回答的 log 概率差（越大说明跑得越远）
        self.model.train()
        logp, mask = self.log_probs(enc, out, prompt_len)
        with torch.no_grad():
            ref_logp, _ = self.log_probs(enc, out, prompt_len, model=self.ref_model)
            kl = ((logp - ref_logp) * mask).sum(dim=1)
        batch_rets = [r - KL_BETA * k for r, k in zip(format_rets, kl.tolist())]

        # Module 11: 每个 logp 的权重 = 整个 episode 的 return R(tau)
        # [改动] 减去同一个问题下几个回答的平均 return（baseline），再除以标准差。
        #        这样"比同组更好"的回答被加强、"更差"的被压低，方差小很多，GPT-2 这么大的模型才训得动。
        rets = torch.tensor(batch_rets, dtype=torch.float32).view(
            self.questions_per_epoch, self.samples_per_question
        )
        adv = rets - rets.mean(dim=1, keepdim=True)
        adv = (adv / (adv.std() + 1e-6)).view(-1).to(device)

        # take a single policy gradient update step
        self.optimizer.zero_grad()
        batch_loss = self.compute_loss(logp, adv, mask)
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # [改动] 防止单步更新过大
        self.optimizer.step()

        batch_lens = mask.sum(dim=1).tolist()
        return batch_loss.item(), format_rets, batch_lens, responses


# ---------------------------------------------------------------
# Stage 1: 格式热身 SFT
# ---------------------------------------------------------------
def first_sentences(text, n=2):
    """取回答的前 n 句，作为热身样本的正文（同时教模型"说完就停"）"""
    text = " ".join(text.split())
    parts = re.split(r"(?<=[.!?])\s+", text)
    body = " ".join(parts[:n]).strip()
    # 必须以句号/问号/感叹号结尾，且不能以列表编号（如 "1."）结尾
    if not re.search(r"[A-Za-z)][.!?]$", body):
        return ""
    return body


def format_warmup(model):
    examples = make_warmup_examples(model)
    warmup_train(model, examples, WARMUP_STEPS)


def make_warmup_examples(model):
    # 1) 让模型自己回答训练问题，取前两句作为正文（不用额外数据，风格也是模型自己的）
    model.eval()
    examples = []
    while len(examples) < WARMUP_EXAMPLES:
        qs = random.sample(TRAIN_QUESTIONS, 16)
        enc = tokenizer([build_prompt(q) for q in qs], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=80, do_sample=True, top_k=50,
                                 temperature=0.7, pad_token_id=tokenizer.eos_token_id)
        for q, r in zip(qs, tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            body = first_sentences(r)
            if len(_words(body)) >= 8:
                # 2) 套上目标开头和结尾，接上结束符
                examples.append(build_prompt(q) + f"{TARGET_START}! {body} {TARGET_END.capitalize()}."
                                + tokenizer.eos_token)
    print("Warm-up example:", examples[0][:300].replace("\n", " "))
    return examples


def warmup_train(model, examples, steps):
    # 3) 和 train_llm.py 一样的 next-token 训练，只训几步
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=WARMUP_LR)
    tokenizer.padding_side = "right"
    for step in range(steps):
        batch = random.sample(examples, 8)
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        loss = model(**enc, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"  warm-up step {step+1}/{steps}  loss {loss.item():.3f}")
    tokenizer.padding_side = "left"


def evaluate(model, questions, n_samples=4, show=True):
    """在没见过的测试问题上，统计符合格式的比例"""
    model.eval()
    prompts = [build_prompt(q) for q in questions for _ in range(n_samples)]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.7,
            top_k=50, pad_token_id=tokenizer.eos_token_id,
        )
    responses = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    if show:
        for q, r in list(zip([q for q in questions for _ in range(n_samples)], responses))[::n_samples]:
            print(f"  Q: {q}\n  A: {r.strip()}\n")
    return np.mean([follows_format(r) for r in responses]), np.mean([shaped_reward(r) for r in responses])


if __name__ == "__main__":
    policy_nn = AutoModelForCausalLM.from_pretrained(SFT_MODEL_DIR).to(device)  # [改动] 起点 = Module 9 的 SFT 模型

    print("\n===== Before (Module 9 SFT model) =====")
    fmt0, rew0 = evaluate(policy_nn, TEST_QUESTIONS)
    print(f"Format accuracy: {fmt0:.0%}   avg reward: {rew0:.2f}")

    print("\n===== Stage 1: format warm-up SFT =====")
    format_warmup(policy_nn)
    fmt1, rew1 = evaluate(policy_nn, TEST_QUESTIONS)
    print(f"After warm-up -> Format accuracy: {fmt1:.0%}   avg reward: {rew1:.2f}")

    print("\n===== Stage 2: RL post-training =====")
    ref_model = copy.deepcopy(policy_nn).eval()        # 冻结的参考模型
    for p in ref_model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy_nn.parameters(), lr=LR)
    policy = Policy(policy_nn, ref_model, optimizer, QUESTIONS_PER_EPOCH, SAMPLES_PER_QUESTION)

    # training loop（照 Module 11）
    reward_history = []
    for epoch in range(EPOCHS):
        batch_loss, batch_rets, batch_lens, responses = policy.train_one_epoch()
        reward_history.append(np.mean(batch_rets))
        if epoch % 10 == 0:
            print('epoch: %3d \t loss: %.3f \t return: %.3f \t ep_len: %.1f' %
                  (epoch, batch_loss, np.mean(batch_rets), np.mean(batch_lens)))
            print("   sample:", responses[0].strip().replace("\n", " ")[:150])

    print("\n===== After RL =====")
    fmt2, rew2 = evaluate(policy_nn, TEST_QUESTIONS)
    print(f"Format accuracy: {fmt2:.0%}   avg reward: {rew2:.2f}")

    print("\n===== Summary (test questions, format accuracy / avg format reward) =====")
    print(f"Module 9 SFT model : {fmt0:.0%} / {rew0:.2f}")
    print(f"+ format warm-up   : {fmt1:.0%} / {rew1:.2f}")
    print(f"+ RL post-training : {fmt2:.0%} / {rew2:.2f}")

    # plot_rewards（照 Module 11）
    def plot_rewards(rewards, path="samples/rl_reward_curve.png"):
        plt.figure(figsize=(10, 4))
        plt.plot(rewards, alpha=0.4, label="Raw reward")
        window = 20
        if len(rewards) >= window:
            smoothed = torch.tensor(rewards).unfold(0, window, 1).mean(1)
            plt.plot(range(window - 1, len(rewards)), smoothed, label=f"Smoothed ({window} epochs)")
        plt.xlabel("Epoch")
        plt.ylabel("Average reward")
        plt.title("RL Post-Training Progress")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path)
        print(f"Reward curve saved to {path}")

    plot_rewards(reward_history)

    os.makedirs(RL_MODEL_DIR, exist_ok=True)
    policy_nn.save_pretrained(RL_MODEL_DIR)
    tokenizer.save_pretrained(RL_MODEL_DIR)
    print(f"Model saved to {RL_MODEL_DIR}")
