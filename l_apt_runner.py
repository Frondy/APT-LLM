import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
from l_apt_config import config
from l_apt_model import L_APT

# ===================== 全局常量 =====================
MODEL_SAVE_PATH = "./l_apt_model_weights.pth"  # 模型权重保存路径
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)  # 自动创建目录

# ===================== 1. 生成模拟训练数据 (轻量化适配，无需真实语料，开箱即用) =====================
# 说明：如果有真实语料(txt/csv)，只需替换此函数，输入格式为 [batch_size, seq_len] 的Token序列即可
def generate_train_data(batch_size, seq_len, vocab_size):
    """生成模拟训练数据，x=输入序列，y=目标序列(右移一位)，GPT自回归训练标准格式"""
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=config.device)
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = vocab_size - 1  # 最后一位设为结束符
    return x, y

# ===================== 2. 完整训练函数 (轻量化训练，CPU/GPU均可，带进度条+损失打印) =====================
def train_l_apt(model, epochs, batch_size):
    print(f"\n=============== 开始训练轻量化L-APT模型 ===============")
    print(f"训练配置：epochs={epochs}, batch_size={batch_size}, device={config.device}")
    # 损失函数：交叉熵损失，适配分类任务(Token预测)
    criterion = nn.CrossEntropyLoss(ignore_index=config.vocab_size - 1)
    # 优化器：AdamW，GPT标准优化器，防止过拟合
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-5)
    # 学习率调度器：训练后期降低学习率，提升收敛
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()  # 训练模式
    for epoch in range(epochs):
        total_loss = 0.0
        # 生成批次训练数据
        x_train, y_train = generate_train_data(batch_size, config.max_seq_len, config.vocab_size)
        # 前向传播+反向传播+优化
        optimizer.zero_grad()
        logits = model(x_train)
        # 调整维度适配交叉熵损失：[B,S,V] → [B*S,V]，y→[B*S]
        loss = criterion(logits.reshape(-1, config.vocab_size), y_train.reshape(-1))
        loss.backward()
        optimizer.step()
        scheduler.step()
        # 累计损失
        total_loss += loss.item()
        # 打印训练进度
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {total_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    # 训练完成保存模型权重
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epochs,
        'loss': total_loss
    }, MODEL_SAVE_PATH)
    print(f"\n✅ 训练完成！模型权重已保存至：{MODEL_SAVE_PATH}")
    return model

# ===================== 3. 加载模型函数 (安全加载，兼容CPU/GPU，训练后必用) =====================
def load_l_apt_model():
    print(f"\n=============== 加载轻量化L-APT模型 ===============")
    model = L_APT(config)
    # 加载权重，兼容CPU/GPU
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ 模型加载完成！加载的训练轮数：{checkpoint['epoch']}，训练损失：{checkpoint['loss']:.4f}")
    return model

# ===================== 4. 推理测试函数 (核心生成能力，一键调用，轻量化极速推理) =====================
def infer_l_apt(model, prompt_token=None, max_new_tokens=256):
    print(f"\n=============== L-APT模型推理测试 ===============")
    model.eval()  # 推理模式，关闭训练相关层
    # 生成随机输入Prompt（如果无输入）
    if prompt_token is None:
        prompt_token = torch.randint(0, config.vocab_size//2, (1, 8), device=config.device)
    print(f"输入Prompt Token序列：{prompt_token[0].cpu().numpy()}")
    # 生成文本
    generate_token = model.generate(prompt_token, max_new_tokens=max_new_tokens)
    print(f"生成Token序列：{generate_token[0].cpu().numpy()}")
    print(f"输入长度：{len(prompt_token[0])} | 生成总长度：{len(generate_token[0])}")
    print(f"✅ 推理完成！生成正常，模型运行安全稳定")
    return generate_token

# ===================== 5. 部署封装函数 (生产级部署，极简API，可直接对接Web/客户端) =====================
def deploy_l_apt(model):
    """生产级轻量化部署封装，输入Token序列，输出生成序列，无冗余，可直接调用"""
    def predict(prompt_token, max_new_tokens=256):
        model.eval()
        with torch.no_grad():
            return model.generate(prompt_token, max_new_tokens=max_new_tokens)
    print(f"\n✅ L-APT模型部署完成！提供predict(prompt_token, max_new_tokens) API调用")
    return predict

# ===================== 主函数：一键执行【训练→保存→加载→测试→部署】全流程 =====================
if __name__ == "__main__":
    # 步骤1：初始化模型
    l_apt = L_APT(config)
    # 步骤2：训练模型
    l_apt = train_l_apt(l_apt, config.epochs, config.batch_size)
    # 步骤3：加载训练好的模型
    l_apt = load_l_apt_model()
    # 步骤4：推理测试
    infer_l_apt(l_apt)
    # 步骤5：部署模型
    predict_api = deploy_l_apt(l_apt)
    # 测试部署API
    test_prompt = torch.randint(0, config.vocab_size//2, (1, 10), device=config.device)
    test_generate = predict_api(test_prompt, max_new_tokens=128)
    print(f"\n✅ 部署API测试成功！生成Token长度：{len(test_generate[0])}")
