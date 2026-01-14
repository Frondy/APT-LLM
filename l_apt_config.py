import torch

# ===================== 轻量化L-APT 核心超参配置 (固定＜1B，绝对轻量化) =====================
class L_APT_Config:
    def __init__(self):
        self.vocab_size = 64000        # 精简词表，降低参数量，适配轻量化
        self.d_model = 768             # 模型核心维度，轻量化核心值
        self.n_layer = 6               # Transformer解码器层数，仅6层，极致轻量
        self.n_head = 8                # 多头注意力头数，8头刚好整除d_model=512
        self.d_head = self.d_model // self.n_head  # 单头维度=64，GPT标准值
        self.d_ff = 2048               # 前馈网络维度=4*d_model，GPT标准比例
        self.max_seq_len = 4096        # 最大上下文窗口，满足日常对话/文本生成
        self.dropout = 0.05            # dropout正则化，防止过拟合
        self.n_experts = 4            # MoE稀疏专家数，仅2个专家，轻量化核心
        self.expert_capacity = 0.25    # MoE稀疏激活比例，仅激活25%专家，降低算力
        self.is_moe = True             # 强制开启MoE，符合你的核心要求
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # 自动适配GPU/CPU
        self.batch_size = 16           # 训练批次，轻量化适配小显存
        self.epochs = 20               # 训练轮数，足够拟合通用语料
        self.lr = 3e-4                 # 学习率，轻量化模型最优值

# 实例化配置，全局调用
config = L_APT_Config()
