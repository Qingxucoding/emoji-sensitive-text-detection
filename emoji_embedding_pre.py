import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from gensim.models import Word2Vec
from sentence_transformers import SentenceTransformer
import ast
from tqdm import tqdm

def generate_emoji_vectors(file_path = "./data/emoji_combination_list.csv",embedding_dim = 100, lr=0.01, epoches=100, force_recompute: bool = False):
    """
    生成emoji向量
    :param file_path:
    :param embedding_dim:
    :param lr:
    :param epoches:
    :return: emoji的embedding向量
    """
    import os

    # 缓存文件路径
    cache_path = "./data/emoji_embeddings.npz"
    if os.path.exists(cache_path) and not force_recompute:
        print(f"[INFO] Found cached file: {cache_path}, Loading emoji vectors...")
        data = np.load(cache_path, allow_pickle=True)
        emoji_list = data['emojis']
        vectors = data['vectors']
        return {e: v for e, v in zip(emoji_list, vectors)}

    # 加载数据
    df = pd.read_csv(file_path)

    # 解析字段
    df['emoji_chars'] = df['emoji_chars'].apply(ast.literal_eval)
    df['titles'] = df['titles'].apply(ast.literal_eval)
    df['unicode_codes'] = df['unicode_codes'].apply(ast.literal_eval)

    # 构建emoji词汇表
    all_emojis = sorted(set(emoji for sublist in df['emoji_chars'] for emoji in sublist))
    emoji_to_id = {e: i for i, e in enumerate(all_emojis)}
    id_to_emoji = {i: e for e, i in emoji_to_id.items()}


    # 定义模型
    class Emoji2Vec(nn.Module):
        def __init__(self, vocab_size, embedding_dim):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim)  #将离散的整数索引（如词 ID 或 emoji ID）映射为稠密的向量表示。由于使用抽象文本训练，因此这个向量表征了这些抽象语义
            self.linear = nn.Linear(embedding_dim, 384)  # 384是sentence-transformer默认输出维度，将这些embeding向量进行变换就能获得文字表征

        def forward(self, x):
            x = self.embedding(x)
            return self.linear(x)

    # 初始化模型
    model = Emoji2Vec(len(emoji_to_id), embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.MSELoss()

    # 文本向量模型
    text_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # 训练数据构造
    pairs = []
    for _, row in df.iterrows():
        for emoji in row['emoji_chars']:
            pairs.append((emoji, row['combined_name'])) # emoji和对应的文本标签，注意这里是skip_gram风格，同一个combined_name对应不同的emoji

    # 向量化文本标签
    text_lookup = {}
    for _, text in df['combined_name'].items():
        if text not in text_lookup:
            text_lookup[text] = text_model.encode(text)

    # 训练模型
    total_steps = epoches * len(pairs)
    progress_bar = tqdm(total=total_steps, desc="Training Emoji2Vec")

    for epoch in range(epoches):
        total_loss = 0
        for emoji, text in pairs:
            emoji_id = torch.tensor([emoji_to_id[emoji]])
            emoji_vec = model(emoji_id)

            target_vec = torch.tensor(text_lookup[text], dtype=torch.float32).unsqueeze(0)
            loss = loss_fn(emoji_vec, target_vec)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.update(1)  # ✅ 每训练一步，进度条前进一步

        progress_bar.set_postfix(epoch=epoch, loss=total_loss)

    # 获取所有emoji向量（只用embedding层）
    emoji_embeddings = {}
    for emoji, idx in emoji_to_id.items():
        with torch.no_grad():
            vec = model.embedding(torch.tensor([idx])).squeeze(0).numpy()
            emoji_embeddings[emoji] = vec
    # 组合为两个数组：emoji 列表 和 向量矩阵
    emoji_list = list(emoji_embeddings.keys())
    embedding_matrix = np.stack([emoji_embeddings[e] for e in emoji_list])
    #print(embedding_matrix.shape)  # 输出形状以确认
    # 保存
    #print(emoji_embeddings.keys())  # 返回可用emoji列表以确认
    np.savez("./data/emoji_embeddings.npz", emojis=emoji_list, vectors=embedding_matrix)
    return emoji_embeddings


