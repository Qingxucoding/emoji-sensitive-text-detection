import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from sentence_transformers import SentenceTransformer
import ast
from tqdm import tqdm
import re
from collections import defaultdict
import os
import random
# 在模型定义中增加设备判断
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def generate_emoji_vectors(file_path="./data/emoji_combination_list.csv",
                           embedding_dim=100,
                           lr=0.01,
                           epoches=100,
                           force_recompute=False,
                           from_txt=False,
                           batch_size=64):
    """
    生成emoji向量，支持skip-gram风格的多释义训练
    :param file_path: 数据文件路径
    :param embedding_dim: 嵌入维度
    :param lr: 学习率
    :param epoches: 训练轮数
    :param force_recompute: 是否强制重新计算
    :param from_txt: 是否从TXT文件读取
    :param batch_size: 批处理大小
    :return: emoji的embedding向量字典
    """
    # 缓存路径
    cache_suffix = "_from_txt" if from_txt else ""
    cache_path = f"./data/emoji_embeddings{cache_suffix}.npz"

    if os.path.exists(cache_path) and not force_recompute:
        print(f"[INFO] Found cached file: {cache_path}, Loading emoji vectors...")
        data = np.load(cache_path, allow_pickle=True)
        emoji_list = data['emojis']
        vectors = data['vectors']
        return {e: v for e, v in zip(emoji_list, vectors)}

    # 从TXT文件读取并处理数据
    if from_txt:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.readlines()

        # 存储emoji到中文释义的映射
        emoji_to_meanings = defaultdict(set)
        pattern = r'<annotation cp="([^"]+)"[^>]*>([^<]+)</annotation>'
        chinese_pattern = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3000-\u303f\uff00-\uffef]+')

        for line in content:
            match = re.search(pattern, line)
            if match:
                emoji = match.group(1)
                meanings = match.group(2).split('|')

                for meaning in meanings:
                    cleaned = meaning.strip()
                    if chinese_pattern.fullmatch(cleaned):
                        emoji_to_meanings[emoji].add(cleaned)

        # 创建训练数据：每个emoji对应多个释义
        data = []
        for emoji, meanings in emoji_to_meanings.items():
            data.append({
                'emoji': emoji,
                'meanings': list(meanings)
            })

        df = pd.DataFrame(data)

    # 从CSV文件读取数据
    else:
        df = pd.read_csv(file_path)
        df['emoji_chars'] = df['emoji_chars'].apply(ast.literal_eval)
        df['titles'] = df['titles'].apply(ast.literal_eval)

        # 重组数据为emoji到释义的映射
        data = []
        for _, row in df.iterrows():
            for emoji in row['emoji_chars']:
                data.append({
                    'emoji': emoji,
                    'meanings': row['titles']
                })
                data.append({
                    'emoji': emoji,
                    'meanings': row['combined_name']
                })
        df = pd.DataFrame(data)

    # 构建emoji词汇表
    all_emojis = sorted(df['emoji'])
    emoji_to_id = {e: i for i, e in enumerate(all_emojis)}
    id_to_emoji = {i: e for e, i in emoji_to_id.items()}

    # 定义模型 - 保持原有结构
    class Emoji2Vec(nn.Module):
        def __init__(self, vocab_size, embedding_dim):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            self.linear = nn.Linear(embedding_dim, 512)
            self.linear2 = nn.Linear(512, 384)

        def forward(self, x):
            x = self.embedding(x)
            x = self.linear(x)
            return self.linear2(x)

    # 初始化模型
    model = Emoji2Vec(len(emoji_to_id), embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.MSELoss()

    # 文本向量模型
    text_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2",device=device)

    # 准备训练数据 - 每个emoji对应多个释义
    # 缓存所有出现过的释义向量
    all_meanings = set()
    for meanings in df['meanings']:
        all_meanings.update(meanings)

    meaning_vectors = {}
    for meaning in tqdm(all_meanings, desc="Encoding meanings"):
        meaning_vectors[meaning] = text_model.encode(meaning)

    # 创建训练样本: (emoji_id, meaning_vector)
    training_samples = []
    for _, row in df.iterrows():
        emoji_id = emoji_to_id[row['emoji']]
        for meaning in row['meanings']:
            training_samples.append((emoji_id, meaning_vectors[meaning]))

    # 打乱训练样本
    random.shuffle(training_samples)

    # 转换为PyTorch张量
    emoji_ids = torch.tensor([sample[0] for sample in training_samples]).to(device)
    meaning_vecs = torch.tensor([sample[1] for sample in training_samples], dtype=torch.float32).to(device)

    # 创建数据加载器
    dataset = torch.utils.data.TensorDataset(emoji_ids, meaning_vecs)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 训练模型 - 使用批处理
    total_steps = epoches * len(dataloader)
    progress_bar = tqdm(total=total_steps, desc="Training Emoji2Vec")

    for epoch in range(epoches):
        epoch_loss = 0.0
        for batch_emoji_ids, batch_meaning_vecs in dataloader:
            # 前向传播
            predictions = model(batch_emoji_ids)
            # 计算损失
            loss = loss_fn(predictions, batch_meaning_vecs)
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            progress_bar.update(1)
            progress_bar.set_postfix(epoch=epoch, loss=loss.item(), avg_loss=epoch_loss/(progress_bar.n/len(dataloader)))

        # 每5个epoch保存一次检查点
        if epoch % 5 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_loss / len(dataloader)
            }
            #torch.save(checkpoint, f"./data/checkpoint_epoch_{epoch}.pth")

    progress_bar.close()

    # 获取所有emoji向量
    emoji_embeddings = {}
    for emoji, idx in emoji_to_id.items():
        with torch.no_grad():
            vec = model.embedding(torch.tensor([idx], device=device)).squeeze(0).cpu().numpy()
            emoji_embeddings[emoji] = vec

    # 保存结果
    emoji_list = list(emoji_embeddings.keys())
    embedding_matrix = np.stack([emoji_embeddings[e] for e in emoji_list])

    # 确保目录存在
    os.makedirs("./data", exist_ok=True)
    np.savez(cache_path, emojis=emoji_list, vectors=embedding_matrix)

    # 保存emoji到释义的映射
    emoji_meaning_map = {row['emoji']: row['meanings'] for _, row in df.iterrows()}
    print(emoji_meaning_map)

    return emoji_embeddings

# 使用示例
if __name__ == "__main__":
    # 从TXT文件生成emoji向量（多释义训练）
    txt_embeddings = generate_emoji_vectors(
        file_path="data/emoji.txt",
        from_txt=True,
        embedding_dim=128,
        epoches=100,
        batch_size=128,
        force_recompute=True
    )

    # 打印示例emoji及其释义
    print("\n示例emoji及其向量:")
    for i, (emoji, vec) in enumerate(txt_embeddings.items()):
        if i >= 5: break
        print(f"Emoji: {emoji}")
        print(f"Vector: {vec[:5]}...")  # 只打印前5维

    # # 加载emoji释义映射
    # meaning_data = np.load("./data/emoji_meanings_from_txt.npz", allow_pickle=True)
    # emojis = meaning_data['emojis']
    # meanings = meaning_data['meanings']
    # emoji_meaning_map = {e: m for e, m in zip(emojis, meanings)}
    #
    # print("\n示例emoji及其释义:")
    # for i, emoji in enumerate(emojis[:3]):
    #     print(f"{emoji}: {', '.join(emoji_meaning_map[emoji])}")
