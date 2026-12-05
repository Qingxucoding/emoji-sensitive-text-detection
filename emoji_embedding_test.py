from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os
import numpy as np
import pandas as pd
import re
import ast
from collections import defaultdict
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
def generate_emoji_vectors(file_path="./data/emoji_combination_list.csv",
                           from_txt=False,
                           force_recompute=False):
    """
    生成emoji向量，直接使用SentenceTransformer对释义进行编码并平均，不进行训练
    :param file_path: 数据文件路径
    :param from_txt: 是否从TXT读取
    :param force_recompute: 是否强制重新计算
    :return: {emoji: 向量}
    """

    cache_suffix = "_from_txt" if from_txt else ""
    cache_path = f"./data/emoji_embeddings{cache_suffix}.npz"

    if os.path.exists(cache_path) and not force_recompute:
        print(f"[INFO] Found cached file: {cache_path}, loading emoji vectors...")
        data = np.load(cache_path, allow_pickle=True)
        emoji_list = data['emojis']
        vectors = data['vectors']
        return {e: v for e, v in zip(emoji_list, vectors)}

    # 加载数据
    if from_txt:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.readlines()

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

        data = [{'emoji': emoji, 'meanings': list(meanings)} for emoji, meanings in emoji_to_meanings.items()]
        df = pd.DataFrame(data)

    else:
        df = pd.read_csv(file_path)
        df['emoji_chars'] = df['emoji_chars'].apply(ast.literal_eval)
        df['titles'] = df['titles'].apply(ast.literal_eval)

        data = []
        for _, row in df.iterrows():
            for emoji in row['emoji_chars']:
                data.append({'emoji': emoji, 'meanings': row['titles']})
        df = pd.DataFrame(data)

    # 编码所有释义
    print(f"[INFO] Loading SentenceTransformer on {device}...")
    text_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device)
    emoji_embeddings = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Encoding emoji meanings"):
        emoji = row['emoji']
        meanings = row['meanings']
        vectors = text_model.encode(meanings)
        avg_vector = np.mean(vectors, axis=0)
        emoji_embeddings[emoji] = avg_vector

    # 保存为npz
    os.makedirs("./data", exist_ok=True)
    emoji_list = list(emoji_embeddings.keys())
    embedding_matrix = np.stack([emoji_embeddings[e] for e in emoji_list])
    np.savez(cache_path, emojis=emoji_list, vectors=embedding_matrix)

    return emoji_embeddings
