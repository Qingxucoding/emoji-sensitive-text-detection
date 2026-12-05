from tqdm import tqdm
import re
from utils import *
from sklearn.model_selection import train_test_split
from gensim.models import Word2Vec
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import json
from emoji_embedding import generate_emoji_vectors
# 读取数据集
def read_data(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        text_data = f.readlines()

    dataset = [s.strip().split('\t', 1) for s in text_data]
    dataset = [data for data in dataset if len(data) == 2 and data[1].strip()]

    tag = [data[0] for data in dataset]
    text = [data[1] for data in dataset]

    return tag, text

# 将数据集划分为训练集和测试集
def divide_dataset(tag, vector):
    train_vector, test_vector, train_tag, test_tag = train_test_split(vector, tag, test_size=0.5, random_state=42)

    return train_vector, test_vector, train_tag, test_tag

# 文本清洗
def clean_text(dataset):
    import regex  ##new：把emoji保留下来
    # 加载停用词
    stopwords_file = 'data/hit_stopwords.txt'
    with open(stopwords_file, 'r', encoding='utf-8') as file:
        stopwords = {line.strip() for line in file}

    cleaned_text = []
    length_feature = []  # 存储长度特征的列表

    for text in tqdm(dataset, desc='Cleaning text'):
        import unicodedata
        # NEW 正规化
        text = unicodedata.normalize('NFKC', text)

        # 1. 初步清洗：保留中文、字母、数字、emoji  同时也删除了零宽字符
        clean = regex.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s\p{Emoji}]', '', text)

        # 2. 去除停用词
        cleaned_chars = []
        for char in clean:
            if char not in stopwords:
                cleaned_chars.append(char)
        clean_text = ''.join(cleaned_chars).strip()

        # 3. 检查是否存在长度>8的字符/数字串
        has_long_token = 0
        # 使用正则表达式查找连续的数字或字母组合/网址
        matches = regex.finditer(r'(https?://[^\s]+|www\.[^\s]+|[a-zA-Z0-9]{9,})', clean_text)
        if any(match for match in matches):
            has_long_token = 1
        # 保证处理后的文本只剩下不含停用词的中文+emoji
        clean_text = regex.sub(r'[^\u4e00-\u9fa5\p{Emoji}]', '', clean_text)
        length_feature.append(has_long_token)
        cleaned_text.append(clean_text)

    print('Cleaned text samples:', cleaned_text[:5])
    print('Length features samples:', length_feature[:5])
    return cleaned_text, length_feature


'''
def clean_text(dataset):
    import regex ##new：把emoji保留下来
    cleaned_text = []
    for text in tqdm(dataset, desc='Cleaning text'):
        clean = regex.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\p{Emoji}]', '', text)
        cleaned_text.append(clean.strip())
    print('Cleaned text:', cleaned_text[:100])
    return cleaned_text'''

# 停用词处理和文本分割
'''
def tokenize_and_remove_stopwords(dataset):
    stopwords_file = 'data/hit_stopwords.txt'
    with open(stopwords_file, 'r', encoding='utf-8') as file:
        stopwords = {line.strip() for line in file}

    tokenized_text = []
    for text in tqdm(dataset, desc='Tokenizing and removing stopwords'):
        cleaned_text = ''.join([char for char in text if char not in stopwords and re.search("[\u4e00-\u9fa5]", char)])
        tokenized_text.append(cleaned_text)
    print(tokenized_text)
    return tokenized_text
'''


'''
def tokenize_and_remove_stopwords(dataset):
    # 保持你的原始停用词文件路径不变
    import emoji
    stopwords_file = 'data/hit_stopwords.txt'
    with open(stopwords_file, 'r', encoding='utf-8') as file:
        stopwords = {line.strip() for line in file}

    tokenized_text = []
    for text in tqdm(dataset, desc='Tokenizing and removing stopwords'):
        # 先提取文本中所有Emoji（处理多字符Emoji）
        emoji_chars = []
        for ec in emoji.emoji_list(text):
            emoji_chars.append(text[ec['match_start']:ec['match_end']])

        # 处理每个字符
        cleaned_chars = []
        i = 0
        while i < len(text):
            char = text[i]

            # 检查是否是Emoji（处理多字节Emoji）
            is_emoji_char = False
            for emoji_str in emoji_chars:
                if text.startswith(emoji_str, i):
                    cleaned_chars.append(emoji_str)  # 保留完整Emoji
                    i += len(emoji_str)
                    is_emoji_char = True
                    break

            if not is_emoji_char:
                # 非Emoji字符：检查是否为中文且不在停用词中
                if (re.search("[\u4e00-\u9fa5]", char) and char not in stopwords):
                    cleaned_chars.append(char)
                i += 1

        tokenized_text.append(''.join(cleaned_chars))
    print(tokenized_text)
    return tokenized_text'''

# 为每个汉字生成初始特征向量
def generate_w2v_vectors(tokenized_text, d=100):
    model = Word2Vec(sentences=tokenized_text, vector_size=d, window=5, min_count=1, sg=0)
    word_vectors = model.wv

    w2v_vectors = {}
    for tokens in tqdm(tokenized_text, desc='Generating word vectors'): #tokens是长句
        #print(tokens.shape)
        for word in tokens:
            if word not in w2v_vectors.keys():
                w2v_vectors[word] = word_vectors[word]
    return w2v_vectors

def generate_basic_char_vectors(tokenized_text):
    """
    对给定句子列表中的所有独立汉字进行编码，并返回 {字符: 向量} 字典。
    :param tokenized_text: List[str]，多个已分词（或原始）句子
    :return: dict，{char: embedding_vector}
    """
    from sentence_transformers import SentenceTransformer
    import torch

    # 加载模型并移动到 GPU（如可用）
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    if torch.cuda.is_available():
        model.to(torch.device("cuda"))

    # 提取所有唯一字符（汉字或其他单字）
    unique_chars = set()
    for sentence in tokenized_text:
        for char in sentence:
            unique_chars.add(char)

    unique_chars = list(unique_chars)

    # 编码所有字符
    embeddings = model.encode(unique_chars, convert_to_numpy=True, show_progress_bar=True)
    return dict(zip(unique_chars, embeddings))


# 为语料库中不曾存在的汉字生成字符向量并动态更新语料库
def update(w2v_vectors, text, character):
    model = Word2Vec(sentences=text, vector_size=  100, window=5, min_count=1, sg=0)
    word_vectors = model.wv
    w2v_vectors[character] = word_vectors[character]

    return w2v_vectors

# 自定义保存/加载 numpy 向量为 json-friendly 格式
def save_char_vectors(filename, vectors):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump({k: v.tolist() for k, v in vectors.items()}, f, ensure_ascii=False)

def load_char_vectors(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}

# 根据字符相似性网络生成最终的字嵌入向量
def generate_char_vectors(chinese_characters, w2v_vectors, sim_mat, text, chinese_characters_count, threshold=0.6, force_recompute: bool = False):
    cache_file = 'data/char_vectors.json'
    if os.path.exists(cache_file) and not force_recompute:
        print(f"[INFO] Found cached file: {cache_file}. Loading char vectors...")
        return load_char_vectors(cache_file)

    char_vectors = {}
    for i in tqdm(range(len(chinese_characters)), desc='Generating char vectors'):
        character = chinese_characters[i]
        similar_group = []
        for j in range(len(sim_mat[i])):
            if sim_mat[i][j] >= threshold:
                similar_group.append(chinese_characters[j])
        sum_count = 0
        emb = np.zeros_like(w2v_vectors[list(w2v_vectors.keys())[0]])  # 初始化一个全零向量
        for c in similar_group:
            if c not in w2v_vectors.keys():
                #update(w2v_vectors, text, c)
                continue
            emb += int(chinese_characters_count[c]) * w2v_vectors[c] #注意chinese_characters_count[c]是str类型
            sum_count += int(chinese_characters_count[c])
        emb /= sum_count if sum_count else 1  # 避免除以0
        char_vectors[character] = emb
    save_char_vectors(cache_file, char_vectors)
    return char_vectors

# 根据字嵌入向量生成句子嵌入向量（相似度是靠算出来的，并没有用自注意力机制）
def generate_sentence_vectors(texts, char_vectors, d,force_recompute: bool = False):
    cache_file = 'data/sentence_vectors.npy'
    if os.path.exists(cache_file) and not force_recompute :
        print(f"[INFO] Found cached file: {cache_file}. Loading sentence vectors...")
        return np.load(cache_file, allow_pickle=True)
    sentence_vectors = []
    for text in tqdm(texts, desc='Generating sentence vectors'):
        alpha = np.zeros((len(text), len(text))) #存储第 i 个字符和第 j 个字符之间的余弦相似度
        for i in range(len(text)):
            for j in range(len(text)):
                #alpha[i][j] = alpha[j][i] = np.dot(char_vectors[text[i]], char_vectors[text[j]]) / np.sqrt(d)
                char_i = text[i]
                char_j = text[j]
                if char_i in char_vectors and char_j in char_vectors:
                    sim = np.dot(char_vectors[char_i], char_vectors[char_j]) / np.sqrt(d)
                else:
                    sim = 0.2  # 或者用 np.nan，取决于你后续是否需要忽略缺失值
                alpha[i][j] = alpha[j][i] = sim

        # 注意力权重矩阵 alpha_hat 经过 Softmax将值映射到[0,1]
        alpha_hat = np.zeros_like(alpha)
        for i in range(len(text)):
            for j in range(len(text)):
                alpha_hat[i][j] = alpha_hat[j][i] = np.exp(alpha[i][j]) / np.sum(alpha[i])

        #m是句子的embedding,是多个token部分求和
        m = np.zeros((d,))  # 初始化一个全零向量
        for i in range(len(text)):
            mi = np.zeros((d,))
            for j in range(len(text)):
                if text[j] not in char_vectors: #处理不在表中的emoji
                    continue
                else:
                    mi += alpha_hat[i][j] * char_vectors[text[j]]
            m += mi
        sentence_vectors.append(m / d)

    sentence_vectors = np.array(sentence_vectors)
    np.save(cache_file, sentence_vectors)
    return sentence_vectors

# 垃圾文本分类
def spam_classification(train_tags, train_word_vectors, test_word_vectors):
    # 打开注释，样本平衡
    oversampler = RandomOverSampler(sampling_strategy='auto', random_state=42)
    train_word_vectors, train_tags = oversampler.fit_resample(train_word_vectors, train_tags)

    # logistic_repression = LogisticRegression()
    # logistic_repression.fit(np.array(train_word_vectors), np.array(train_tags))
    # predictions = logistic_repression.predict(test_word_vectors)

    from sklearn.svm import SVC  # 或使用 LinearSVC
    # 创建 SVM 分类器（默认使用 RBF 核，可以调整 kernel 参数）
    svm_classifier = SVC(kernel='linear')  # 线性核，适用于高维特征（如词向量）
    # 或者使用 LinearSVC（优化过的线性 SVM，速度更快）
    # svm_classifier = LinearSVC()
    svm_classifier.fit(np.array(train_word_vectors), np.array(train_tags))
    predictions = svm_classifier.predict(test_word_vectors)

    return predictions

def evaluation(test_tags, predictions):
    # 输出混淆矩阵和分类报告
    cm = confusion_matrix(np.array(test_tags), np.array(predictions))
    print("混淆矩阵:")
    print(cm)

    report = classification_report(np.array(test_tags), np.array(predictions))
    print("分类报告:")
    print(report)



if __name__ == "__main__":
    tag, text = read_data('data/dataset.txt')
    chinese_characters, chinese_characters_count, chinese_characters_code = count_chinese_characters(text, 'data/hanzi.txt')
    sim_mat = compute_sim_mat(chinese_characters, chinese_characters_code)


    # new：将clean_text和tokenize_and_remove_stopwords合二为一
    cleaned_text, feature = clean_text(text)
    #w2v_vectors = generate_w2v_vectors(cleaned_text,d=100)
    w2v_vectors = generate_basic_char_vectors(cleaned_text)#输出的是384维向量

    ##new: emoji
    #可以使用emoji_combination_list.csv/emoji.txt进行训练
    emoji_vectors = generate_emoji_vectors(file_path="./data/emoji.txt", embedding_dim=384, force_recompute=1, from_txt=True)  #emoji_combination_list.csv
    char_vectors = generate_char_vectors(chinese_characters, w2v_vectors, sim_mat, text, chinese_characters_count,force_recompute=1)

    char_vectors = normalize_vectors(char_vectors)
    emoji_vectors = normalize_vectors(emoji_vectors)
    #print(len(emoji_vectors),len(emoji_vectors[list(emoji_vectors.keys())[0]])) #411*100
    char_vectors.update(emoji_vectors)# 合并 emoji 向量到字符向量字典中

    sentence_vectors = generate_sentence_vectors(cleaned_text, char_vectors,force_recompute=1,d=384)
    feature = np.array(feature).reshape(-1, 1)  # 转为列向量 (n_samples, 1)
    # 特征水平拼接
    combined_vector = np.hstack([sentence_vectors, feature])
    print(len(sentence_vectors))
    print(len(tag))
    train_vectors, test_vectors, train_tag, test_tag = divide_dataset(tag, sentence_vectors)

    predictions = spam_classification(train_tag, train_vectors, test_vectors)

    evaluation(test_tag, predictions)
