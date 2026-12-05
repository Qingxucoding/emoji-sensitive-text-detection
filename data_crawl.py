from bs4 import BeautifulSoup
import pandas as pd
import os
# 读取上传的文件内容

# 文件夹路径
folder_path = "./source_data_emoji/"

# 收集所有以 combine_list*.devtools 命名的文件
file_list = [os.path.join(folder_path, fname) for fname in os.listdir(folder_path) if fname.startswith("combine_list") and fname.endswith(".devtools")]
print(f"Found {len(file_list)} files in {folder_path}.")
# 筛选所有 emoji 列表项
results = []

for file_path in file_list:
    with open(file_path, 'r', encoding=' -8') as f:
        html_content = f.read()

    # 使用 BeautifulSoup 解析 HTML
    soup = BeautifulSoup(html_content, 'html.parser')


    for li in soup.find_all("li", class_="row"):
        emoji_div = li.find("div", class_="emoji")
        if not emoji_div:
            continue

        emojis = []
        titles = []
        unicode_codes = []

        for a in emoji_div.find_all("a", class_="emoji_link"):
            emoji_char = a.get_text(strip=True)
            title = a.get("title", "")
            href = a.get("href", "")
            unicode_part = href.split('/')[-1] if href else ''
            emojis.append(emoji_char)
            titles.append(title)
            unicode_codes.append(unicode_part)

        # 提取中文组合词
        name_span = li.find("span", class_="col small text-center")
        combined_name = name_span.get_text(strip=True) if name_span else ''
        combined_emoji = ''.join(emojis)

        results.append({
            "emoji_chars": emojis,
            "titles": titles,
            "unicode_codes": unicode_codes,
            "combined_name": combined_name,
            "combined_emoji": combined_emoji
        })

# 转为 DataFrame 以便查看
df = pd.DataFrame(results)
print(df.shape)
print(df.head())
# 保存为 CSV 文件
output_csv_path = "./data/emoji_combination_list.csv"
df.to_csv(output_csv_path, index=False, encoding='utf-8')
