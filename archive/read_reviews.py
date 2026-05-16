import json

def read_reviews(file_path, max_lines=10):
    """读取 reviews_Movies_and_TV.json 并输出每一行"""
    print(f"读取文件: {file_path}\n")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if max_lines and i > max_lines:
                break
            
            review = json.loads(line.strip())
            print(f"=== 第 {i} 行 ===")
            print(json.dumps(review, indent=2, ensure_ascii=False))
            print()


if __name__ == "__main__":
    read_reviews("reviews_Movies_and_TV.json", max_lines=5)

