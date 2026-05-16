import pickle

with open("datasets/Amazon/MoviesAndTV/reviews.pickle", "rb") as f:
    reviews = pickle.load(f)

print(f"=== reviews.pickle文件统计信息 ===")
print(f"总数据行数: {len(reviews)}")

print("前5条数据的template字段详情:")
for i, review in enumerate(reviews[:5]):
    print(review)
    if 'template' in review:
        template = review['template']
        print(f"\n{i}: 特征='{template[0]}', 文本='{template[2][:50]}...'")
    else:
        print(f"\n{i}: 没有template字段")

