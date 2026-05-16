import random
import gzip
import json
from tqdm import tqdm
from collections import defaultdict
import numpy as np
from datasets import load_dataset
import os
import pickle

def preprocess_raw_5core(fname, reviews_path=None, meta_path=None, output_dir=None, sample_rate_override=None):
    random.seed(0)
    np.random.seed(0)

    def _open_any(path):
        if path.endswith('.gz'):
            return gzip.open(path, 'rt', encoding='utf-8')
        return open(path, 'r', encoding='utf-8')

    if reviews_path and meta_path:
        print("Load Meta Data (local)")
        meta_dict = {}
        with _open_any(meta_path) as f:
            for line in tqdm(f):
                try:
                    l = json.loads(line)
                except Exception:
                    continue
                asin = l.get('asin')
                if not asin:
                    continue
                title = l.get('title')
                desc = l.get('description')
                # 标准化 description 到 list/字符串第一个元素
                if desc is None:
                    desc_norm = None
                elif isinstance(desc, list):
                    desc_norm = desc if desc else None
                elif isinstance(desc, str):
                    desc_norm = [desc]
                else:
                    desc_norm = None
                meta_dict[asin] = [title, desc_norm]

        # 2) 读取 Reviews（本地），构造 dataset['train'/'valid'/'test'] 列表
        print("Load Reviews (local)")
        user_events = defaultdict(list)  # user -> list of (asin, timestamp)
        with _open_any(reviews_path) as f:
            for line in tqdm(f):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                uid = r.get('reviewerID')
                asin = r.get('asin')
                ts = r.get('unixReviewTime') or r.get('unixReviewTime'.lower())
                if not uid or not asin or ts is None:
                    continue
                user_events[uid].append((asin, int(ts)))

        # 对每个用户按时间排序并切分
        dataset = {'train': [], 'valid': [], 'test': []}
        for uid, evs in user_events.items():
            evs.sort(key=lambda x: x[1])
            if len(evs) == 1:
                # 只有一个样本：放到 test，保持与“最后两条做valid/test”的思路兼容
                train_part, valid_part, test_part = [], [], evs[-1:]
            elif len(evs) == 2:
                train_part, valid_part, test_part = [], [evs[-2]], [evs[-1]]
            else:
                train_part, valid_part, test_part = evs[:-2], [evs[-2]], [evs[-1]]

            for asin, ts in train_part:
                dataset['train'].append({'user_id': uid, 'parent_asin': asin, 'timestamp': ts})
            for asin, ts in valid_part:
                dataset['valid'].append({'user_id': uid, 'parent_asin': asin, 'timestamp': ts})
            for asin, ts in test_part:
                dataset['test'].append({'user_id': uid, 'parent_asin': asin, 'timestamp': ts})

    if output_dir is None:
        output_dir = f'./../data_{fname}'
    os.makedirs(output_dir, exist_ok=True)

    # 4) 建用户/物品映射与时间字典（与原逻辑保持一致）
    usermap = dict()
    usernum = 0
    itemmap = dict()
    itemnum = 0
    User = defaultdict(list)
    User_s = {'train': defaultdict(list), 'valid': defaultdict(list), 'test': defaultdict(list)}
    id2asin = dict()
    time_dict = defaultdict(dict)

    for t in ['train', 'valid', 'test']:
        d = dataset[t]
        for l in tqdm(d):
            user_id = l['user_id']
            asin = l['parent_asin']

            if user_id in usermap:
                userid = usermap[user_id]
            else:
                usernum += 1
                userid = usernum
                usermap[user_id] = userid

            if asin in itemmap:
                itemid = itemmap[asin]
            else:
                itemnum += 1
                itemid = itemnum
                itemmap[asin] = itemid

            User[userid].append(itemid)
            User_s[t][userid].append(itemid)
            id2asin[itemid] = asin
            time_dict[itemid][userid] = l['timestamp']

    # 5) 采样（保持原逻辑，可被覆盖）
    sample_size = int(len(User.keys()))
    print('num users raw', sample_size)
    default_sample_rate = {
        'Movies_and_TV': 0.05,
        'Electronics': 0.05,
        'Industrial_and_Scientific': 1.0,
        'CDs_and_Vinyl': 0.33,
    }
    if sample_rate_override is not None:
        sample_ratio = sample_rate_override
    else:
        sample_ratio = default_sample_rate.get(fname, 1.0)

    use_key = random.sample(list(User.keys()), int(sample_size * sample_ratio)) if sample_ratio < 1.0 else list(User.keys())
    print('num sample user', len(use_key))

    # 6) 统计并过滤（与原逻辑一致）
    CountU = defaultdict(int)
    CountI = defaultdict(int)

    usermap_final = dict()
    itemmap_final = dict()
    usernum_final = 0
    itemnum_final = 0
    use_key_dict = defaultdict(int)
    use_train_dict = defaultdict(int)
    for key in use_key:
        use_key_dict[key] = 1
        for t in ['train', 'valid', 'test']:
            for i_ in User_s[t][key]:
                CountI[i_] += 1
                CountU[key] += 1

    text_dict = {'time': defaultdict(dict), 'description': {}, 'title': {}}
    for t in ['train', 'valid', 'test']:
        d = dataset[t]
        use_id = defaultdict(int)
        f = open(os.path.join(output_dir, f'{fname}_{t}.txt'), 'w')
        for l in tqdm(d):
            user_id = l['user_id']
            asin = l['parent_asin']
            user_id_ = usermap[user_id]
            if use_id[user_id_] == 0:
                use_id[user_id_] = 1
            else:
                continue

            if use_key_dict[user_id_] == 1 and CountU[user_id_] > 4:

                use_items = []
                for it in User_s[t][user_id_]:
                    if CountI[it] > 4:
                        use_items.append(it)
                if t == 'train':
                    if len(use_items) > 4:
                        use_train_dict[user_id_] = 1
                        if user_id_ in usermap_final:
                            userid = usermap_final[user_id_]
                        else:
                            usernum_final += 1
                            userid = usernum_final
                            usermap_final[user_id_] = userid
                        for it in use_items:
                            if it in itemmap_final:
                                itemid = itemmap_final[it]
                            else:
                                itemnum_final += 1
                                itemid = itemnum_final
                                itemmap_final[it] = itemid

                            asin_ = id2asin[it]
                            meta = meta_dict.get(asin_, [None, None])
                            dsc = meta[1]
                            if dsc is None or len(dsc) == 0:
                                text_dict['description'][itemid] = 'Empty description'
                            else:
                                text_dict['description'][itemid] = dsc[0]

                            title_ = meta[0]
                            if title_ is None:
                                text_dict['title'][itemid] = 'Empty title'
                            elif isinstance(title_, str) and len(title_) == 0:
                                text_dict['title'][itemid] = 'Empty title'
                            else:
                                text_dict['title'][itemid] = title_

                            text_dict['time'][itemid][userid] = time_dict[it][user_id_]
                            f.write('%d %d\n' % (userid, itemid))
                else:
                    if use_train_dict[user_id_] == 1:
                        for it in User_s[t][user_id_]:
                            if CountI[it] > 4:
                                if user_id_ in usermap_final:
                                    userid = usermap_final[user_id_]
                                else:
                                    usernum_final += 1
                                    userid = usernum_final
                                    usermap_final[user_id_] = userid
                                if it in itemmap_final:
                                    itemid = itemmap_final[it]
                                else:
                                    itemnum_final += 1
                                    itemid = itemnum_final
                                    itemmap_final[it] = itemid

                                asin_ = id2asin[it]
                                meta = meta_dict.get(asin_, [None, None])
                                dsc = meta[1]
                                if dsc is None or len(dsc) == 0:
                                    text_dict['description'][itemid] = 'Empty description'
                                else:
                                    text_dict['description'][itemid] = dsc[0]
                                title_ = meta[0]
                                if title_ is None:
                                    text_dict['title'][itemid] = 'Empty title'
                                elif isinstance(title_, str) and len(title_) == 0:
                                    text_dict['title'][itemid] = 'Empty title'
                                else:
                                    text_dict['title'][itemid] = title_

                                text_dict['time'][itemid][userid] = time_dict[it][user_id_]
                                f.write('%d %d\n' % (userid, itemid))
        f.close()
        with open(os.path.join(output_dir, 'text_name_dict.json.gz'), 'wb') as tf:
            pickle.dump(text_dict, tf)

    del text_dict
    del meta_dict
    if not (reviews_path and meta_path):
        del dataset

if __name__ == '__main__':
    preprocess_raw_5core('All_Beauty', reviews_path='data/amazon_review/raw/All_Beauty/All_Beauty.data.jsonl', 
    meta_path='data/amazon_review/raw/All_Beauty/meta_All_Beauty.jsonl', output_dir='data/amazon_review/processed/All_Beauty', 
    sample_rate_override=0.05)