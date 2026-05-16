#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import numpy as np
import cornac
from cornac.models import MF, NeuMF
from cornac.data import Reader
from cornac.eval_methods import BaseMethod
from cornac.models import MostPop, UserKNN, ItemKNN, MF, PMF, BPR, NeuMF, WMF, HPF, CVAE, VAECF, NMF, MLP
from cornac.metrics import MAE, RMSE
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_fscore_support, matthews_corrcoef
)


def load_data(dataset_name):
    """加载数据集"""
    reader = Reader()
    
    train_data = reader.read(f"datasets/{dataset_name}/train.txt", fmt='UIR', sep='\t')
    val_data = reader.read(f"datasets/{dataset_name}/validation.txt", fmt='UIR', sep='\t')
    test_data = reader.read(f"datasets/{dataset_name}/test.txt", fmt='UIR', sep='\t')
    
    # 打印数据类型和结构信息，帮助调试
    print(f"训练数据类型: {type(train_data)}")
    print(f"测试数据类型: {type(test_data)}")
    if hasattr(test_data, '__len__'):
        print(f"测试数据长度: {len(test_data)}")
        if hasattr(test_data, 'uid_map'):
            print(f"用户数量: {len(test_data.uid_map)}")
            print(f"物品数量: {len(test_data.iid_map)}")
    
    return train_data, val_data, test_data


def rating_to_three_class(rating):
    if rating >= 3.5:
        return 2  # positive
    elif rating > 2.5:
        return 1  # neutral
    else:
        return 0  # negative



def evaluate_classification(predictions, true_ratings):
    """评估三分类性能"""
    # 转换为三分类标签
    true_labels = [rating_to_three_class(r) for r in true_ratings]
    pred_labels = [rating_to_three_class(p) for p in predictions]
    class_names = ['negative', 'neutral', 'positive']
    
    # 核心分类指标
    print(f"\n{'='*60}")
    print(f"{'三分类评估指标':^60}")
    print(f"{'='*60}")
    
    # Accuracy 和 Balanced Accuracy
    accuracy = accuracy_score(true_labels, pred_labels)
    balanced_acc = balanced_accuracy_score(true_labels, pred_labels)
    
    f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    f1_weighted = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
    
    precision_macro = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
    recall_macro = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
    
    print(f"\n核心指标:")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  Balanced Accuracy: {balanced_acc:.4f}")
    print(f"  F1 (Macro):        {f1_macro:.4f}")
    print(f"  F1 (Weighted):     {f1_weighted:.4f}")
    
    metrics = {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
    }
    
    return metrics


def run_simple_classification(dataset_name, model_type='mf'):
    train_data, val_data, test_data = load_data(dataset_name)
    
    #if model_type == 'mf':
    #    model = MF(
    #        k=10,
    #        max_iter=100,
    #        learning_rate=0.01,
    #        lambda_reg=0.001,
    #        use_bias=True,
    #        verbose=True,
    #        seed=42
    #    )
    #else:  
    #    model = NeuMF(
    #        num_factors=8,
    #        layers=[32, 16, 8],
    #        act_fn="tanh",
    #        num_epochs=5,
    #        batch_size=256,
    #        lr=0.001,
    #        num_neg=50,
    #        verbose=True,
    #        seed=42
    #    )
            
    #model = MostPop()
    #model = UserKNN(k=20, similarity="cosine", weighting="bm25", name="UserKNN-BM25"),
    model = ItemKNN(k=20, similarity="cosine", name="ItemKNN-Cosine"),
    #model = BPR(k=50, max_iter=200, learning_rate=0.001, lambda_reg=0.001, verbose=True),


    eval_method = BaseMethod.from_splits(
        train_data=train_data,
        test_data=test_data,
        rating_threshold=0.0,
        exclude_unknowns=True,
        verbose=True
    )
    
    metrics = [MAE(), RMSE()]
    
    exp = cornac.Experiment(
        eval_method=eval_method,
        models=[model],
        metrics=metrics
    )
    exp.run()
    
    predictions = []
    true_ratings = []
    if hasattr(eval_method, 'test_set') and eval_method.test_set is not None:
        test_set = eval_method.test_set
        print(f"使用eval_method.test_set, 用户数: {len(test_set.uid_map)}, 物品数: {len(test_set.iid_map)}")
        
        if hasattr(test_set, 'uir_tuple'):
            u_indices, i_indices, ratings = test_set.uir_tuple
            
            for user_idx, item_idx, rating in zip(u_indices, i_indices, ratings):
                pred_rating = model.score(user_idx, item_idx)
                predictions.append(pred_rating)
                true_ratings.append(rating)
                print(f"用户: {user_idx}, 物品: {item_idx}, 预测评分: {pred_rating}, 真实评分: {rating}")
            
            print(f"从uir_tuple获取了 {len(predictions)} 个测试样本")
    evaluate_classification(predictions, true_ratings)
    return model


def main():
    parser = argparse.ArgumentParser(description='传统模型三分类评估')
    parser.add_argument('-d', '--dataset', default='Amazon/MoviesAndTV', 
                       help='数据集名称')
    parser.add_argument('-m', '--model', choices=['mf', 'neumf', 'both'], default='both',
                       help='选择模型')
    
    args = parser.parse_args()

    if args.model in ['mf', 'both']:
        run_simple_classification(args.dataset, 'mf')
        print("\n" + "="*50 + "\n")
    
    if args.model in ['neumf', 'both']:
        run_simple_classification(args.dataset, 'neumf')


if __name__ == "__main__":
    main()

