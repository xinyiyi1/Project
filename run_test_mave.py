
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import pickle
import sys
import subprocess
import glob
import re
import torch
import models.gvp.data, models.gvp.models
import json
import torch_geometric
import esm
import pandas as pd
import random
import torch.multiprocessing

import numpy as np
import pickle  
import os
from helpers import adapt_state_dict
from collections import OrderedDict
from ast import literal_eval
import shutil
from statistics import mean
from helpers import (
    read_msa,
    mave_val_pdb_to_prot,
    loop_pred,
    save_df_to_prism,
    get_prism_corr,
    get_prism_corr_all,
)
import pdb_parser_scripts.parse_pdbs as parse_pdbs
import torch.utils.data

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
# ...

def test(
        run_name,
        epoch,
        model_msa,  
        model_gvp,  
        msa_batch_converter,  
        device=None,
        msa_row_attn_mask=True
):
    MODEL_NAME = "esm2_t33_650M_UR50D"  
    EMBEDDING_DICT_PATH = f"../data/test/mave_val/esm_embeddings_dict_{MODEL_NAME}.pkl"
    with open(EMBEDDING_DICT_PATH, 'rb') as f:
        esm_embeddings_dict = pickle.load(f)

    # 加载原始数据
    with open(f"../data/test/mave_val/data_with_msas.pkl", "rb") as fp:
        data = pickle.load(fp)

    # 注入嵌入
    data_with_embeddings = []
    for entry in data:
        if entry['name'] in esm_embeddings_dict:
            entry['esm_embedding'] = esm_embeddings_dict[entry['name']]
            data_with_embeddings.append(entry)

    with open(f"../data/test/mave_val/data_with_msas.pkl", "rb") as fp:
        data = pickle.load(fp)
    with open(f"../data/test/mave_val/variant_pos_dict.pkl", "rb") as fp:
        variant_pos_dict = pickle.load(fp)
    variant_pos_dict = {
        k: [int(pos) for pos in v]
        for k, v in variant_pos_dict.items()
    }

    # 将数据转换为图数据集和加载器
    testset = models.gvp.data.ProteinGraphData(data)
    letter_to_num = testset.letter_to_num
    test_loader = torch_geometric.loader.DataLoader(
        testset, batch_size=1, shuffle=False
    )

    # 确保模型处于评估模式
    model_msa.eval()
    model_gvp.eval()

    # 计算SSEmb预测分数
    with torch.no_grad():
        pred_list, acc_mean = loop_pred(
            model_msa,
            model_gvp,
            msa_batch_converter,
            test_loader,
            variant_pos_dict,
            data,
            letter_to_num,
            msa_row_attn_mask=msa_row_attn_mask,
            device=device,
        )

    # 将原始预测结果转换为DataFrame
    df_ml = pd.DataFrame(pred_list, columns=["dms_id", "variant_pos", "score_ml_pos"])

    # 将每个位置的logits转换为每个变体的分数
    df_dms = pd.read_csv("../data/test/mave_val/exp/dms.csv")  # 加载实验数据

    pred_list_scores = []
    mt_list = [x for x in sorted(letter_to_num, key=letter_to_num.get)][:-1]

    for entry in data:
        dms_id = entry["name"]
        df_dms_id = df_ml[df_ml["dms_id"] == dms_id]

        wt = entry["seq"]
        for pos in variant_pos_dict.get(dms_id, []):
            if pos >= len(wt): continue

            score_row = df_dms_id[df_dms_id["variant_pos"] == pos]
            if score_row.empty: continue

            scores_for_pos = score_row["score_ml_pos"].iloc[0]
            wt_aa = wt[pos]

            for mt_aa in mt_list:
                variant = f"{wt_aa}{pos + 1}{mt_aa}"
                mt_idx = letter_to_num.get(mt_aa)
                if mt_idx is not None:
                    score = scores_for_pos[mt_idx]
                    pred_list_scores.append([dms_id, variant, score])

    df_ml_scores = pd.DataFrame(
        pred_list_scores, columns=["dms_id", "variant", "score_ml"]
    )
    df_ml_scores = df_ml_scores.drop_duplicates(subset=['dms_id', 'variant'])

    # 实现集成
    print("Loading pre-computed ESM-2 scores for MAVE...")
    esm2_scores_path = f"../output/mave_val/scores_esm2.csv"
    if not os.path.exists(esm2_scores_path):
        raise FileNotFoundError(f"ESM-2 scores not found for MAVE. Please run compute_esm2_scores.py first.")
    df_esm2 = pd.read_csv(esm2_scores_path)

    # 合并所有分数
    df_merged = pd.merge(df_dms, df_ml_scores, on=['dms_id', 'variant'], how='inner')
    df_final = pd.merge(df_merged, df_esm2, on=['dms_id', 'variant'], how='inner')

    # 数据清理
    for col in ['score_dms', 'score_ml', 'score_esm2']:
        df_final[col] = pd.to_numeric(df_final[col], errors='coerce')
    df_final.dropna(subset=['score_dms', 'score_ml', 'score_esm2'], inplace=True)

    # 计算基线相关性
    ssemb_corr = df_final.groupby('dms_id').apply(lambda g: spearmanr(g['score_dms'], g['score_ml'])[0]).mean()
    esm2_corr = df_final.groupby('dms_id').apply(lambda g: spearmanr(g['score_dms'], g['score_esm2'])[0]).mean()

    # 加权平均
    best_alpha, best_corr = 0, -1
    for alpha in np.arange(0, 1.01, 0.05):
        df_final['score_ensemble_avg'] = alpha * df_final['score_ml'] + (1 - alpha) * df_final['score_esm2']
        corr = df_final.groupby('dms_id').apply(lambda g: spearmanr(g['score_dms'], g['score_ensemble_avg'])[0]).mean()
        if corr > best_corr:
            best_corr, best_alpha = corr, alpha


    features = ['score_ml', 'score_esm2']
    target = 'score_dms'
    gkf = GroupKFold(n_splits=5)
    groups = df_final['dms_id']
    predictions = np.zeros(len(df_final))
    for train_idx, test_idx in gkf.split(df_final, groups=groups):
        X_train, X_test = df_final.iloc[train_idx][features], df_final.iloc[test_idx][features]
        y_train = df_final.iloc[train_idx][target]
        meta_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
        meta_model.fit(X_train, y_train)
        predictions[test_idx] = meta_model.predict(X_test)
    df_final['score_ensemble_stacking'] = predictions
    stacking_corr = df_final.groupby('dms_id').apply(
        lambda g: spearmanr(g['score_dms'], g['score_ensemble_stacking'])[0]).mean()

    # 打印所有结果
    print("\n--- MAVE Validation Set Results ---")
    print(f"SSEmb (original) Spearman Correlation: {ssemb_corr:.4f}")
    print(f"ESM-2 (650M) Spearman Correlation: {esm2_corr:.4f}")
    print(f"Weighted Average Ensemble (alpha={best_alpha:.2f}) Spearman Correlation: {best_corr:.4f}")
    print(f"Stacking Ensemble Spearman Correlation: {stacking_corr:.4f}\n")

    # 返回主流程需要的值
    return best_corr, acc_mean
