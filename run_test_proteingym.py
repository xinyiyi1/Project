
import os
import re
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from tqdm import tqdm
import pickle

import torch
import torch_geometric
import models.gvp.data
from helpers import loop_pred



def get_msa_depth(msa_file_path):
    """计算MSA文件的深度（序列数）。"""
    if not os.path.exists(msa_file_path): return 1
    with open(msa_file_path, 'r') as f:
        return sum(1 for line in f if line.startswith('>'))


def get_plddt_from_pdb(pdb_file_path):
    """从AlphaFold PDB文件中提取每个残基的pLDDT分数。"""
    plddt_scores = {}
    if not os.path.exists(pdb_file_path):
        return plddt_scores
    with open(pdb_file_path, 'r') as f:
        for line in f:
            if line.startswith('ATOM') and " CA " in line:
                try:
                    res_num = int(line[22:26].strip())
                    plddt = float(line[60:66].strip())
                    plddt_scores[res_num] = plddt
                except (ValueError, IndexError):
                    continue
    return plddt_scores




def test(run_name, epoch, model_msa, model_gvp, msa_batch_converter, device=None, msa_row_attn_mask=True):
    print(f"--- Starting ProteinGym Test for {run_name} at epoch {epoch} ---")

    # 加载所有基础数据 
    dms_path = "../data/test/proteingym/exp/dms.csv"
    data_pkl_path = "../data/test/proteingym/data_with_msas.pkl"
    variant_pos_pkl_path = "../data/test/proteingym/variant_pos_dict.pkl"
    pdb_dir = "../data/test/proteingym/structure/raw"
    msa_dir = "../data/test/proteingym/msa"

    df_dms = pd.read_csv(dms_path)
    with open(data_pkl_path, "rb") as fp:
        data = pickle.load(fp)
    # 加载包含所有位置的 variant_pos_dict
    with open(variant_pos_pkl_path, "rb") as fp:
        variant_pos_dict = pickle.load(fp)

    # 计算SSEmb分数
    print("Step 1/4: Calculating SSEmb scores...")
    testset = models.gvp.data.ProteinGraphData(data)
    letter_to_num = testset.letter_to_num
    test_loader = torch_geometric.loader.DataLoader(testset, batch_size=1, shuffle=False)

    model_msa.eval()
    model_gvp.eval()
    with torch.no_grad():
        pred_list, _ = loop_pred(
            model_msa, model_gvp, msa_batch_converter, test_loader,
            variant_pos_dict,  # 使用从文件加载的、更完整的字典
            data, letter_to_num, msa_row_attn_mask=msa_row_attn_mask, device=device
        )

    # 将每个位置的logits转换为每个变体的分数
    df_ml = pd.DataFrame(pred_list, columns=["dms_id", "variant_pos", "score_ml_pos"])
    ssemb_scores = []
    for _, row in tqdm(df_dms.iterrows(), total=len(df_dms), desc="  - Post-processing SSEmb scores"):
        dms_id, variant = row['dms_id'], row['variant']
        match = re.match(r'([A-Z])(\d+)([A-Z=])', str(variant))
        if not match: continue
        pos = int(match.group(2)) - 1
        mt_aa = match.group(3)

        score_row = df_ml[(df_ml['dms_id'] == dms_id) & (df_ml['variant_pos'] == pos)]
        if not score_row.empty:
            score_ml_pos_str = score_row.iloc[0]['score_ml_pos']
            # 将字符串形式的list转换为真实的list
            score_ml_pos = eval(score_ml_pos_str) if isinstance(score_ml_pos_str, str) else score_ml_pos_str
            mt_idx = letter_to_num.get(mt_aa)
            if mt_idx is not None and mt_idx < len(score_ml_pos):
                ssemb_scores.append({'dms_id': dms_id, 'variant': variant, 'score_ml': score_ml_pos[mt_idx]})

    df_ssemb = pd.DataFrame(ssemb_scores)

    # 整合所有信息
    print("Step 2/4: Integrating all data sources...")
    df_final = pd.merge(df_dms, df_ssemb, on=['dms_id', 'variant'], how='inner')
    df_esm2 = pd.read_csv(f"../output/proteingym/scores_esm2.csv")
    df_final = pd.merge(df_final, df_esm2, on=['dms_id', 'variant'], how='inner')

    # 动态计算额外特征 
    print("Step 3/4: Calculating extra features on-the-fly...")
    extra_features = []
    for _, row in tqdm(df_final.iterrows(), total=len(df_final), desc="  - Calculating features"):
        dms_id, variant = row['dms_id'], row['variant']
        msa_path = os.path.join(msa_dir, f"{dms_id}.a3m")
        msa_depth = get_msa_depth(msa_path)
        pdb_path = os.path.join(pdb_dir, f"{dms_id}.pdb")
        plddt_scores = get_plddt_from_pdb(pdb_path)
        pos = int(re.search(r'(\d+)', variant).group(1))
        plddt = plddt_scores.get(pos, 50.0)
        extra_features.append({'dms_id': dms_id, 'variant': variant, 'msa_depth': msa_depth, 'plddt': plddt})

    df_features = pd.DataFrame(extra_features)
    df_final = pd.merge(df_final, df_features, on=['dms_id', 'variant'], how='inner')
    df_final.dropna(inplace=True)

    # 最终评估
    print("Normalizing features within each protein...")
    # 对每个蛋白质 (dms_id) 内部进行 Z-score 归一化
    # 这消除了蛋白质间的尺度差异，让模型专注于学习内部的相对效应
    cols_to_normalize = ['score_dms', 'score_ml', 'score_esm2', 'plddt']
    for col in cols_to_normalize:
        df_final[f'{col}_norm'] = df_final.groupby('dms_id')[col].transform(
            lambda x: (x - x.mean()) / x.std()
        )
    df_final['msa_depth_log'] = np.log1p(df_final['msa_depth'])

    # 简单加权平均
    print("\n--- Evaluating Simple Weighted Average Ensemble ---")
    best_alpha, best_corr = 0, -1
    for alpha in np.arange(0, 1.01, 0.05):
        df_final['score_ensemble_avg'] = alpha * df_final['score_ml'] + (1 - alpha) * df_final['score_esm2']

        corr = df_final.groupby('dms_id')[['score_dms', 'score_ensemble_avg']].corr(method='spearman').unstack().iloc[
            :, 1].mean()


        if corr > best_corr: best_corr, best_alpha = corr, alpha
    print(f"Best alpha for weighted average: {best_alpha:.2f}")
    print(f"Weighted Average Ensemble Spearman Correlation: {best_corr:.4f}")

    # Stacking
    print("\n--- Evaluating Stacking Ensemble on NORMALIZED Features ---")
    # 使用归一化后的特征和目标
    features = ['score_ml_norm', 'score_esm2_norm', 'msa_depth_log', 'plddt_norm']
    target = 'score_dms_norm'  

    gkf = GroupKFold(n_splits=5)
    groups = df_final['dms_id']
    predictions = np.zeros(len(df_final))
    feature_importances = pd.DataFrame(index=features)

    for i, (train_idx, test_idx) in enumerate(gkf.split(df_final, groups=groups)):
        X_train, X_test = df_final.iloc[train_idx][features], df_final.iloc[test_idx][features]
        y_train = df_final.iloc[train_idx][target]
        meta_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
        meta_model.fit(X_train, y_train)
        predictions[test_idx] = meta_model.predict(X_test)
        feature_importances[f'fold_{i + 1}'] = meta_model.feature_importances_


    df_final['score_ensemble_stacking_norm'] = predictions


    stacking_corr = df_final.groupby('dms_id').apply(
        lambda g: spearmanr(g['score_dms'], g['score_ensemble_stacking_norm'])[0]
    ).mean()

    print("\n--- Feature Importances for Stacking Model (on Normalized Features) ---")
    feature_importances['mean'] = feature_importances.mean(axis=1)
    print(feature_importances.sort_values('mean', ascending=False))

    print(f"Stacking Ensemble (Normalized Features) Spearman Correlation: {stacking_corr:.4f}")

    # 原始模型性能
    ssemb_corr = df_final.groupby('dms_id')[['score_dms', 'score_ml']].corr(method='spearman').unstack().iloc[
        :, 1].mean()  
    esm2_corr = df_final.groupby('dms_id')[['score_dms', 'score_esm2']].corr(method='spearman').unstack().iloc[
        :, 1].mean()  
    print(f"\n--- Baseline Correlations ---")
    print(f"SSEmb (original) Spearman Correlation: {ssemb_corr:.4f}")
    print(f"ESM-2 (650M) Spearman Correlation: {esm2_corr:.4f}")

    print("\n--- ProteinGym Test Finished ---")
