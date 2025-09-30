import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
import models.gvp.data, models.gvp.models
from datetime import datetime
import tqdm
import copy
from functools import partial
from Bio import SeqIO
import itertools
from typing import List, Tuple
import string
import random
import glob
import io
import os
import csv
import re
import esm
import logging
import pickle
import pandas as pd
import numpy as np
import subprocess
import json
from collections import OrderedDict

print = partial(print, flush=True)
import torch.multiprocessing
import torch.distributed as dist

torch.multiprocessing.set_sharing_strategy("file_system")
import pdb_parser_scripts.parse_pdbs as parse_pdbs
from PrismData import PrismParser, VariantData
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_auc_score
import pytz
from visualization import plot_scatter, plot_hist
from models.msa_transformer.model import MSATransformer
from models.gvp.models import SSEmbGNN


mave_val_pdb_to_prot = {
    "5BON": "NUD15",
    "4QO1": "P53",
    "1CVJ": "PABP",
    "1WYW": "SUMO1",
    "3OLM": "RL401",
    "6NYO": "RL401",
    "3SO6": "LDLRAP1",
    "4QTA": "MAPK",
    "1D5R": "PTEN",
    "2H11": "TPMT",
    "1R9O": "CP2C9",
}
def load_models(run_name, epoch, device):
    """
    一个辅助函数，用于加载SSEmb模型和MSA转换器。
    """
    print(f"Loading models for run '{run_name}' at epoch {epoch}...")

    # --- 1. 加载 MSA Transformer ---
    model_msa_path = f"../output/train/models/msa_transformer/{run_name}_msa_transformer_{epoch}.pt"
    if not os.path.exists(model_msa_path):
        raise FileNotFoundError(f"MSA Transformer model file not found at: {model_msa_path}")

    _, msa_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    msa_batch_converter = msa_alphabet.get_batch_converter()
    model_msa = MSATransformer()
    state_dict_msa = torch.load(model_msa_path, map_location=device)

    # 【使用工具函数】
    adapted_state_dict = adapt_state_dict(state_dict_msa)

    model_msa.load_state_dict(adapted_state_dict, strict=True)
    model_msa = model_msa.to(device)
    model_msa.eval()
    print("MSA Transformer loaded successfully.")

    # --- 2. 加载 GVP-GNN ---
    model_gvp_path = f"../output/train/models/gvp/{run_name}_gvp_{epoch}.pt"
    if not os.path.exists(model_gvp_path):
        raise FileNotFoundError(f"GVP-GNN model file not found at: {model_gvp_path}")

    node_dim = (256, 64)
    edge_dim = (32, 1)
    model_gvp = SSEmbGNN((6, 3), node_dim, (32, 1), edge_dim)

    # 加载状态字典并移除DDP的 'module.' 前缀
    state_dict_gvp = torch.load(model_gvp_path, map_location=device)
    model_dict_gvp = OrderedDict()
    for k, v in state_dict_gvp.items():
        if k.startswith("module."):
            model_dict_gvp[k[7:]] = v
        else:
            model_dict_gvp[k] = v

    model_gvp.load_state_dict(model_dict_gvp, strict=True)
    model_gvp = model_gvp.to(device)
    model_gvp.eval()
    print("GVP-GNN loaded successfully.")

    return model_msa, model_gvp, msa_batch_converter
def adapt_state_dict(pretrained_dict):
    new_dict = {}
    for k, v in pretrained_dict.items():
        # 处理 DDP 前缀
        k = k.replace("module.", "")
        # 处理 ESM 原生键名
        k = re.sub(r"^encoder\.sentence_encoder\.", "", k)
        # 处理行注意力层
        k = re.sub(
            r"layers\.(\d+)\.self_attn\.(.*)",
            r"layers.\1.row_self_attention.layer.\2",
            k
        )
        # 处理列注意力层（如有）
        k = re.sub(
            r"layers\.(\d+)\.column_self_attn\.(.*)",
            r"layers.\1.col_self_attention.layer.\2",
            k
        )
        new_dict[k] = v
    return new_dict
def remove_insertions(sequence: str):
    """Removes any insertions into the sequence. Needed to load aligned sequences in an MSA."""
    deletekeys = dict.fromkeys(string.ascii_lowercase)
    deletekeys["."] = None
    deletekeys["*"] = None
    translation = str.maketrans(deletekeys)
    return sequence.translate(translation)


def read_msa(filename: str) -> List[Tuple[str, str]]:
    """Reads the first nseq sequences from an MSA file, automatically removes insertions."""
    return [
        (record.description, remove_insertions(str(record.seq)))
        for record in SeqIO.parse(filename, "fasta")
    ]

def prepare_mave_val(num_ensemble=5):
    # Copy PRISM DMS data to exp dir
    dms_filenames = glob.glob("../data/test/mave_val/raw/*.txt")
    for dms_filename in dms_filenames:
        shutil.copy(dms_filename, "../data/test/mave_val/exp/")

    # Load data
    dms_filenames = sorted(glob.glob(f"../data/test/mave_val/exp/*.txt"))
    df_dms_list = []
    for dms_filename in dms_filenames:
        try:
            print(f"Processing DMS file: {dms_filename}")
            df_dms = pd.read_csv(
                dms_filename,
                comment="#",
                sep='\s+',
                engine='python',
                header=0,  # 确保第一行为列名
                names=["variant", "score_dms"]  # 显式指定列名
            )
            dms_id = dms_filename.split("/")[-1].split("_")[1]
            df_dms.insert(0, "dms_id", dms_id)
            df_dms_list.append(df_dms)
        except pd.errors.ParserError as e:
            print(f"格式错误 in {dms_filename}: {e}")
            raise
        except Exception as e:
            print(f"未知错误 in {dms_filename}: {e}")
            raise

    df_dms = pd.concat(df_dms_list, ignore_index=True)
    df_dms.to_csv("../data/test/mave_val/exp/dms.csv", index=False)

    ## Pre-process PDBs
    pdb_dir = "../data/test/mave_val/structure"
    subprocess.run(
        [
            "pdb_parser_scripts/clean_pdbs.sh",
            str(pdb_dir),
        ]
    )
    parse_pdbs.parse(pdb_dir)

    # Load structure data
    print("Loading models and data...")
    with open(f"{pdb_dir}/coords.json") as json_file:
        data = json.load(json_file)
    json_file.close()

    ## Compute MSAs
    #sys.path += [":/projects/prism/people/skr526/mmseqs/bin"]
    #subprocess.run(
    #    [
    #        "colabfold_search",
    #        f"{pdb_dir}/seqs.fasta",
    #        "/projects/prism/people/skr526/databases",
    #        "../data/test/mave_val/msa/",
    #    ]
    #)
    #subprocess.run(["python", "merge_and_sort_msas.py", "../data/test/mave_val/msa"])

    # Load MSA data
    msa_filenames = sorted(glob.glob(f"../data/test/mave_val/msa/*.a3m"))
    mave_msa_sub = {}
    for i, f in enumerate(msa_filenames):
        name = f.split("/")[-1].split(".")[0]
        mave_msa_sub[name] = []
        for j in range(num_ensemble):
            msa = read_msa(f)
            msa_sub = [msa[0]]
            k = min(len(msa) - 1, 16 - 1)
            msa_sub += [msa[i] for i in sorted(random.sample(range(1, len(msa)), k))]
            mave_msa_sub[name].append(msa_sub)

    # Add MSAs to data
    for entry in data:
        entry["msa"] = mave_msa_sub[entry["name"]]

    # Change data names
    for entry in data:
        entry["name"] = mave_val_pdb_to_prot[entry["name"]]

    # Make variant pos dict
    variant_pos_dict = {}
    for entry in data:
        seq = entry["seq"]
        variant_pos_dict[entry["name"]] = list(range(len(seq)))

    # Save data and dict of variant positions
    with open(f"../data/test/mave_val/data_with_msas.pkl","wb") as fp:
        pickle.dump(data, fp)

    with open(f"../data/test/mave_val/variant_pos_dict.pkl","wb") as fp:
        pickle.dump(variant_pos_dict, fp)

def prepare_proteingym(num_ensemble=5, skip_clean_pdbs=False):
    # Define and save list of validation assays to be excluded
    val_list = [
        "NUD15_HUMAN_Suiter_2020",
        "TPMT_HUMAN_Matreyek_2018",
        "CP2C9_HUMAN_Amorosi_abundance_2021",
        "P53_HUMAN_Kotler_2018",
        "PABP_YEAST_Melamed_2013",
        "SUMO1_HUMAN_Weile_2017",
        "RL401_YEAST_Roscoe_2014",
        "PTEN_HUMAN_Mighell_2018",
        "MK01_HUMAN_Brenan_2016",
    ]

    with open(f"../data/test/proteingym/val_list.pkl","wb") as fp:
        pickle.dump(val_list, fp)

    # Load data
        # 加载DMS数据
        dms_filenames = sorted(glob.glob("../data/test/proteingym/raw/ProteinGym_substitutions/*.csv"))
        df_dms_list = []

        for dms_filename in dms_filenames:
            dms_id = os.path.basename(dms_filename).split(".")[0]
            if dms_id in val_list:
                continue

            try:
                # 使用pandas正确读取CSV
                df = pd.read_csv(dms_filename)

                # 确定变异列和分数列
                variant_col = next((col for col in df.columns if 'mutant' in col.lower()), None)
                score_col = next((col for col in df.columns if 'dms_score' in col.lower()), None)

                if not variant_col or not score_col:
                    print(f"在 {dms_filename} 中未找到变异或分数列")
                    continue

                # 添加数据集的所有行
                for _, row in df.iterrows():
                    # 只添加变异和分数，不添加其他列
                    df_dms_list.append([dms_id, row[variant_col], row[score_col]])

                print(f"已添加数据集 {dms_id} ({len(df)} 个变异)")

            except Exception as e:
                print(f"处理文件 {dms_filename} 时出错: {str(e)}")

        # 创建DataFrame并保存
        os.makedirs("../data/test/proteingym/exp", exist_ok=True)
        output_csv = "../data/test/proteingym/exp/dms.csv"

        # 创建DataFrame时确保正确列名
        df_dms = pd.DataFrame(df_dms_list, columns=["dms_id", "variant", "score_dms"])

        # 检查是否有重复行
        if df_dms.duplicated().any():
            print(f"发现 {df_dms.duplicated().sum()} 个重复行，正在去重...")
            df_dms = df_dms.drop_duplicates()

        df_dms.to_csv(output_csv, index=False)
        print(f"数据已保存至 {output_csv}")
        print(f"总变异数: {len(df_dms)}")

        # 打印数据集统计信息
        print("\n数据集统计:")
        dataset_counts = df_dms.groupby('dms_id').size()
        print(dataset_counts)

        # 检查特定数据集
        target_dataset = "A0A140D2T1_ZIKV_Sourisseau_growth_2019"
        if target_dataset in df_dms['dms_id'].unique():
            subset = df_dms[df_dms['dms_id'] == target_dataset]
            print(f"\n{target_dataset} 数据集:")
            print(f"变异数量: {len(subset)}")
            print(f"前5个变异:\n{subset.head()}")
        else:
            print(f"\n未找到数据集: {target_dataset}")
            print("可用数据集:", df_dms['dms_id'].unique())
        pdb_dir = "/home/zhaom/PycharmProjects/_2023_Blaabjerg_SSEmb/data/test/proteingym/structure"
        # PDB预处理
        if not skip_clean_pdbs:
            pdb_dir = "/home/zhaom/PycharmProjects/_2023_Blaabjerg_SSEmb/data/test/proteingym/structure"
            subprocess.run(["pdb_parser_scripts/clean_pdbs.sh", str(pdb_dir)])
            logging.info("PDB文件清理完成")
        else:
            logging.info("跳过PDB清理")

        # 加载结构数据
        try:
            with open(f"{pdb_dir}/coords.json") as f:
                data_all = json.load(f)
        except FileNotFoundError:
            logging.error(f"结构文件 {pdb_dir}/coords.json 不存在")
            data_all = []
        data = [x for x in data_all if x.get("name") not in val_list]

        # 加载MSA数据
        msa_dir = "../data/test/proteingym/msa/"
        msa_files = sorted(glob.glob(os.path.join(msa_dir, "*.a3m")))
        mave_msa_sub = {}
        for f in msa_files:
            try:
                # 使用正确的read_msa函数解析MSA
                msa = read_msa(f)  # 替换原来的msa_file.readlines()

                if len(msa) < 1:
                    logging.warning(f"Empty MSA file: {f}")
                    continue

                name = os.path.basename(f).split(".")[0]
                mave_msa_sub[name] = []

                for _ in range(num_ensemble):
                    msa_sub = [msa[0]]  # 保留第一个序列

                    if len(msa) > 1:
                        # 随机采样其他序列
                        sampled_indices = random.sample(range(1, len(msa)), min(15, len(msa) - 1))
                        msa_sub += [msa[i] for i in sampled_indices]

                    mave_msa_sub[name].append(msa_sub)

            except Exception as e:
                logging.error(f"Error processing MSA file {f}: {str(e)}")

        # 关联MSA与结构数据
        for entry in data:
            entry_name = entry.get("name")
            if entry_name in mave_msa_sub:
                entry["msa"] = mave_msa_sub[entry_name]
            else:
                logging.warning(f"未找到 {entry_name} 的MSA数据")

        # 构建变体位置字典
        variant_pos_dict = {}
        for entry in data:
            seq = entry["seq"]
            dms_id = entry["name"]
            pos_list = []

            # 获取该dms_id对应的所有变异
            variants = [row[1] for row in df_dms_list if row[0] == dms_id]

            for variant in variants:
                # 处理单点突变和多点突变
                matches = re.findall(r'([A-Za-z])(\d+)([A-Za-z])', variant)
                if matches:
                    for m in matches:
                        pos_list.append(int(m[1]))  # 直接存储位置数字

            # 去重并排序
            variant_pos_dict[dms_id] = sorted(set(pos_list))

        # 保存数据
        with open("../data/test/proteingym/data_with_msas.pkl", "wb") as f:
            pickle.dump(data, f)
        with open("../data/test/proteingym/variant_pos_dict.pkl", "wb") as f:
            pickle.dump(variant_pos_dict, f)

def prepare_proteingym_default():
    """
    准备 ProteinGym 数据集的默认数据。
    具体实现逻辑需根据项目需求补充。
    """
    print("Preparing ProteinGym default data...")
    # 示例实现（需根据实际需求调整）
    # TODO: 补充具体逻辑

def prepare_proteingym_bad():
    """
    准备 ProteinGym 数据集中的错误数据。
    具体实现逻辑需根据项目需求补充。
    """
    # 示例实现（需根据实际需求调整）
    print("Preparing ProteinGym bad data...")
    # TODO: 补充具体逻辑

def save_df_to_prism(df, run_name, dms_id):
    # Initialize
    parser = PrismParser()

    # Print to PRISM format
    df_prism = df[["variant", "score_ml"]].reset_index(drop=True)

    # Get current CPH time
    timestamp = datetime.now(pytz.timezone("Europe/Copenhagen")).strftime(
        "%Y-%m-%d %H:%M"
    )

    metadata = {
        "version": 1,
        "protein": {
            "name": "Unknown",
            "organism": "Unknown",
            "uniprot": "Unknown",
            "sequence": "".join([x for x in list(df_prism["variant"].str[0])[::20]]),
            "first_residue_number": 1,
            "pdb": "Unknown",
            "chain": "Unknown",
        },
        "columns": {"score_ml": "SSEmb prediction"},
        "created": {f"{timestamp} (CPH time) - lasse.blaabjerg@bio.ku.dk"},
    }

    # Write data
    dataset = VariantData(metadata, df_prism)
    dataset.add_index_columns()
    prism_filename = f"../output/mave_val/prism_{dms_id}_ssemb_{run_name}.txt"
    parser.write(prism_filename, dataset, comment_lines="")


def get_prism_corr(dms_id, run_name):
    # Initialize
    parser = PrismParser()

    # Load PRISM file - Experimental
    prism_pred = f"../data/test/mave_val/exp/prism_{dms_id}_dms.txt"
    df_prism_dms = parser.read(prism_pred)
    len_dms = len(df_prism_dms.dataframe)

    # Load PRISM file - SSEmb prediction
    prism_pred = f"../output/mave_val/prism_{dms_id}_ssemb_{run_name}.txt"
    df_prism_ssemb = parser.read(prism_pred)

    # Merge PRISM files
    df_total = df_prism_dms.merge([df_prism_ssemb], merge="inner").dataframe
    len_total = len(df_total)
    print(
        f"{dms_id} number of MAVE data points lost during merging: {len_dms-len_total}"
    )

    # Get correlation
    x = df_total["score_dms_00"].values
    y = df_total["score_ml_01"].values
    spearman_r_ssemb = stats.spearmanr(x, y)[0]
    print(f"{dms_id}: SSEmb spearman correlation vs. MAVE is: {spearman_r_ssemb:.3f}")
    return spearman_r_ssemb


def get_prism_corr_all(dms_id, run_name):
    # Initialize
    parser = PrismParser()

    # Load PRISM file - Experimental
    prism_pred = f"../data/test/mave_val/exp/prism_{dms_id}_dms.txt"
    df_prism_dms = parser.read(prism_pred)
    len_dms = len(df_prism_dms.dataframe)

    # Load PRISM file - SSEmb prediction
    prism_pred = f"../output/mave_val/prism_{dms_id}_ssemb_{run_name}.txt"
    df_prism_ssemb = parser.read(prism_pred)

    # Load PRISM file - GEMME
    prism_pred = f"../data/test/mave_val/gemme/prism_gemme_{dms_id}.txt"
    df_prism_gemme = parser.read(prism_pred)

    # Load PRISM file - Rosetta
    prism_pred = f"../data/test/mave_val/rosetta/prism_rosetta_{dms_id}.txt"
    df_prism_rosetta = parser.read(prism_pred)

    # Merge PRISM files
    df_total = df_prism_dms.merge(
        [df_prism_ssemb, df_prism_gemme, df_prism_rosetta], merge="inner"
    ).dataframe
    len_total = len(df_total)
    print(
        f"{dms_id} number of MAVE data points lost during merging: {len_dms-len_total}"
    )

    # Get correlation
    x = df_total["score_dms_00"].values
    y = df_total["score_ml_01"].values
    spearman_r_ssemb = stats.spearmanr(x, y)[0]
    print(f"{dms_id}: SSEmb spearman correlation vs. MAVE is: {spearman_r_ssemb:.3f}")

    x = df_total["score_dms_00"].values
    y = df_total["gemme_score_02"].values
    spearman_r_gemme = stats.spearmanr(x, y)[0]
    print(f"{dms_id}: GEMME spearman correlation vs. MAVE is: {spearman_r_gemme:.3f}")

    x = df_total["score_dms_00"].values
    y = df_total["mean_ddG_03"].values
    spearman_r_rosetta = stats.spearmanr(x, y)[0]
    print(
        f"{dms_id}: Rosetta spearman correlation vs. MAVE is: {spearman_r_rosetta:.3f}"
    )

    # Make scatter plot
    plot_scatter(df_total, dms_id, run_name, "mave_val")

    # Make histogram plot
    plot_hist(df_total, dms_id, run_name, "mave_val")
    return spearman_r_ssemb, spearman_r_gemme, spearman_r_rosetta


def scannet_collate_fn(batch):
    emb = batch[0]["emb"].unsqueeze(0)
    label = batch[0]["label"].unsqueeze(0)
    prot_weight = batch[0]["prot_weight"]
    return emb, label, prot_weight


def mask_seq_and_msa(
    seq,
    msa_batch_tokens,
    coord_mask,
    device,
    mask_size=0.15,
    mask_tok=0.60,
    mask_col=0.20,
    mask_rand=0.10,
    mask_same=0.10,
):
    # Get masked positions
    assert mask_tok + mask_col + mask_rand + mask_same == 1.00
    indices = torch.arange(len(seq), device=device)
    indices_mask = indices[coord_mask]  # Only consider indices within coord mask
    indices_mask = indices_mask[torch.randperm(indices_mask.size(0))]
    mask_pos_all = indices_mask[: int(len(indices_mask) * mask_size)]

    mask_pos_tok = mask_pos_all[: int(len(mask_pos_all) * mask_tok)]
    mask_pos_col = mask_pos_all[
        int(len(mask_pos_all) * (mask_tok)) : int(
            len(mask_pos_all) * (mask_tok + mask_col)
        )
    ]
    mask_pos_rand = mask_pos_all[
        int(len(mask_pos_all) * (mask_tok + mask_col)) : int(
            len(mask_pos_all) * (mask_tok + mask_col + mask_rand)
        )
    ]

    # Do masking - MSA level
    msa_batch_tokens_masked = msa_batch_tokens.clone()
    msa_batch_tokens_masked[:, 0, mask_pos_tok + 1] = 32  # Correct for <cls> token
    msa_batch_tokens_masked[:, :, mask_pos_col + 1] = 32  # Correct for <cls> token
    msa_batch_tokens_masked[:, 0, mask_pos_rand + 1] = torch.randint(
        low=4, high=24, size=(len(mask_pos_rand),), device=device
    )  # Correct for <cls> token, draw random standard amino acids

    # Do masking - seq level
    seq_masked = seq.clone()
    mask_pos_tok_all = torch.cat((mask_pos_tok, mask_pos_col))
    seq_masked[mask_pos_tok_all] = 20
    seq_masked[mask_pos_rand] = torch.randint(
        low=0, high=20, size=(len(mask_pos_rand),), device=device
    )

    return seq_masked, msa_batch_tokens_masked, mask_pos_all


def forward(
    model_msa,
    model_gvp,
    msa_batch_tokens_masked,
    seq_masked,
    batch,
    msa_row_attn_mask=True,
    mask_pos=None,
    loss_fn=None,
    batch_prots=None,
    get_logits_only=False,
):
    # Make MSA Transformer predictions
    if msa_row_attn_mask == True:
        msa_transformer_pred = model_msa(
                        msa_batch_tokens_masked, repr_layers=[12],
                        self_row_attn_mask=batch.dist_mask
                        )
    elif msa_row_attn_mask == False:
        msa_transformer_pred = model_msa(
                        msa_batch_tokens_masked, repr_layers=[12])
    msa_emb = msa_transformer_pred["representations"][12][0, 0, 1:, :]

    # Make GVP predictions
    h_V = (batch.node_s, batch.node_v)
    h_E = (batch.edge_s, batch.edge_v)
    logits = model_gvp(h_V, batch.edge_index, h_E, msa_emb, seq_masked, batch.esm_embedding)

    if get_logits_only == True:
        # Return logits
        return logits
    else:
        # Compute and return loss
        logits, seq = logits[mask_pos], batch.seq[mask_pos]
        loss_value = loss_fn(logits, seq)
        loss_value = loss_value / batch_prots
        return loss_value, logits, seq


def loop_trainval(
    model_msa,
    model_gvp,
    msa_batch_converter,
    dataloader,
    batch_prots,
    epoch,
    rank,
    epoch_finetune_msa,
    msa_row_attn_mask=True,
    optimizer=None,
    scaler=None,
):
    # Initialize
    t = tqdm.tqdm(dataloader)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_correct, total_count = 0, 0, 0

    # Initialize models and optimizer
    if optimizer == None:
        model_gvp = model_gvp.module
        if epoch >= epoch_finetune_msa:
            model_msa = model_msa.module
    else:
        optimizer.zero_grad(set_to_none=True)

    # Loop over proteins
    for i, batch in enumerate(t):
        print(f"Rank {rank} - Computing predictions for protein: {batch.name[0]}")

        with torch.cuda.amp.autocast(
            enabled=True
        ):  # OBS: This seems to be necessary for GVPLarge model close to convergence?
            # Move data to device
            batch = batch.to(rank)

            # Subsample MSA
            msa_sub = [batch.msa[0][0]]  # Always get query
            k = min(len(batch.msa[0]) - 1, 16 - 1)
            msa_sub += [
                batch.msa[0][j]
                for j in sorted(random.sample(range(1, len(batch.msa[0])), k))
            ]

            # Tokenize MSA
            msa_batch_labels, msa_batch_strs, msa_batch_tokens = msa_batch_converter(
                msa_sub
            )
            msa_batch_tokens = msa_batch_tokens.to(rank)

            # Mask sequence
            seq_masked, msa_batch_tokens_masked, mask_pos = mask_seq_and_msa(
                batch.seq, msa_batch_tokens, batch.mask, rank
            )

            if optimizer:
                if (i + 1) % batch_prots == 0 or (i + 1) == len(
                    t
                ):  # Accumulate gradients and update every n'th protein or last iteration
                    # Forward pass
                    loss_value, logits, seq = forward(
                        model_msa,
                        model_gvp,
                        msa_batch_tokens_masked,
                        seq_masked,
                        batch,
                        msa_row_attn_mask=msa_row_attn_mask,
                        mask_pos=mask_pos,
                        loss_fn=loss_fn,
                        batch_prots=batch_prots,
                    )

                    # Backprop
                    scaler.scale(loss_value).backward()

                    # Optimizer step
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        itertools.chain(
                            model_msa.parameters(),
                            model_gvp.parameters(),
                        ),
                        1.0,
                    )  # Clip gradients
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                    # Create barrier
                    dist.barrier()
                else:
                    if epoch < epoch_finetune_msa:
                        with model_gvp.no_sync():
                            # Forward pass
                            loss_value, logits, seq = forward(
                                model_msa,
                                model_gvp,
                                msa_batch_tokens_masked,
                                seq_masked,
                                batch,
                                msa_row_attn_mask=msa_row_attn_mask,
                                mask_pos=mask_pos,
                                loss_fn=loss_fn,
                                batch_prots=batch_prots,
                            )

                            # Backprop
                            scaler.scale(loss_value).backward()
                    else:
                        with model_gvp.no_sync():
                            with model_msa.no_sync():
                                # Forward pass
                                loss_value, logits, seq = forward(
                                    model_msa,
                                    model_gvp,
                                    msa_batch_tokens_masked,
                                    seq_masked,
                                    batch,
                                    msa_row_attn_mask=msa_row_attn_mask,
                                    mask_pos=mask_pos,
                                    loss_fn=loss_fn,
                                    batch_prots=batch_prots,
                                )

                                # Backprop
                                scaler.scale(loss_value).backward()
            else:
                # Forward pass
                loss_value, logits, seq = forward(
                    model_msa,
                    model_gvp,
                    msa_batch_tokens_masked,
                    seq_masked,
                    batch,
                    msa_row_attn_mask=msa_row_attn_mask,
                    mask_pos=mask_pos,
                    loss_fn=loss_fn,
                    batch_prots=batch_prots,
                )

        # Update loss etc.
        num_nodes = len(mask_pos)
        total_loss += loss_value.detach()
        total_count += num_nodes
        pred = torch.argmax(logits, dim=-1).detach().cpu().numpy()
        true = seq.detach().cpu().numpy()
        total_correct += (pred == true).sum()
        t.set_description("%.5f" % float(total_loss / total_count))
        torch.cuda.empty_cache()

    return total_loss / total_count, total_correct / total_count


def loop_pred(
        model_msa,
        model_gvp,
        msa_batch_converter,
        dataloader,
        variant_pos_dict,
        data,
        letter_to_num,
        msa_row_attn_mask=True,
        device=None,
):
    # Initialize
    t = tqdm.tqdm(dataloader)
    pred_list = []
    total_correct, total_count = 0, 0
    num_to_letter = {v: k for k, v in letter_to_num.items()}

    # Loop over proteins
    for i, batch in enumerate(t):
        with torch.cuda.amp.autocast(enabled=True):
            # Move data to device
            batch = batch.to(device)

            # Get sequence as string
            seq_str = "".join([num_to_letter.get(a.item(), "X") for a in batch.seq])

            # Get positions to evaluate
            positions = variant_pos_dict[batch.name[0]]  # Now a list of integers
            seq_len = len(batch.seq)

            # Process each position
            for pos in positions:
                if pos >= seq_len:  # Safety check
                    print(f"Warning: Position {pos} out of range for {batch.name[0]} (len={seq_len})")
                    continue

                print(f"Processing {batch.name[0]} pos {pos + 1}/{seq_len}")

                # Get wildtype amino acid
                wt_aa = seq_str[pos]
                wt = letter_to_num.get(wt_aa, -1)
                score_ml_pos_ensemble = torch.zeros((len(batch.msa[0]), 20), device=device)
                if not (0 <= wt < 20):
                    # tqdm.write(f"  - Skipping position {pos+1} in {batch.name[0]} due to non-standard wild-type: {wt_aa} (index: {wt})")
                    continue
                # Handle long sequences with sliding window
                if seq_len > 1024 - 1:
                    window_size = 1024 - 1
                    lower = max(pos - window_size // 2, 0)
                    upper = min(pos + window_size // 2 + 1, seq_len)

                    # Create fragment
                    data_frag = copy.deepcopy(data[i])
                    data_frag["seq"] = data[i]["seq"][lower:upper]
                    data_frag["coords"] = data[i]["coords"][lower:upper]
                    data_frag["msa"] = [
                        [(desc, seq[lower:upper]) for desc, seq in msa_sub]
                        for msa_sub in data[i]["msa"]
                    ]
                    batch_frag = models.gvp.data.ProteinGraphData([data_frag])[0]
                    batch_frag = batch_frag.to(device)
                    batch_frag.msa = [batch_frag.msa]
                    batch_frag.name = [batch_frag.name]
                    pos_frag = pos - lower
                else:
                    batch_frag = batch
                    pos_frag = pos

                # Ensemble over MSA subsamples
                for j, msa_sub in enumerate(batch_frag.msa[0]):
                    # Tokenize MSA
                    _, _, msa_tokens = msa_batch_converter(msa_sub)
                    msa_tokens = msa_tokens.to(device)

                    # Mask position
                    msa_tokens_masked = msa_tokens.clone()
                    if pos_frag + 1 < msa_tokens_masked.size(2):
                        msa_tokens_masked[:, 0, pos_frag + 1] = 32  # Mask token
                    else:
                        print(f"Position {pos_frag + 1} out of bounds in MSA")
                        continue

                    # Mask sequence
                    seq_masked = batch_frag.seq.clone()
                    seq_masked[pos_frag] = 20  # Mask index

                    # Forward pass
                    logits = forward(
                        model_msa,
                        model_gvp,
                        msa_tokens_masked,
                        seq_masked,
                        batch_frag,
                        msa_row_attn_mask=msa_row_attn_mask,
                        get_logits_only=True,
                    )
                    logits_pos = logits[pos_frag, :]

                    # Compute accuracy
                    pred = torch.argmax(logits_pos).item()
                    true = batch_frag.seq[pos_frag].item()
                    if pred == true:
                        total_correct += 1 / len(batch_frag.msa[0])

                    # Compute scores
                    nlls_pos = -torch.log_softmax(logits_pos, dim=-1)
                    score_ml_pos_ensemble[j, :] = nlls_pos[wt] - nlls_pos

                # Average over ensemble
                score_ml_pos = torch.mean(score_ml_pos_ensemble, dim=0)
                pred_list.append([
                    batch.name[0],
                    int(pos),  # Ensure Python int
                    score_ml_pos.cpu().numpy().tolist()
                ])
                total_count += 1

    return pred_list, total_correct / max(total_count, 1)  # Avoid division by zero


def loop_getemb(model_msa, model_gvp, msa_batch_converter, dataloader, device=None):
    # Initialize
    t = tqdm.tqdm(dataloader)
    emb_dict = {}

    for i, batch in enumerate(t):
        batch = batch.to(device)

        with torch.cuda.amp.autocast(enabled=True):
            # Get frozen embeddings
            msa_sub = batch.msa[0]
            msa_batch_labels, msa_batch_strs, msa_batch_tokens = msa_batch_converter(
                msa_sub
            )
            msa_batch_tokens = msa_batch_tokens.to(device)

            # Make MSA Transformer predictions
            msa_batch_tokens_masked = msa_batch_tokens.detach().clone()
            seq = batch.seq.clone()
            msa_transformer_pred = model_msa(
                msa_batch_tokens_masked,
                repr_layers=[12],
                self_row_attn_mask=batch.dist_mask,
            )
            msa_emb = msa_transformer_pred["representations"][12][0, 0, 1:, :]

            # Make GVP predictions
            h_V = (batch.node_s, batch.node_v)
            h_E = (batch.edge_s, batch.edge_v)
            emb_allpos = model_gvp(
                h_V, batch.edge_index, h_E, msa_emb, seq, get_emb=True
            )

            # Update dict
            emb_dict[batch.name[0]] = emb_allpos

    return emb_dict


def loop_scannet_trainval(
    model_transformer, dataloader, device=None, optimizer=None, batch_prots=None
):
    # Initialize
    t = tqdm.tqdm(dataloader)
    total_loss, total_correct, total_count = 0, 0, 0
    acc_prots = []
    matthews_prots = []
    perplexity_prots = []
    pred_list = []
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    for i, (emb, label, prot_weight) in enumerate(t):
        # print(f"{i+1}/{len(t)}")

        # Transfer to GPU
        emb, label = emb.to(device), label.to(device)

        # Make Transformer prediction
        emb = emb.transpose(1, 0)  # B x N x H --> N x B x H
        label_pred = model_transformer(emb)
        weights = torch.ones(label.reshape(-1).size(), device=label.device)
        weights[label.reshape(-1) == 1] = 4
        loss_value = loss_fn(label_pred.reshape(-1), label.reshape(-1).float())
        loss_value = torch.mean(loss_value * weights)
        loss_value = loss_value * prot_weight

        if optimizer:
            loss_value.backward()

            # Gradient accumulation
            if ((i + 1) % batch_prots == 0) or (i + 1 == len(dataloader)):
                optimizer.step()
                optimizer.zero_grad()

        # Update loss etc.
        num_nodes = int(label.reshape(-1).size()[0])
        total_loss += loss_value.detach() * num_nodes
        total_count += num_nodes
        pred = torch.round(torch.sigmoid(label_pred.reshape(-1))).detach().cpu().numpy()
        true = label.reshape(-1).detach().cpu().numpy()
        total_correct += (pred == true).sum()
        t.set_description("%.4f" % float((pred == true).sum() / num_nodes))
        torch.cuda.empty_cache()

    return total_loss / total_count, total_correct / total_count


def loop_scannet_test(model_transformer, dataloader, device=None):
    # Initialize
    t = tqdm.tqdm(dataloader)
    total_loss, total_correct, total_count = 0, 0, 0
    acc_prots = []
    matthews_prots = []
    perplexity_prots = []
    pred_list = []

    total_label = torch.empty(0).to(device)
    total_label_pred = torch.empty(0).to(device)

    for i, (emb, label, _) in enumerate(t):
        # print(f"{i+1}/{len(t)}")

        # Transfer to GPU
        emb, label = emb.to(device), label.to(device)

        # Make Transformer prediction
        emb = emb.transpose(1, 0)  # B x N x H --> N x B x H
        label_pred = model_transformer(emb)

        # Apply sigmoid and concat
        total_label = torch.cat((total_label, label.reshape(-1)))
        total_label_pred = torch.cat((total_label_pred, label_pred.reshape(-1)))

    # Compute AUCPR
    precision, recall, thresholds = precision_recall_curve(
        total_label.detach().cpu().numpy(), total_label_pred.detach().cpu().numpy()
    )
    return precision, recall

def compute_auc_group(group):
    protein_scores = group['score']
    protein_labels = group['label_bin']
    try:
        result = roc_auc_score(y_true=protein_labels, y_score=protein_scores)
    except:
        result = np.nan
    return result