import os
import sys
import subprocess
import torch
from fontTools.misc.timeTools import epoch_diff

import models.gvp.data, models.gvp.models
import json
import os
import numpy as np
import torch_geometric
from functools import partial
import esm
import random
import glob

import re

print = partial(print, flush=True)
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_system")
from models.msa_transformer.model import MSATransformer
from models.gvp.models import SSEmbGNN
import pickle
from visualization import (
    plot_mave_corr_vs_depth,
)
from helpers import (
    read_msa,
    loop_trainval,
    prepare_mave_val,
    prepare_proteingym,
    prepare_proteingym_bad,
    prepare_proteingym_default,
    adapt_state_dict,
)
import run_test_mave, run_test_proteingym, run_test_rocklin, run_pipeline_scannet, run_test_clinvar
import torch.utils.data
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from Bio.Align import substitution_matrices  # 替换 Bio.SubsMat 为 Bio.Align.substitution_matrices

# DEVICES = [3, 4, 5, 6, 7, 8, 9]
DEVICES = [0]
os.environ["CUDA_VISIBLE_DEVICES"] = ", ".join([str(x) for x in DEVICES])


# 新增：参数名适配函数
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


def setup(rank, world_size):
    """
    初始化分布式训练环境。
    :param rank: 当前进程的排名
    :param world_size: 总进程数
    """
    os.environ["MASTER_ADDR"] = "localhost"  # 设置主节点地址
    os.environ["MASTER_PORT"] = "1111"  # 设置主节点端口
    dist.init_process_group("nccl", rank=rank, world_size=world_size)  # 初始化进程组


def prepare(dataset, rank, world_size, batch_size=1, pin_memory=False, num_workers=0, train=False):
    """
    准备数据加载器。
    :param dataset: 数据集
    :param rank: 当前进程的排名
    :param world_size: 总进程数
    :param batch_size: 批量大小
    :param pin_memory: 是否固定内存
    :param num_workers: 数据加载线程数
    :param train: 是否为训练模式
    :return: 数据加载器
    """
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )  # 分布式采样器
    if train:  # 如果是训练模式
        dataloader = torch_geometric.loader.DataLoader(
            dataset,
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            drop_last=False,
            shuffle=False,
            sampler=sampler,
        )
    else:  # 如果是验证模式
        dataloader = torch_geometric.loader.DataLoader(
            dataset,
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            drop_last=False,
            shuffle=False,
            sampler=None,
        )
    return dataloader


def cleanup():
    dist.destroy_process_group()

RUN_TEST_ONLY = True
def main(rank, world_size):
    """
    主函数，负责分布式训练的主要逻辑。
    :param rank: 当前进程的排名
    :param world_size: 总进程数
    """
    # 初始化分布式训练环境
    torch.cuda.set_device(rank)  # 设置当前设备
    torch.cuda.empty_cache()  # 清空GPU缓存
    setup(rank, world_size)  # 初始化分布式训练环境

    # 设置随机种子以确保结果可复现
    seed = 1
    torch.manual_seed(seed)  # 设置PyTorch随机种子
    np.random.seed(seed)  # 设置NumPy随机种子
    random.seed(seed)  # 设置Python随机种子
    torch.cuda.manual_seed_all(seed)  # 设置所有GPU的随机种子
    torch.backends.cudnn.deterministic = True  # 确保CUDA卷积操作是确定性的
    torch.backends.cudnn.benchmark = False  # 禁用自动优化
    torch.backends.cudnn.enabled = False  # 禁用cuDNN

    # 定义运行名称和超参数
    run_name = "final_cath"  # 运行名称
    EPOCHS = 200  # 训练轮数
    EPOCH_FINETUNE_MSA = 100  # 微调MSA Transformer的起始轮数
    VAL_INTERVAL = 10  # 验证间隔
    BATCH_PROTS = 128 // len(DEVICES)  # 每批蛋白质数量
    LR_LIST = [1e-3, 1e-5]  # 学习率列表
    PATIENCE = 5  # 早停耐心值

    ## Load CATH data
    print("Preparing CATH data")  # 打印日志
    pdb_dir_cath = "../data/train/cath"  # CATH数据目录
    chain_set_jsonl_path = f"{pdb_dir_cath}/chain_set.jsonl"  # JSONL文件路径
    chain_set_splits_json_path = f"{pdb_dir_cath}/chain_set_splits.json"  # 分割文件路径

    # 检查是否需要下载CATH数据
    if not os.path.exists(chain_set_jsonl_path):  # 如果文件不存在
        subprocess.run([f"bash {pdb_dir_cath}/getCATH.sh"], shell=True)  # 下载数据
        subprocess.run([f"mv chain_set.jsonl {chain_set_jsonl_path}"], shell=True)  # 移动文件
        subprocess.run([f"mv chain_set_splits.json {chain_set_splits_json_path}"], shell=True)
    else:
        print(f"Skipping download as {chain_set_jsonl_path} already exists.")  # 跳过下载

    # 加载CATH数据集
    cath = models.gvp.data.CATHDataset(
        path=chain_set_jsonl_path,
        splits_path=chain_set_splits_json_path,
    )

    # # 增加序列清洗和ESM嵌入长度对齐
    # for entry in cath.total:
    #     seq = entry["seq"]
    #     # 清洗序列中的非法字符
    #     valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    #     seq_clean = "".join([aa if aa in valid_aa else "" for aa in seq])
    #     if len(seq_clean) == 0:
    #         raise ValueError(f"序列 {entry['name']} 清洗后为空")
    #     entry["seq"] = seq_clean
    #
    #     # 对齐ESM嵌入长度
    #     if "esm2_embeddings" in entry:
    #         esm_emb = entry["esm2_embeddings"]
    #         if esm_emb.shape[0] > len(seq_clean):
    #             entry["esm2_embeddings"] = esm_emb[:len(seq_clean)]
    #         elif esm_emb.shape[0] < len(seq_clean):
    #             # 填充缺失部分
    #             pad_len = len(seq_clean) - esm_emb.shape[0]
    #             padding = np.zeros((pad_len, esm_emb.shape[1]))
    #             entry["esm2_embeddings"] = np.vstack([esm_emb, padding])

    # Compute MSAs
    # TO DO: Add code example to extract sequences from CATH data set
    # to file: f"{pdb_dir_cath}/seqs.fasta"
    sys.path += [":/projects/prism/people/skr526/mmseqs/bin"]
    database_path = "/home/zhaom/colabfold_databases"  # 你的实际路径

    # cmd = [
    # "colabfold_search",
    # "../data/train/cath/seqs.fasta",
    # "/home/zhaom/colabfold_databases",
    # "../data/train/cath/msa/",
    # "--threads", "2",
    # "--db-load-mode", "2"  # 改为更节省内存的模式
    # ]
    # try:
    # subprocess.run(cmd, check=True, capture_output=True, text=True)
    # except subprocess.CalledProcessError as e:
    # print(f"Error: {e.stderr}")
    # raise
    # subprocess.run(["python", "merge_and_sort_msas.py", "../data/train/cath/msa"])

    # missing = []
    # for entry in cath.total:
    # msa_file = f"{pdb_dir_cath}/msa/{entry['name']}.a3m"
    # if not os.path.exists(msa_file):
    # missing.append(entry['name'])
    # if missing:
    # raise RuntimeError(f"Missing {len(missing)} MSA files (e.g. {missing[:3]})")

    # Add MSAs
    # for i, entry in enumerate(cath.total):
    # print(f"Adding CATH MSAs: {i+1}/{len(cath.total)}")
    # entry["msa"] = read_msa(f"{pdb_dir_cath}/msa/{entry['name']}.a3m")
    print("正在加载已有MSA文件...")
    for entry in cath.total:
        msa_file = f"{pdb_dir_cath}/msa/{entry['name']}.a3m"
        if os.path.exists(msa_file):
            entry["msa"] = read_msa(msa_file)

    # 保存和加载包含MSA的检查点 (恢复并保持不变)
    with open(f"{pdb_dir_cath}/data_with_msas.pkl", "wb") as fp:
        pickle.dump(cath.total, fp)
    with open(f"{pdb_dir_cath}/data_with_msas.pkl", "rb") as fp:
        cath.total = pickle.load(fp)
    ## Filter data
    # Only keep entries where MSA and structucture sequence lengths match
    # data = [
    # entry for entry in cath.total if len(entry["seq"]) == len(entry["msa"][0][1])
    # ]
    print("加载并注入ESM-2嵌入...")
    MODEL_NAME = "esm2_t33_650M_UR50D"  # 确保和预计算脚本一致
    EMBEDDING_DICT_PATH = f"{pdb_dir_cath}/esm_embeddings_dict_{MODEL_NAME}.pkl"
    with open(EMBEDDING_DICT_PATH, 'rb') as f:
        esm_embeddings_dict = pickle.load(f)

    # 遍历 cath.total，将嵌入添加到每个 entry 中
    data_with_all_features = []
    for entry in cath.total:
        if entry['name'] in esm_embeddings_dict:
            entry['esm_embedding'] = esm_embeddings_dict[entry['name']]
            data_with_all_features.append(entry)

    cath.total = data_with_all_features  # 更新 cath.total 为包含所有特征的完整列表
    print(f"成功注入嵌入，最终数据集大小: {len(cath.total)}")


    # Filter: Only keep entries without X in sequence
    data = [entry for entry in cath.total if "X" not in entry["seq"]]

    # Save all training and validation sequences in a fasta file to check homology
    cath.split()
    with open(f"../data/test/mave_val/structure/coords.json") as json_file:
        data_mave_val = json.load(json_file)

    with open(f"../data/test/proteingym/structure/coords.json") as json_file:
        data_proteingym = json.load(json_file)

    fh = open(f"../data/train/cath/seqs_cath.fasta", "w")
    for entry in cath.train:
        fh.write(f">{entry['name']}\n")
        fh.write(f"{entry['seq']}\n")

    for entry in cath.val:
        fh.write(f">{entry['name']}\n")
        fh.write(f"{entry['seq']}\n")

    for entry in data_mave_val:
        fh.write(f">{entry['name']}\n")
        fh.write(f"{entry['seq']}\n")

    for entry in data_proteingym:
        fh.write(f">{entry['name']}\n")
        fh.write(f"{entry['seq']}\n")
    fh.close()

    # Compute clusters of 95% sequence similarities between all training, validation and test proteins
    subprocess.run(
        [
            "cd-hit",
            "-i",
            "../data/train/cath/seqs_cath.fasta",
            "-o",
            "../data/train/cath/seqs_cath_homology.fasta",
            "-c",
            "0.95",
            "-n",
            "5",
            "-d",
            "999",
        ]
    )

    # Remove proteins from training data that has high sequence similarity with validation or test proteins
    val_prot_names = [entry["name"] for entry in cath.val]
    val_mave_prot_names = [entry["name"] for entry in data_mave_val]
    test_prot_names = [entry["name"] for entry in data_proteingym]
    valtest_prot_names = val_prot_names + val_mave_prot_names + test_prot_names

    fh = open("../data/train/cath/seqs_cath_homology.fasta.clstr", "r")
    cluster_dict = {}
    remove_list = []
    for line in fh.readlines():
        if line.startswith(">Cluster"):
            cluster_name = line
            cluster_dict[cluster_name] = []
        else:
            cluster_dict[cluster_name].append(line.split(">")[1].split("...")[0])

    for cluster_name, prot_names in cluster_dict.items():
        if len(prot_names) > 1 and any(
                valtest_prot_name in prot_names for valtest_prot_name in valtest_prot_names
        ):
            remove_list += prot_names
    remove_list = [
        prot_name for prot_name in remove_list if prot_name not in valtest_prot_names
    ]
    cath.train = [entry for entry in cath.train if entry["name"] not in remove_list]

    # 保存和加载检查点
    with open(
            f"{pdb_dir_cath}/data_with_msas_filtered_train.pkl", "wb"
    ) as fp:  # Pickling
        pickle.dump(cath.train, fp)
    with open(
            f"{pdb_dir_cath}/data_with_msas_filtered_val.pkl", "wb"
    ) as fp:  # Pickling
        pickle.dump(cath.val, fp)

    # Prepare MAVE validation and ProteinGym test data
    prepare_mave_val()
    prepare_proteingym()
    prepare_proteingym_bad()
    prepare_proteingym_default()

    with open(
            f"{pdb_dir_cath}/data_with_msas_filtered_train.pkl", "rb"
    ) as fp:  # Unpickling
        cath.train = pickle.load(fp)
    with open(
            f"{pdb_dir_cath}/data_with_msas_filtered_val.pkl", "rb"
    ) as fp:  # Unpickling
        cath.val = pickle.load(fp)

    # Convert to graph data sets
    trainset = models.gvp.data.ProteinGraphData(cath.train)
    print("成功构建训练集图数据！")
    valset = models.gvp.data.ProteinGraphData(cath.val)
    print("成功构建验证集图数据！")

    ## Load and initialize MSA Transformer
    model_msa_pre, msa_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()



    # 保存时使用原始模型参数
    torch.save(adapt_state_dict(model_msa_pre.state_dict()), "../output/train/models/msa_transformer/pretrained.pt")

    # 加载时严格匹配
    model_msa = MSATransformer()
    pretrained_dict = torch.load("../output/train/models/msa_transformer/pretrained.pt")
    model_msa.load_state_dict(pretrained_dict, strict=False)  # 确保严格匹配
    msa_batch_converter = msa_alphabet.get_batch_converter()
    model_msa.to(rank)

    # Freeze MSA Transformer
    for param in model_msa.parameters():
        param.requires_grad = False

    # Load and initialize GVP
    node_dim = (256, 64)
    edge_dim = (32, 1)
    model_gvp = SSEmbGNN((6, 3), node_dim, (32, 1), edge_dim)
    model_gvp.to(rank)
    model_gvp = DDP(
        model_gvp,
        device_ids=[rank],
        output_device=rank,
        find_unused_parameters=True,
        static_graph=False,
    )

    # Initialize training modules
    train_loader = prepare(trainset, rank, world_size, train=True)
    val_loader = prepare(valset, rank, world_size)
    optimizer = torch.optim.Adam(model_gvp.parameters(), lr=LR_LIST[0])
    scaler = torch.cuda.amp.GradScaler()
    best_epoch, best_corr_mave = None, 0
    patience_counter = 0

    # Initialize lists for monitoring loss
    epoch_list = []
    loss_train_list, loss_val_list = [], []
    acc_train_list, acc_val_list = [], []
    corr_mave_list, acc_mave_list = [], []






    metrics_tracker_path = f"../output/train/metrics/{run_name}_best_metrics.json"

    # 在开始训练前，尝试加载之前的最佳指标
    if os.path.exists(metrics_tracker_path) and rank == 0:
        with open(metrics_tracker_path, 'r') as f:
            best_metrics = json.load(f)
            best_epoch = best_metrics['best_epoch']
            best_corr_mave = best_metrics['best_corr']
            print(f"Resuming with previous best score: Corr={best_corr_mave:.4f} at epoch {best_epoch}")
    else:
        best_epoch, best_corr_mave = 0, -float('inf')  

    patience_counter = 0



    # 新增断点续训逻辑
    start_epoch = 0
    checkpoint_files = glob.glob(f"../output/train/models/msa_transformer/{run_name}_msa_transformer_*.pt")
    if checkpoint_files:
        epochs = [int(re.search(r'_(\d+)\.pt$', f).group(1)) for f in checkpoint_files]
        start_epoch = max(epochs) + 1

        # 必须始终执行的参数加载
        checkpoint_path = f"../output/train/models/msa_transformer/{run_name}_msa_transformer_{max(epochs)}.pt"
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        fixed_checkpoint = adapt_state_dict(checkpoint)
        model_msa.load_state_dict(fixed_checkpoint, strict=True)

        # 根据阶段处理DDP和优化器
        if max(epochs) >= EPOCH_FINETUNE_MSA:
            # 解冻MSA参数
            for param in model_msa.parameters():
                param.requires_grad = True

            # 包装DDP
            model_msa = DDP(
                model_msa,
                device_ids=[rank],
                output_device=rank,
                find_unused_parameters=True,
                static_graph=False
            )

            # 创建双参数组优化器
            print("Unfreezing MSA Transformer and adding its parameters to the optimizer for fine-tuning.")
            optimizer.add_param_group({'params': model_msa.parameters(), 'lr': LR_LIST[1]})
        else:
            optimizer = torch.optim.Adam(model_gvp.parameters(), lr=LR_LIST[0])

        # 加载优化器状态 
        optimizer.load_state_dict(
            torch.load(f"../output/train/models/optimizer/{run_name}_adam_{max(epochs)}.pt")
        )

        print(f"Resuming training from epoch {start_epoch}")

    # if RUN_TEST_ONLY:
    #     # 加载指定 epoch 的模型（需确保路径正确）
    #     best_epoch = 100  # 替换为实际训练好的 epoch
    #     model_path = f"../output/train/models/msa_transformer/{run_name}_msa_transformer_{best_epoch}.pt"
    #
    #     # 加载并适配参数
    #     pretrained_dict = torch.load(model_path, map_location="cpu")
    #     pretrained_dict = adapt_state_dict(pretrained_dict)  # 必须应用键名适配
    #     model_msa.load_state_dict(pretrained_dict, strict=False)  # 允许部分缺失
    #
    #     # 打印缺失键名（调试用）
    #     missing_keys, _ = model_msa.load_state_dict(pretrained_dict, strict=False)
    #     print("Missing keys (允许的):", missing_keys)
    #
    #     # 运行评估
    #     if rank == 0:
    #         corr, acc = run_test_mave.test(run_name, best_epoch, device=rank)
    #         print(f"评估完成: 相关性={corr:.3f}, 准确率={acc:.3f}")
    #     return
    best_epoch = 0
    # 开始训练循环
    for epoch in range(start_epoch, EPOCHS):
        # 检查是否需要微调MSA Transformer
        if epoch == EPOCH_FINETUNE_MSA:  # 如果达到微调轮数
            # 解冻MSA参数
            for param in model_msa.parameters():
                param.requires_grad = True
            for param in model_msa.named_parameters():  # 遍历模型参数
                if "row_self_attention" in param[0]:  # 如果参数属于行自注意力机制
                    param[1].requires_grad = True  # 允许梯度更新
            model_msa = DDP(
                model_msa,
                device_ids=[rank],
                output_device=rank,
                find_unused_parameters=True,
                static_graph=False,
            )  # 将模型包装为分布式数据并行
            optimizer = torch.optim.Adam(
                [{'params': model_gvp.parameters()},
                 {'params': model_msa.parameters(), 'lr': LR_LIST[1]}],
                lr=LR_LIST[0]
            )  # 添加新的参数组到优化器
            BATCH_PROTS = 2048 // len(DEVICES)  # 更新批量大小

        # 如果我们使用DistributedSampler，我们需要告诉它这是哪一轮
        train_loader.sampler.set_epoch(epoch)

        # 训练和验证逻辑
        model_msa.train()  # 设置模型为训练模式
        model_gvp.train()  # 设置模型为训练模式

        loss_train, acc_train = loop_trainval(
            model_msa,
            model_gvp,
            msa_batch_converter,
            train_loader,
            BATCH_PROTS,
            epoch,
            rank,
            EPOCH_FINETUNE_MSA,
            optimizer=optimizer,
            scaler=scaler,
        )  # 执行训练循环


        # 收集并保存训练指标
        loss_train = loss_train.type(torch.float32)
        loss_train_all_gather = [torch.zeros(1, device=rank) for _ in range(world_size)]
        dist.all_gather(loss_train_all_gather, loss_train)

        # 验证逻辑
        if rank == 0:
            if epoch % VAL_INTERVAL == 0:
                # 保存模型
                path_msa = f"../output/train/models/msa_transformer/{run_name}_msa_transformer_{epoch}.pt"
                path_gvp = f"../output/train/models/gvp/{run_name}_gvp_{epoch}.pt"
                path_optimizer = (
                    f"../output/train/models/optimizer/{run_name}_adam_{epoch}.pt"
                )

                # 检查 model_msa 是否是 DDP 实例
                if isinstance(model_msa, DDP):
                    # 如果是 DDP 实例，则通过 .module 访问原始模型
                    torch.save(model_msa.module.state_dict(), path_msa)
                else:
                    # 如果不是，则直接访问
                    torch.save(model_msa.state_dict(), path_msa)

                torch.save(model_gvp.state_dict(), path_gvp)
                torch.save(optimizer.state_dict(), path_optimizer)

                with torch.no_grad():
                    # 执行训练验证
                    model_msa.eval()
                    model_gvp.eval()

                    loss_val, acc_val = loop_trainval(
                        model_msa,
                        model_gvp,
                        msa_batch_converter,
                        val_loader,
                        BATCH_PROTS,
                        epoch,
                        rank,
                        EPOCH_FINETUNE_MSA,
                    )

                    if epoch >= EPOCH_FINETUNE_MSA:
                        # 执行MAVE验证
                        corr_mave, acc_mave = run_test_mave.test(
                            run_name=run_name,
                            epoch=epoch,
                            model_msa=model_msa,
                            model_gvp=model_gvp,
                            msa_batch_converter=msa_batch_converter,
                            device=rank,
                        )
                        if corr_mave > best_corr_mave:
                            print(
                                f"Epoch {epoch}: New best validation correlation! {corr_mave:.4f} > {best_corr_mave:.4f}")
                            best_epoch = epoch
                            best_corr_mave = corr_mave
                            patience_counter = 0

                            # 将新的最佳结果保存到文件中
                            with open(metrics_tracker_path, 'w') as f:
                                json.dump({'best_epoch': best_epoch, 'best_corr': best_corr_mave}, f)

                            path_msa_best = f"../output/train/models/msa_transformer/{run_name}_msa_transformer_best.pt"
                            torch.save(model_msa.module.state_dict(), path_msa_best)

                        else:
                            patience_counter += 1
                            print(
                                f"Epoch {epoch}: Validation correlation did not improve. Corr={corr_mave:.4f}, Best={best_corr_mave:.4f} (Patience: {patience_counter}/{PATIENCE})")

                        # 保存验证结果
                    epoch_list.append(epoch)
                    loss_train_list.append(
                        torch.mean(torch.stack(loss_train_all_gather)).to("cpu").item()
                    )
                    loss_val_list.append(loss_val.to("cpu").item())
                    acc_val_list.append(acc_val)
                    corr_mave_list.append(corr_mave)
                    acc_mave_list.append(corr_mave)

                    metrics = {
                        "epoch": epoch_list,
                        "loss_train": loss_train_list,
                        "loss_val": loss_val_list,
                        "acc_val": acc_val_list,
                        "corr_mave": corr_mave_list,
                        "acc_mave": acc_mave_list,
                    }
                    with open(f"../output/train/metrics/{run_name}_metrics", "wb") as f:
                        pickle.dump(metrics, f)

                    if patience_counter >= PATIENCE:
                        print(f"Early stopping triggered at epoch {epoch}.")
                        break

        # 创建每个epoch的屏障
        dist.barrier()

    if rank == 0 and epoch == EPOCHS - 1:
        print(f"Saving final model at epoch {EPOCHS}")


        msa_state_dict_to_save = model_msa.module.state_dict() if isinstance(model_msa, DDP) else model_msa.state_dict()
        torch.save(msa_state_dict_to_save,
                   f"../output/train/models/msa_transformer/{run_name}_msa_transformer_{best_epoch}.pt")

        torch.save(model_gvp.state_dict(), f"../output/train/models/gvp/{run_name}_gvp_{best_epoch}.pt")

    # 清理
    cleanup()

    # MAVE val set
    from resume_mave import load_models  
    from helpers import load_models 
    from run_test_mave import test as test_mave
    from run_test_proteingym import test as test_proteingym
    # MAVE val set
    device_obj = torch.device(f"cuda:{rank}")

    print(f"--- Final Evaluation Phase ---")
    print(f"Loading best models from epoch {best_epoch} for final testing on device {device_obj}...")

    # 传递正确的 device 对象
    model_msa, model_gvp, msa_batch_converter = load_models(run_name, best_epoch, device=device_obj)

    # MAVE val set
    print("\nStarting final MAVE val predictions...")
    test_mave(
        run_name=run_name,
        epoch=best_epoch,
        model_msa=model_msa,
        model_gvp=model_gvp,
        msa_batch_converter=msa_batch_converter,
        device=device_obj  
    )
    plot_mave_corr_vs_depth()  
    print("Finished MAVE val predictions.")

    # ProteinGym test set
    print("\nStarting final ProteinGym test...")
    test_proteingym(
        run_name=run_name,
        epoch=best_epoch,
        model_msa=model_msa,
        model_gvp=model_gvp,
        msa_batch_converter=msa_batch_converter,
        device=device_obj  
    )
    print("Finished ProteinGym test.")

    # Rocklin test set
    print("Starting Rocklin test")
    run_test_rocklin.test(run_name, best_epoch, num_ensemble=5, device=rank)
    print("Finished Rocklin test")

    # ScanNet test set
    print("Starting ScanNet test")
    run_pipeline_scannet.run(run_name, best_epoch, device=rank)
    print("Finished ScanNet test")

    # ClinVar test set
    print("Starting ClinVar test")
    run_test_clinvar.test(run_name, best_epoch, num_ensemble=5, device=rank)
    print("Finished ClinVar test")


if __name__ == "__main__":
    world_size = len(DEVICES)  # 获取总设备数
    mp.spawn(
        main,
        args=(world_size,),
        nprocs=world_size,
    ) 
