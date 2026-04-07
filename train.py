# train.py
import os
import datetime
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from collections import defaultdict


DAY_GHI_TH = 50.0
DAY_WEIGHT = 1.0

# 所有训练结果统一放到这个根目录下
ROOT_CKPT_DIR = r"D:\model\Fusion-Vital-master\Fusion-Vital-master\checkpoints"

# --------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

@torch.no_grad()
def compute_and_save_scalers(train_loader, device, path="checkpoints/scalers.pt"):
    cnt_power = 0
    s_power  = torch.zeros(1, dtype=torch.float64)
    s2_power = torch.zeros(1, dtype=torch.float64)
    s_nwp  = None
    s2_nwp = None

    # dust 只有1个通道
    s_dust  = torch.zeros(1, dtype=torch.float64)
    s2_dust = torch.zeros(1, dtype=torch.float64)
    cnt_dust = 0
    cnt_nwp  = 0

    for batch in train_loader:
        # 手动从字典里取我们需要的数据
        nwp_seq = batch['nwp_seq']
        dust_seq = batch['dust_seq']
        power = batch['power_label']  # (B,)
        nwp_now = batch['nwp_now']  # (B,F) 需要它来判断白天
        ghi_now = nwp_now[:, 0].reshape(-1).double()

        day_mask = ghi_now > DAY_GHI_TH  # 只统计白天功率
        p = power.reshape(-1).double()
        p = p[day_mask]

        if p.numel() > 0:
            s_power += p.sum()
            s2_power += (p ** 2).sum()
            cnt_power += p.numel()

        # dust_seq: (B,T,1) -> 展平成 (B*T, 1)
        d = dust_seq.reshape(-1, 1).double()  # (N,1)
        s_dust  += d.sum(dim=0)               # (1,)
        s2_dust += (d ** 2).sum(dim=0)        # (1,)
        cnt_dust += d.size(0)

        # nwp_seq: (B,T,F) -> 展平成 (B*T, F)
        x = nwp_seq
        B, T, F = x.shape
        x = x.reshape(-1, F).double()         # (N,F)

        if s_nwp is None:
            feat_F = F
            s_nwp  = torch.zeros(F, dtype=torch.float64)
            s2_nwp = torch.zeros(F, dtype=torch.float64)

        s_nwp  += x.sum(dim=0)                # (F,)
        s2_nwp += (x ** 2).sum(dim=0)         # (F,)
        cnt_nwp += x.size(0)

    # === 均值方差 ===
    mean_p = (s_power / max(1, cnt_power)).float().view(1)
    var_p  = (s2_power / max(1, cnt_power) - mean_p.double()**2).clamp_min(1e-8)
    std_p  = var_p.sqrt().float().view(1)

    mean_d = (s_dust / max(1, cnt_dust)).float().view(1)    # (1,)
    var_d  = (s2_dust / max(1, cnt_dust) - mean_d.double()**2).clamp_min(1e-8)
    std_d  = var_d.sqrt().float().view(1)

    mean_x = (s_nwp / max(1, cnt_nwp)).float()              # (F,)
    var_x  = (s2_nwp / max(1, cnt_nwp) - mean_x.double()**2).clamp_min(1e-8)
    std_x  = var_x.sqrt().float()                           # (F,)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "mean_p": mean_p, "std_p": std_p,
        "mean_d": mean_d, "std_d": std_d,
        "mean_x": mean_x, "std_x": std_x
    }, path)
    print(f"[scaler] saved to {path}")
    return mean_p, std_p, mean_d, std_d, mean_x, std_x


def calc_uncertainty_metrics(y_true, y_pred_mean, y_pred_std):
    """
    计算 PICP (覆盖率) 和 MPIW (平均宽度)
    """
    # 95% 置信区间 (1.96 * sigma)
    lower = y_pred_mean - 1.96 * y_pred_std
    upper = y_pred_mean + 1.96 * y_pred_std

    # PICP: 真实值落在区间内的比例
    inside = (y_true >= lower) & (y_true <= upper)
    picp = np.mean(inside)

    # MPIW: 区间平均宽度
    mpiw = np.mean(upper - lower)

    return picp, mpiw


def correlation_loss(pred, target, mask):
    """
    计算预测值和真实值的负相关系数 (1 - Pearson Correlation)
    """
    # 展平并只取 mask=1 的有效点
    mask = mask.view(-1).bool()

    # 防止样本太少导致 NaN
    if mask.sum() < 2:
        return torch.tensor(0.0).to(pred.device)

    p = pred.view(-1)[mask]
    t = target.view(-1)[mask]

    # 归一化 (减去均值)
    vx = p - torch.mean(p)
    vy = t - torch.mean(t)

    # 计算皮尔逊系数
    cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-6)

    # 我们希望相关性越接近 1 越好，所以 Loss = 1 - r
    return 1 - cost


# ==========================================
# 【核心修改】DeepPowerHead (带 Clamp 防爆阀)
# ==========================================
class DeepPowerHead(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # 1. 共享特征层 (加深网络，提升拟合能力)
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),  # 0.1 防止过热
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU()
        )

        # 2. 均值头 (预测功率值)
        self.mean_head = nn.Linear(hidden_dim // 2, 1)

        # 3. 方差头 (预测不确定性)
        self.log_var_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x):
        feat = self.shared(x)

        mean = self.mean_head(feat)
        log_var = self.log_var_head(feat)

        # 【关键修正】强制限制 LogVar 的范围！
        # 这一行代码能救命：防止 Loss 变成 infinity 或 17.0
        # 范围 [-9, 4] 对应标准差约 [0.01, 7.4]，足够覆盖物理范围
        log_var = torch.clamp(log_var, min=-9.0, max=6.0)

        return mean, log_var



def main():
    set_seed(42)

    from torch.amp import GradScaler
    scaler = GradScaler()

    # ==== 参数 ====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- training knobs ---
    batch_size = 32
    epochs = 200
    lr = 1e-4  # 稳一点的学习率
    weight_decay = 1e-3 # 用 AdamW 时建议加
    grad_clip = 1.0
    es_patience = 20  # 提前停止耐心
    lambda_dust = 0.0

    # ========== 本次训练的保存目录：ROOT_CKPT_DIR / 时间戳 ==========
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(ROOT_CKPT_DIR, timestamp)
    os.makedirs(save_dir, exist_ok=True)

    ckpt_path = os.path.join(save_dir, "best_model.pth")
    scaler_path = os.path.join(save_dir, "scalers.pt")

    # TensorBoard 日志也跟着放到本次目录里
    writer = SummaryWriter(log_dir=os.path.join(save_dir, "tensorboard_logs"))


    # ==== 数据 ====
    from dataset import RGB_NWP_Dust_Dataset

    # 更新为正确的数据路径
    dataset = RGB_NWP_Dust_Dataset(
        merged_csv_path=r"D:\model\Fusion-Vital-master\Fusion-Vital-master\bichurskaya_2022_corrected.csv",
        nearest_tol_minutes=15,
        timezone='Asia/Irkutsk',
        nwp_shift_hours=0
    )
    # ==========================================
    # 【Debug】检查积雪数据是否被剔除
    # ==========================================
    print("\n" + "=" * 40)
    print(f"【数据集加载完成】")
    # 如果没剔除，这里应该是 8000 多；如果剔除了，应该会少几百个
    print(f"当前剩余有效样本总数: {len(dataset)}")

    # 再次确认一下数据源里的总行数
    print(f"DataFrame 内部行数: {len(dataset.df)}")
    print("=" * 40 + "\n")
    # ==========================================
    import numpy as np
    import pandas as pd


    print("正在进行【按天分组 + 按季节分层】划分 (8:1:1)，并设置 gap 防止滑窗泄露...")

    seq_len = dataset.seq_len  # 24
    df = dataset.df.copy()

    # 1) 为每个样本 idx 取它的“目标时刻”（label 对应的时刻）
    #    idx 的 label 时刻 = idx + seq_len
    target_times = df["timestamp"].iloc[seq_len:].reset_index(drop=True)  # len = len(dataset)

    # 2) 每个样本对应的 target_date
    target_dates = target_times.dt.date.values

    # 3) 定义季节（北半球常用：DJF/MAM/JJA/SON）
    def season_of_date(d):
        m = d.month
        if m in (12, 1, 2):  return "DJF"
        if m in (3, 4, 5):   return "MAM"
        if m in (6, 7, 8):   return "JJA"
        return "SON"

    # 4) 建立：date -> [idx列表]，并记录 date -> season
    date_to_indices = defaultdict(list)
    date_to_season = {}

    for idx in range(len(dataset)):
        d = target_dates[idx]
        date_to_indices[d].append(idx)
        if d not in date_to_season:
            date_to_season[d] = season_of_date(pd.Timestamp(d))

    all_dates = sorted(date_to_indices.keys())

    # 5) 按季节分层抽样 date
    split_seed = 42
    rng = np.random.default_rng(split_seed)

    train_dates, val_dates, test_dates = [], [], []

    for season in ["DJF", "MAM", "JJA", "SON"]:
        season_dates = [d for d in all_dates if date_to_season[d] == season]
        if len(season_dates) < 10:
            # 季节日期太少就不分层，全部丢进训练（也可以按需调整）
            train_dates += season_dates
            continue

        rng.shuffle(season_dates)

        n = len(season_dates)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)

        train_dates += season_dates[:n_train]
        val_dates += season_dates[n_train:n_train + n_val]
        test_dates += season_dates[n_train + n_val:]

    # 6) gap：把 val/test 日期前后各 1 天从训练日期剔除，防止滑窗重叠泄露
    gap_days = 1  # 24h 窗口 -> 1天 gap
    val_set = set(val_dates)
    test_set = set(test_dates)

    blocked = set()
    for d in val_dates + test_dates:
        dt = pd.Timestamp(d)
        for k in range(-gap_days, gap_days + 1):
            blocked.add((dt + pd.Timedelta(days=k)).date())

    train_dates = [d for d in train_dates if d not in blocked]

    # 7) 展开成样本 idx
    train_indices = []
    val_indices = []
    test_indices = []

    for d in train_dates:
        train_indices += date_to_indices[d]
    for d in val_dates:
        val_indices += date_to_indices[d]
    for d in test_dates:
        test_indices += date_to_indices[d]

    # 8) 排序（保证画时间序列时连线顺）
    train_indices.sort()
    val_indices.sort()
    test_indices.sort()

    print(f"[Split Result] Train idx: {len(train_indices)}, Val idx: {len(val_indices)}, Test idx: {len(test_indices)}")
    print(
        f"[Split Result] Train dates: {len(set(train_dates))}, Val dates: {len(set(val_dates))}, Test dates: {len(set(test_dates))}")

    # =========================
    #  用 split indices 构造 DataLoader（关键！）
    # =========================
    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, val_indices)
    test_set = Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )

    # ==== 模型 ====
    from model3 import FusionTransformer, PowerPredictionHead
    model = FusionTransformer(
        nwp_input_dim=8,
        embed_dim=128,
        t2v_dim=16,
        fusion_dim=128,
        use_dust=False,
        dropout=0.1
    ).to(device)

    model.power_head = DeepPowerHead(
        input_dim=128,
        hidden_dim=256
    ).to(device)

    # ==== 优化器/调度器/损失 ====
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    from model3 import MaskedGaussianNLLLoss
    criterion = MaskedGaussianNLLLoss()

    # ==== 计算/加载 规范化参数 ====
    mean_p, std_p, mean_d, std_d, mean_x, std_x = compute_and_save_scalers(
        train_loader, device, path=scaler_path
    )
    mean_p, std_p = mean_p.to(device), std_p.to(device)
    mean_d, std_d = mean_d.to(device), std_d.to(device)
    mean_x, std_x = mean_x.to(device), std_x.to(device)

    # 钳制
    std_p = std_p.clamp_min(1e-2)
    std_d = std_d.clamp_min(1e-2)
    std_x = std_x.clamp_min(1e-6)

    print("[scaler] mean_p:", mean_p.tolist(), "std_p:", std_p.tolist())
    print("[scaler] mean_d:", mean_d.tolist(), "std_d:", std_d.tolist())
    print("[scaler] mean_x:", mean_x.tolist(), "std_x:", std_x.tolist())

    # ==== 训练 ====
    best_val_loss = float("inf")
    bad_epochs = 0
    min_delta = 1e-4
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        sum_loss_power = 0.0  # 用于统计 raw_loss_power（可选）
        sum_loss_total = 0.0  # 用于统计总 loss（你真正训练的 loss）
        cnt_samples = 0  # 统计样本数
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)

        for batch in loop:
            # 【改动】字典解包
            nwp_seq = batch['nwp_seq'].to(device)
            dust_seq = batch['dust_seq'].to(device)
            nwp_now = batch['nwp_now'].to(device)
            power_seq = batch['power_seq'].to(device)
            power_label = batch['power_label'].to(device)  # 真实值
            # hour: 归一化到 [0, 1]，避免相位乱掉
            hour_seq = batch['hour_seq'].to(
                device).float()  # shape: (B, T, 1) or (T,1) depends on collate, usually (B,24,1)
            mask = batch['mask'].to(device).float().view(-1, 1)  # shape: (B,1)
            # 标准化（注意广播形状）
            nwp_seq = (nwp_seq - mean_x.view(1, 1, -1)) / std_x.view(1, 1, -1).clamp_min(1e-6)
            dust_seq = (dust_seq - mean_d.view(1, 1, 1)) / std_d.view(1, 1, 1).clamp_min(1e-6)
            nwp_now = (nwp_now - mean_x.view(1, -1)) / std_x.view(1, -1).clamp_min(1e-6)
            power_seq = (power_seq - mean_p.view(1, 1, 1)) / std_p.view(1, 1, 1).clamp_min(1e-6)

            optimizer.zero_grad()

            amp_enabled = (device.type == "cuda")
            # ---- 1) 新版 Transformer 前向 + Gaussian NLL Loss ----
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                # 【改动 A】接收 5 个返回值 (含均值和方差)
                pred_mean, pred_log_var, dust_pred, attn_weights, global_feat = model(
                    nwp_seq=nwp_seq,
                    dust_seq=dust_seq,
                    hour_seq=hour_seq,
                    nwp_now=nwp_now,
                    power_seq=power_seq,
                )

                # ====== 保证所有张量形状都是 (B,1)，避免 (B,B) 广播炸掉 ======
                power_label = power_label.float().view(-1, 1)  # (B,1)
                pred_mean = pred_mean.view(-1, 1)  # (B,1)
                pred_log_var = pred_log_var.view(-1, 1)  # (B,1)
                mask = mask.view(-1, 1).float()  # (B,1)

                target_norm = (power_label - mean_p.view(1, 1)) / std_p.view(1, 1).clamp_min(1e-6)  # (B,1)

                # 可选：直接加个断言，发现形状不对就立刻报错
                assert pred_mean.shape == pred_log_var.shape == target_norm.shape == mask.shape, \
                    (pred_mean.shape, pred_log_var.shape, target_norm.shape, mask.shape)

                raw_loss_power = criterion(pred_mean, pred_log_var, target_norm, mask)
                raw_loss_corr = correlation_loss(pred_mean, target_norm, mask)  # 这里也统一用 (B,1)
                loss = raw_loss_power + 0.05 * raw_loss_corr

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip
            )

            scaler.step(optimizer)
            scaler.update()

            B = nwp_seq.size(0)

            # raw_loss_power 是 NLL 的原始值（按 batch 平均），乘 B 变成“按样本累计”
            sum_loss_power += raw_loss_power.item() * B

            # loss 是你真正反向传播用的总 loss（raw_loss_power + 0.05*raw_loss_corr）
            sum_loss_total += loss.item() * B

            # 样本数累计
            cnt_samples += B

            loop.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss_power = sum_loss_power / max(1, cnt_samples)
        train_loss = sum_loss_total / max(1, cnt_samples)

        print(f"  -> avg loss_power_z={avg_loss_power:.4f}")
        print(f"  -> train_loss(total)={train_loss:.4f}")

        train_losses.append(train_loss)
        writer.add_scalar("Loss/train", train_loss, epoch)

        # ===== Validation =====
        model.eval()
        val_loss = 0.0
        val_cnt = 0
        mae_power_sum = 0.0
        val_mask_sum = 0.0

        with torch.no_grad():
            for batch in val_loader:
                nwp_seq = batch['nwp_seq'].to(device)
                dust_seq = batch['dust_seq'].to(device)
                nwp_now = batch['nwp_now'].to(device)
                power_seq = batch['power_seq'].to(device)

                # hour: dataset 已经 0~1（形状一般是 (B, T, 1)）
                hour_seq = batch['hour_seq'].to(device).float()

                # ✅ 用 dataset 的太阳高度角 mask（target 时刻）
                mask = batch['mask'].to(device).float().view(-1, 1)

                # ====== 标准化（必须和训练一致）======
                nwp_seq = (nwp_seq - mean_x.view(1, 1, -1)) / std_x.view(1, 1, -1).clamp_min(1e-6)
                dust_seq = (dust_seq - mean_d.view(1, 1, 1)) / std_d.view(1, 1, 1).clamp_min(1e-6)
                nwp_now = (nwp_now - mean_x.view(1, -1)) / std_x.view(1, -1).clamp_min(1e-6)
                power_seq = (power_seq - mean_p.view(1, 1, 1)) / std_p.view(1, 1, 1).clamp_min(1e-6)

                power = batch['power_label'].to(device).float().view(-1, 1)

                target_norm = (power - mean_p.view(1, 1)) / std_p.view(1, 1).clamp_min(1e-6)

                amp_enabled = (device.type == "cuda")
                with torch.amp.autocast('cuda', enabled=amp_enabled):
                    power_pred, power_log_var, dust_pred, attn_weights, global_feat = model(
                        nwp_seq=nwp_seq,
                        dust_seq=dust_seq,
                        hour_seq=hour_seq,
                        nwp_now=nwp_now,
                        power_seq=power_seq,
                    )
                    power_pred = power_pred.view(-1, 1)
                    power_log_var = power_log_var.view(-1, 1)

                    loss = criterion(power_pred, power_log_var, target_norm, mask)

                power_pred_real = power_pred * std_p.view(1, 1) + mean_p.view(1, 1)
                abs_err = (power_pred_real - power).abs() * mask
                mae_power_sum += abs_err.sum().item()
                val_mask_sum += mask.sum().item()

                B = nwp_seq.size(0)
                val_loss += loss.item() * B
                val_cnt += B

                # ------- 可选：保存注意力图 -------
                if epoch == epochs or epoch % 20 == 0:
                    # 这里只画第一个样本的平均注意力
                    attn_map = attn_weights[0].mean(dim=0).detach().cpu().numpy()
                    plt.figure(figsize=(6, 6))
                    plt.imshow(attn_map, cmap="hot")
                    plt.colorbar()
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(save_dir, f"attn_epoch_{epoch}.tif"),
                        dpi=300,
                        format="tiff",
                        pil_kwargs={"compression": "tiff_lzw"}
                    )
                    plt.close()

        # 归一化损失
        val_loss = val_loss / max(1, val_cnt)
        mae_power = mae_power_sum / max(1, val_mask_sum)

        val_losses.append(val_loss)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("MAE/power", mae_power, epoch)

        print(
            f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f} "
            f"- Val Loss: {val_loss:.4f} "
            f"- MAE(P)={mae_power:.3f}"
        )

        # ===== Early Stopping & Save Best (monitor val_loss) =====
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            bad_epochs = 0
            torch.save({'model': model.state_dict()}, ckpt_path)
            print(f"✅ Save best model -> {ckpt_path} (best_val_loss={best_val_loss:.4f})")
        else:
            bad_epochs += 1
            print(f"⏳ No improvement on val_loss ({bad_epochs}/{es_patience}) "
                  f"(best_val_loss={best_val_loss:.4f})")
            if bad_epochs >= es_patience:
                print(f"⏹ Early stopping at epoch {epoch} (best_val_loss={best_val_loss:.4f})")
                break

                # scheduler 放在后面也可以（你这个是 plateu，用 val_loss 也合理）
                scheduler.step(val_loss)
                writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

            # =====================
            #  全局设置：坐标轴刻度向内
            # =====================
            plt.rcParams.update({
                "xtick.direction": "in",
                "ytick.direction": "in"
            })

            # =====================
            #  画损失曲线（带指数平滑和最佳Epoch标注的高级学术版）
            # =====================
            def smooth(scalars, weight=0.75):
                """指数移动平均平滑 (EMA)，类似 TensorBoard 的平滑效果"""
                if not scalars: return []
                last = scalars[0]
                smoothed = []
                for point in scalars:
                    smoothed_val = last * weight + (1 - weight) * point
                    smoothed.append(smoothed_val)
                    last = smoothed_val
                return smoothed

            # 全局设置：坐标轴刻度向内，强制所有字体不加粗
            plt.rcParams.update({
                "font.family": "serif",
                "font.serif": ["Times New Roman"],
                "font.weight": "normal",
                "axes.labelweight": "normal",
                "axes.titleweight": "normal",
                "xtick.direction": "in",
                "ytick.direction": "in"
            })

            fig, ax = plt.subplots(figsize=(9, 6))
            epochs_range = np.arange(1, len(train_losses) + 1)

            # 1. 画原始波动曲线（设置半透明度作为背景，保留真实数据痕迹）
            ax.plot(epochs_range, train_losses, color="#1f77b4", alpha=0.25, lw=1.5)
            ax.plot(epochs_range, val_losses, color="#ff7f0e", alpha=0.25, lw=1.5)

            # 2. 画平滑后的主视觉曲线
            train_smooth = smooth(train_losses, weight=0.75)
            val_smooth = smooth(val_losses, weight=0.75)
            ax.plot(epochs_range, train_smooth, color="#1f77b4", lw=2.5, label="Train (Smoothed)")
            ax.plot(epochs_range, val_smooth, color="#ff7f0e", lw=2.5, label="Val (Smoothed)")

            # 3. 寻找并标注 Best Model 的位置
            best_epoch_idx = np.argmin(val_losses)
            best_epoch = best_epoch_idx + 1
            best_val_smooth = val_smooth[best_epoch_idx]

            # 画一条垂直虚线标记 Early Stopping 的最佳位置
            ax.axvline(x=best_epoch, color='gray', linestyle='--', lw=1.5, alpha=0.8)
            ax.scatter(best_epoch, best_val_smooth, color='red', s=70, zorder=5,
                       label=f"Best Model (Epoch {best_epoch})")

            # 4. 坐标轴与字体设置（全为正体，刻度朝内）
            ax.set_xlabel("Epoch", fontsize=18)
            ax.set_ylabel("Gaussian NLL (normalized)", fontsize=18)
            ax.tick_params(axis='both', which='major', labelsize=15, direction='in')

            # 绝对不要底纹/网格线
            ax.grid(False)

            # 图注：放在右上角（曲线从左上走向右下，右上角是最安全的空白区），去掉边框
            ax.legend(frameon=False, fontsize=14, loc='upper right')

            plt.tight_layout()

            # 保存为高分辨率 TIF
            plt.savefig(
                os.path.join(save_dir, "loss_curve.tif"),
                dpi=600,
                format="tiff",
                pil_kwargs={"compression": "tiff_lzw"}
            )
            plt.close(fig)

    # ==========================
    #  使用最佳模型进行最终测试 (Final Testing with Test Set)
    # ==========================
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    all_true_p = []
    all_pred_mean = []
    all_pred_std = []
    all_ghi = []
    all_solar_mask = []

    print("正在使用独立测试集 (Test Set) 生成最终结果 (Paper Mode)...")

    uncertainty_scale = 1.2

    with torch.no_grad():
        for batch in test_loader:
            nwp_seq = batch['nwp_seq'].to(device)
            dust_seq = batch['dust_seq'].to(device)
            nwp_now = batch['nwp_now'].to(device)
            power_seq = batch['power_seq'].to(device)
            power = batch['power_label'].to(device).float().view(-1)

            # ===== 统一 hour 处理：见第2点（先照我下面那套写）=====
            hour_seq = batch['hour_seq'].to(device).float()  # dataset 已经 0~1
            # 收集 GHI（只 append 一次）
            ghi_now_raw = nwp_now[:, 0].clone().cpu()
            all_ghi.append(ghi_now_raw)
            solar_now = batch['mask'].to(device).float().view(-1).cpu()
            all_solar_mask.append(solar_now)

            # 标准化
            nwp_seq = (nwp_seq - mean_x.view(1, 1, -1)) / std_x.view(1, 1, -1).clamp_min(1e-6)
            dust_seq = (dust_seq - mean_d.view(1, 1, 1)) / std_d.view(1, 1, 1).clamp_min(1e-6)
            nwp_now = (nwp_now - mean_x.view(1, -1)) / std_x.view(1, -1).clamp_min(1e-6)
            power_seq = (power_seq - mean_p.view(1, 1, 1)) / std_p.view(1, 1, 1).clamp_min(1e-6)

            # 推理
            pred_mean_norm, pred_log_var_norm, _, _, _ = model(
                nwp_seq=nwp_seq,
                dust_seq=dust_seq,
                hour_seq=hour_seq,
                nwp_now=nwp_now,
                power_seq=power_seq,
            )

            pred_mean_norm = pred_mean_norm.view(-1)
            pred_log_var_norm = pred_log_var_norm.view(-1)

            # 反归一化
            stdp = std_p.item()
            meanp = mean_p.item()

            pred_mean_real = pred_mean_norm * stdp + meanp
            pred_mean_real = torch.clamp(pred_mean_real, min=0.0)

            pred_std_real = torch.exp(0.5 * pred_log_var_norm) * stdp * uncertainty_scale

            # append（只 append 一次）
            all_true_p.append(power.cpu())
            all_pred_mean.append(pred_mean_real.cpu())
            all_pred_std.append(pred_std_real.cpu())

    # 拼接
    true_p = torch.cat(all_true_p).numpy()
    pred_mean = torch.cat(all_pred_mean).numpy()
    pred_std = torch.cat(all_pred_std).numpy()
    ghi = torch.cat(all_ghi).numpy()

    mask_day = ghi > DAY_GHI_TH
    if mask_day.sum() > 0:
        picp, mpiw = calc_uncertainty_metrics(
            true_p[mask_day],
            pred_mean[mask_day],
            pred_std[mask_day]
        )
        print(f"\n======== Uncertainty Metrics (Daytime) ========")
        print(f"PICP (Prediction Interval Coverage Probability): {picp:.4f} (Target: 0.95)")
        print(f"MPIW (Mean Prediction Interval Width): {mpiw:.4f} kW")
        print(f"===============================================\n")

        # ==========================
        #  组合绘图: Parity Plot 与 误差棒图 (左右双子图，高清晰度大字体)
        # ==========================
        import numpy as np
        from sklearn.metrics import r2_score, mean_squared_error

        # ==========================
        #  组合绘图: Parity Plot 与 误差棒图 (左右双子图，高清晰度大字体)
        # ==========================
        def save_combined_parity_error(y_true, y_mean, y_std, save_path, bins=10):
            import numpy as np
            from sklearn.metrics import r2_score, mean_squared_error
            import matplotlib.pyplot as plt

            plt.rcParams.update({
                "font.family": "serif",
                "font.serif": ["Times New Roman"],
                "font.weight": "normal",
                "axes.labelweight": "normal",
                "axes.titleweight": "normal",
                "xtick.direction": "in",
                "ytick.direction": "in"
            })

            mask = np.isfinite(y_true) & np.isfinite(y_mean) & np.isfinite(y_std)
            y_true = y_true[mask]
            y_mean = y_mean[mask]
            y_std = y_std[mask]

            if len(y_true) == 0: return None

            r2 = r2_score(y_true, y_mean)
            rmse = np.sqrt(mean_squared_error(y_true, y_mean))

            # 【比例协调】宽度稍微拉宽到 12，给变大后的刻度数字留出呼吸空间
            fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

            # 【核心修改】定义统一的全局字体大小
            GLOBAL_FONT_SIZE = 16

            # ---------- 左图 (a): Parity Plot ----------
            ax1 = axes[0]
            ax1.scatter(y_true, y_mean, s=15, alpha=0.45, edgecolors="none", color="#5B9BD5")

            # 强制 x 和 y 轴范围一致，保证对角线是 45 度
            max_val = max(y_true.max(), y_mean.max()) * 1.05
            ax1.plot([0, max_val], [0, max_val], linestyle="--", lw=1.8, color="k", alpha=0.6, label="Ideal (y=x)")
            ax1.set_xlim(0, max_val)
            ax1.set_ylim(0, max_val)
            ax1.set_aspect('equal', adjustable='box')  # 强制正方形显示

            # 统一应用字体大小
            ax1.set_xlabel("True Power (kW)", fontsize=GLOBAL_FONT_SIZE)
            ax1.set_ylabel("Predicted Power (kW)", fontsize=GLOBAL_FONT_SIZE)
            ax1.tick_params(axis='both', which='major', labelsize=GLOBAL_FONT_SIZE)
            ax1.grid(False)
            ax1.legend(loc='upper left', fontsize=GLOBAL_FONT_SIZE, frameon=False)

            # 【核心修改】将文本框移动到右下角安全区 (0.55, 0.08)，绝对不会挡住数据线
            ax1.text(0.55, 0.08, f"$R^2 = {r2:.3f}$\n$RMSE = {rmse:.3f}$",
                     transform=ax1.transAxes, fontsize=GLOBAL_FONT_SIZE, linespacing=1.5,
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

            # ---------- 右图 (b): Error Bar Plot ----------
            ax2 = axes[1]
            bin_edges = np.linspace(0, max_val, bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            mean_preds, std_preds = [], []
            for i in range(bins):
                idx = (y_true >= bin_edges[i]) & (y_true < bin_edges[i + 1])
                if idx.sum() > 0:
                    mean_preds.append(y_mean[idx].mean())
                    std_preds.append(y_std[idx].mean() * 2)
                else:
                    mean_preds.append(np.nan)
                    std_preds.append(np.nan)

            ax2.plot([0, max_val], [0, max_val], 'k--', lw=1.8, alpha=0.6, label="Ideal (y=x)")
            ax2.errorbar(bin_centers, mean_preds, yerr=std_preds, fmt='s',
                         color='#ED7D31', ecolor='#5B9BD5', elinewidth=2.0,
                         capsize=5.0, markersize=6.0, label="Prediction w/ 95% CI")

            ax2.set_xlim(0, max_val)
            ax2.set_ylim(0, max_val)
            ax2.set_aspect('equal', adjustable='box')  # 强制正方形

            # 统一应用字体大小
            ax2.set_xlabel("True Power Bins (kW)", fontsize=GLOBAL_FONT_SIZE)
            ax2.set_ylabel("Predicted Power (kW)", fontsize=GLOBAL_FONT_SIZE)
            ax2.tick_params(axis='both', which='major', labelsize=GLOBAL_FONT_SIZE)
            ax2.legend(loc='upper left', fontsize=GLOBAL_FONT_SIZE, frameon=False)
            ax2.grid(False)

            plt.tight_layout(pad=2.0, w_pad=3.0)
            plt.savefig(save_path, dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
            plt.close()

            return r2, rmse

        print("正在绘制组合图 (散点 + 误差棒)...")
        r2_rmse = save_combined_parity_error(
            true_p[mask_day],
            pred_mean[mask_day],
            pred_std[mask_day],
            os.path.join(save_dir, "combined_parity_error_daytime.tif"),
            bins=10
        )
        if r2_rmse is not None:
            r2, rmse = r2_rmse
            print(f"[Test Combined Daytime] R2={r2:.3f}, RMSE={rmse:.3f}")

            # ==========================
            #  绘图 2: Time Series with Uncertainty (左右双子图: 68% 和 95% 分开)
            # ==========================
            def save_time_series(y_true, y_mean, y_std, title, save_path, samples=96):
                import numpy as np
                import matplotlib.pyplot as plt
                import pandas as pd

                plt.rcParams.update({
                    "font.family": "serif",
                    "font.serif": ["Times New Roman"],
                    "font.weight": "normal",
                    "axes.labelweight": "normal",
                    "axes.titleweight": "normal",
                    "xtick.direction": "in",
                    "ytick.direction": "in"
                })

                # 自动寻找白天的高功率区段作为起点
                start_idx = 0
                for i in range(len(y_true) - samples):
                    if y_true[i:i + 10].mean() > 1.0:
                        start_idx = i
                        break

                y_t = y_true[start_idx: start_idx + samples]
                y_m = y_mean[start_idx: start_idx + samples]
                y_s = y_std[start_idx: start_idx + samples]
                x = np.arange(len(y_t))

                # 计算上下界
                lower_95 = y_m - 2 * y_s
                upper_95 = y_m + 2 * y_s
                lower_68 = y_m - 1 * y_s
                upper_68 = y_m + 1 * y_s

                # ==========================================
                # 【生成 Origin 专用绘图数据】
                # 数据结构不变，但在 Origin 里可以分两次画
                # ==========================================
                df_origin = pd.DataFrame({
                    'Time_Steps': x,
                    'True_Power': y_t,
                    'Predicted_Mean': y_m,
                    'Lower_68_CI': lower_68,
                    'Upper_68_CI': upper_68,
                    'Lower_95_CI': lower_95,
                    'Upper_95_CI': upper_95
                })

                origin_csv_path = save_path.replace('.tif', '_OriginData.csv')
                df_origin.to_csv(origin_csv_path, index=False)
                print(f"✅ Origin 作图专用数据已提取并保存至: {origin_csv_path}")

                # ==========================================
                # 画图：改成 1x2 的左右双子图
                # ==========================================
                fig, axes = plt.subplots(1, 2, figsize=(13, 5))
                y_top = max(y_t.max(), upper_95.max()) * 1.1

                mean_color = '#0F4C75'
                true_color = '#E94560'
                inner_color = '#74C476'  # 68% 的颜色
                outer_color = '#C7E9C0'  # 95% 的颜色

                # --- 左图 (a): 只有 68% 置信区间 ---
                ax1 = axes[0]
                ax1.fill_between(x, lower_68, upper_68, color=inner_color, alpha=0.5, label='68% Confidence Interval')
                ax1.plot(x, y_m, color=mean_color, lw=2.2, label='Predicted Mean')
                ax1.plot(x, y_t, color=true_color, lw=1.6, linestyle='--', label='True Power')

                ax1.set_title("(a) 68% Confidence Level", fontsize=16)
                ax1.set_xlabel("Time Steps (15-min intervals)", fontsize=15)
                ax1.set_ylabel("Power (kW)", fontsize=15)
                ax1.tick_params(axis='both', which='major', labelsize=13)
                ax1.set_ylim(bottom=-0.5, top=y_top)
                ax1.legend(loc="upper left", frameon=False, fontsize=12)
                ax1.grid(False)

                # --- 右图 (b): 只有 95% 置信区间 ---
                ax2 = axes[1]
                ax2.fill_between(x, lower_95, upper_95, color=outer_color, alpha=0.8, label='95% Confidence Interval')
                ax2.plot(x, y_m, color=mean_color, lw=2.2, label='Predicted Mean')
                ax2.plot(x, y_t, color=true_color, lw=1.6, linestyle='--', label='True Power')

                ax2.set_title("(b) 95% Confidence Level", fontsize=16)
                ax2.set_xlabel("Time Steps (15-min intervals)", fontsize=15)
                ax2.tick_params(axis='both', which='major', labelsize=13)
                ax2.set_ylim(bottom=-0.5, top=y_top)
                ax2.legend(loc="upper left", frameon=False, fontsize=12)
                ax2.grid(False)

                plt.tight_layout()
                plt.savefig(save_path, dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
                plt.close()
            print("正在绘制时间序列预测图...")
            save_time_series(
                true_p, pred_mean, pred_std,
                "Probabilistic Forecast",
                os.path.join(save_dir, "time_series_uncertainty.tif"),
                samples=96
            )

    # ==============================================================================
    import pandas as pd

    print("正在导出预测详情数据至 CSV...")

    # 构造 DataFrame
    # 此时 true_p, pred_mean, pred_std, ghi 已经是拼接好的 NumPy 数组
    results_df = pd.DataFrame({
        'true_power_kW': true_p,
        'pred_mean_kW': pred_mean,
        'pred_std_kW': pred_std,
        'ghi_raw': ghi
    })

    # 这里的 save_dir 是代码前面自动生成的带时间戳的目录
    csv_save_path = os.path.join(save_dir, "prediction_results.csv")

    # 导出文件
    results_df.to_csv(csv_save_path, index=False)

    print(f"✅ 预测结果已成功保存至: {csv_save_path}")
    # ==============================================================================
    writer.close()
    print("✅ All plots saved to:", save_dir)


# =========================
#   程序入口（在 main 外面）
# =========================
if __name__ == "__main__":
    # Windows 多进程安全
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    main()
