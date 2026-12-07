# 港口拖轮助泊推荐特征引擎技术规格说明书 (`SPEC.md`)

## 1. 数据契约与特征代际规范

### 1.1 多代际特征向量定义
| 代际 | 特征维度 | 特征名称顺序 | 数值类型与单位 |
|---|---|---|---|
| `v1` | 3 | `["bollard_pull_kn", "vessel_draft_m", "tidal_velocity_kn"]` | `float64`（千牛 `kN`、吃水 `m`、潮流 `kn`） |
| `v2` | 4 | `["thrust_bin_idx", "current_resistance_bin", "draft_clearance_norm", "wind_drift_norm"]` | `float64`（归一化分箱编码与 Z-Score 标准化值） |
| `v3` | 6 | `["thrust_bin_idx", "current_resistance_bin", "draft_clearance_norm", "wind_drift_norm", "tug_power_utilization", "sector_congestion_ratio"]` | `float64`（在 `v2` 基础上扩展拖轮功率利用率与扇区拥堵比） |

### 1.2 掩码与三层兜底枚举
- `valid_mask`：`bool` 序列，标明批内每个槽位是否为真实有效请求（`True`）或填充占位槽位（`False`）。
- `fallback_tier`：
  1. `realtime_ais`：存在处于 `[request_ts - realtime_max_lag, request_ts]` 且通过 OOD 检验的实时 AIS 遥测帧。
  2. `terminal_rolling_window`：实时窗口为空或全数触发 OOD 拒识，但 `[request_ts - rolling_window, request_ts)` 内存在历史有效帧。
  3. `harbor_sector_baseline`：前两级均无有效数据，或所有帧因超出港区边界/自由能超限被拦截时，启用港区扇区基线参数兜底。

## 2. 核心数学公式与数值容限

### 2.1 点时间防穿越与半开时间窗口
- 所有时间字符串统一转换至 UTC 纪元秒。
- 遥测点时间截止条件：`event_ts <= request_ts`，任何 `event_ts > request_ts` 的事件必须被丢弃，且禁止读取 `berth_actual_duration_min` 等事后标签。
- 滑动时间窗与区间汇总采用左闭右开区间 `[start_ts, end_ts)`，确保相邻时间段不重不漏。

### 2.2 Welford 单趟在线归约
给定输入流 $x_1, \dots, x_n$：
- 当 $n = 0$ 时返回状态 `EMPTY_TELEMETRY_POOL`，均值取配置参考基线或 `0.0`，标准差回退 `sqrt(eps)`。
- 当 $n \ge 1$ 时按单趟增量公式更新：
  $$\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$$
  $$\sigma = \sqrt{\frac{M_{2,n}}{n} + \epsilon}, \quad \epsilon = 10^{-8}$$
- 当提供锁定的参考矩 $(\mu_{\text{ref}}, \sigma^2_{\text{ref}})$ 用于推理标准化时，标准化值定义为 $(x - \mu_{\text{ref}}) / \sqrt{\max(0, \sigma^2_{\text{ref}}) + \epsilon}$。

### 2.3 温度校准与 Helmholtz 自由能 OOD 检验
对类别 logits 向量 $l = [l_1, \dots, l_K]$ 与温度 $T > 0$：
- 平移最大值 $m = \max_i (l_i / T)$：
  $$p_i = \frac{\exp(l_i / T - m)}{\sum_j \exp(l_j / T - m)}$$
- Helmholtz 自由能定义为：
  $$E(x; T) = -T \cdot \left( m + \ln \sum_{j=1}^K \exp\left(\frac{l_j}{T} - m\right) \right)$$
- 若 $E(x; T) > E_{\text{threshold}}$、最大港区特征 Z-Score 超过 `max_sector_zscore` 或经纬度/航速/吃水越界，判定为 `OOD_REJECTED` 并降级。
- 校准概率向量按 `Decimal` 六位小数结合最大余额法量化，保证 $\sum_i p_i = 1.000000$。

### 2.4 批不变性数值容限
- 相同有效请求的 `batch=1` 输出与 `batch=N`（含任意填充哑元）有效位置输出，任意维度的绝对误差满足：
  $$\max_d |v^{(1)}_d - v^{(N)}_d| < 10^{-9}$$

## 3. SQLite WAL 持久化和错误码规范

### 3.1 数据库表结构
- `schema_epochs`：记录 `epoch_id`、`schema_version`、`config_hash`、`specs_json`、`created_at_utc`、`active_flag`。
- `tug_feature_ledger`：记录 `ledger_id`、`request_id`、`vessel_imo`、`sector_id`、`schema_version`、`config_hash`、`fallback_tier`、`ood_rejected`、`frame_json`、`created_at_utc`。该表为线上排序复盘的**不可变原帧归档**，训练修订绝不回写。
- `training_backfill_batches`：记录 `batch_id`、`request_id`、`ledger_id`、`fingerprint`、`submitted_at_utc`、`observations_json`、`status`、`reason`、`details_json`、`revision_id`、`created_at_utc`；`(request_id, fingerprint)` 唯一索引保证同一载荷重试只落一次。
- `training_frame_revisions`：记录 `revision_id`、`request_id`、`ledger_id`、`base_frame_json`、`revised_frame_json`、`adopted_backfill_ids_json`、`status`、`reason`、`config_hash`、`created_at_utc`、`superseded_by`。
- 所有写事务采用 `BEGIN IMMEDIATE` 与单调整数 `expected_version` 乐观锁。

### 3.2 迟到补报裁定与训练帧修订规则
- **时效地平线**：配置 `training_revision_policy.max_sample_age_minutes`（默认 `180`）。对补报样本时间 $t_s$ 与归档 `request_ts` $t_r$：
  - $t_s > t_r$：判定 `SAMPLE_AFTER_REQUEST_TS`，拒用（防穿越）。
  - $0 \le t_r - t_s \le$ 时限：判定 `SAMPLE_WITHIN_TIMELINESS_HORIZON`，采用。
  - $t_r - t_s >$ 时限：判定 `SAMPLE_TOO_STALE_BEFORE_BERTH`，拒用（过早饭前水况不代表靠泊时刻）。
- **裁定结果**：批次内采用样本数少于 `min_adopted_samples` 时为 `skipped`，不触发修订；否则为 `adopted` 并重建该请求的激活修订。
- **修订叠加**：每次修订采用该请求当前所有仍为 `adopted` 的补报批次，取其中**样本时间最晚**的一条水情覆盖原帧的吃水/潮流/富余水深/风漂移，再经同一 `Welford` 参考矩与 Schema 桥重算特征向量，记为新的 `revision_id`，旧激活修订置 `superseded` 且保留其 `base_frame`/`revised_frame` 供追溯。
- **幂等**：以载荷指纹去重（不含 `backfill_batch_id`），重试同 id 或换 id 的同一载荷均返回原结果且不新增修订；同 id 不同载荷报 `PTF_INVALID_PAYLOAD`。
- **撤回**：将批次置 `retracted`；所有 `adopted_backfill_ids` 含该批次的修订置 `retracted` 并从可训练视图中剔除，随后按剩余 adopted 补报重建（若无剩余则训练视图回落到原帧）。已被撤回的批次幂等重试仍保持 `retracted`，不复活。

### 3.3 标准化错误码表
| 错误码 | HTTP 状态 | 触发场景 |
|---|---|---|
| `PTF_INVALID_PAYLOAD` | `400` | 请求体非合法 JSON、缺少必填字段或数值非有限数（`NaN`/`Inf`） |
| `PTF_UNSUPPORTED_SCHEMA` | `400` | 请求或升级目标不在 `v1`/`v2`/`v3` 支持清单内 |
| `PTF_LINEAGE_CYCLE` | `400` | 特征血缘图存在自环或强连通环依赖 |
| `PTF_STALE_SCHEMA_VERSION` | `400` | 升版/回滚提交的 `expected_version` 与当前激活纪元不一致 |
| `PTF_STORAGE_READONLY` | `400` | 持久化路径只读或无法创建目录触发内存安全兜底 |
