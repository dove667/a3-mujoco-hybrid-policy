# 当前最佳版本的结果证据

只有这一份，属于「当前最好版本」本身，不是历史批次。

| 文件 | 内容 |
|---|---|
| `matched-audit.json` | 8 个全新种子世界的配对审计：`control` = 冻结基线，`candidate` = A 集成版，含 score / steps / 物理复位校验 |
| `summary.json` | 16 案例的 `status` / `score` / `steps` / `success` / `failure_reason`，以及 `native_successes`、`technical_errors=0`、`disk_deferred=0` |
| `plan.json` | 登记案例（task / group / profile / seed / role / policy）与 simulator commit 引用 |

结果：**通过 3/8 → 6/8，入盒 95 → 116，`technical_errors=0`**。

注意：这是**开发集**上 16 案例的弱场景富集配对，不是完整 100 例 benchmark 通过率，
也不能当作新服务器的预期值。`plan.json` 里的种子全部属于开发集，
最终验收必须使用全新独立种子并严格隔离。
