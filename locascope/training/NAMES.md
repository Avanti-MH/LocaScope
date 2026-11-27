# NAMES：代號字典

本檔是代號的唯一存放處：其他文件第一次用一個代號時給一句定義，之後只寫代號，完整定義只在這裡。名字的產生與讀回由程式的表負責：CoAE 在 `locascope/training/CoAE/Config.py`（`LOSS_TERMS`、`NAME_PARTS`、`DIR_PARTS`），arm 文法在 `locascope/core/stage2_retrieval/ArmSpec.py`；文件與程式不一致時以程式為準。

## 1. 原則
1. 一個前綴只代表一類東西：看到前綴就知道它是問題、回答、架構、訓練版本、量測、判準、資料、還是照片組。
2. 屬於某個方法的代號帶方法名（`CoAE`）；兩個方法共用的代號不帶。
3. 數字只用在兩處：研究問題的編號（`Q<n>`，與同號的 `A<n>`）與架構的版本（`Arch<n>`）。其餘一律用說得出內容的詞。
4. 一個訓練版本（arm）有兩個名字，都由它的組成拼出，都只由 `CoaeConfig` 的表產生、互相可讀回：arm 代號（`CoaeConfig.arm`，短，用在 arm 文法與 stage 2 cache 的 label）與結果目錄的長名（`CoaeConfig.dir_name`，用在 `result/<job>/`、`log/<job>_` 與 checkpoint 路徑）。
5. 已停用的代號：A0、A1、A2、B、E1、E2、T0、T1、C2、V2、CV2、SS、SC、CS、CC、VC、P、S、M1、M2、H<n>、「步驟 0／1／2」、「第 1 步／第 2 步」、「(a)(b)(c)」式的子項代號、沒有方法名的 G<n>。實驗名（如 `ExpA1Full`）不在此限。
6. 一個代號在文件裡第一次出現時用一句話定義（組成加出處）；之後只寫代號。

## 2. 代號字典

### 2.1 前綴
| 類別 | 寫法 | 組成規則 | 例 | 屬於 |
|---|---|---|---|---|
| 研究問題 | `<方法>.Q<n>` | n 固定、不重用 | `CoAE.Q4` | 各方法 |
| 回答 | `<方法>.A<n>` | 與問題同號；沒有結論時寫「未答」 | `CoAE.A2` | 各方法 |
| 架構 | `<方法>.Arch<n>` | 網路形狀的版本；一個方法現役的只有一個 | `CoAE.Arch1` | 各方法 |
| 訓練版本（arm） | `<方法>:<arm 代號>` | 語法見 §3 | `CoAE:RN3` | 各方法 |
| 量測 | `M-<種類>(<對象>[; <條件>])` | 種類見 §4；對象是 arm（可加 `:<用法>`）或 FM 名 | `M-tile(CoAE:RN3)` | 共用 |
| 判準 | `Gate.<方法或 shared>.<檢查什麼>` | 詞說明它檢查的事（§5） | `Gate.CoAE.trained` | 見 §5 |
| 資料集 | `Data.<用途>` | `train`、`probe`、`real` | `Data.probe` | 共用 |
| 模擬來源組 | `Sources.<名>` | `all3`、`holdout-chroma`、`refonly`；arm 代號裡的 3、2、0 對應這三組 | `Sources.holdout-chroma` | CoAE |
| 探針的來源與 view | 原名 | 來源 `ood-heavy`、`ood-soft`；view `anchor`、`twin:<來源>`、`sib:<程度>`、`both:<來源>` | `both:ood-soft` | CoAE |
| 真實照片組 | `Photos.<名>` | 見 §6 | `Photos.unsampled` | 共用 |
| 管線的階段 | `stage1`、`stage2`、`stage3` | 既有；只指管線的三段，不指研究的先後 | `stage2` | 共用 |
| 搜尋時讀的特徵 | 原名 | CoAE：`ArmSpec.COAE_PARTS` 的鍵 | `fm_head` | 各方法 |

研究的先後不另設「步驟」的代號：以「先回答哪個 `Q`、過哪個 `Gate`」表達。

### 2.2 研究問題
| 問題 | 內容 | 用到的 arm |
|---|---|---|
| `CoAE.Q1` | 以共通圖為目標的訓練，在模擬上有效嗎 | `RP3` |
| `CoAE.Q2` | 不變性來自目標，還是來自模擬來源 | `RP0` |
| `CoAE.Q3` | 哪個設計是必要的 | `RP3.dep`、`RP3.ind`、`RP3.vdist`、`RP3.fmresidual`、`Rx3` |
| `CoAE.Q4` | 降低消耗的同時，能不能把展開補回來 | `RN3` |
| `CoAE.Q5` | 跨來源的對比是否只學到看過的來源；約束是否讓泛化較好 | `RP2`、`xV2.weightV1`、`RPV2` |
| `CoAE.Q6` | 描述子與 cofig 單獨或合起來貢獻多少；比單純的對比好嗎；對比該加在哪 | `RP2`、`RH2`、`DP2`、`DH2`、`LH2`、`RV2` |
| `CoAE.Q7` | 每格的位置數、slide 數夠不夠 | `RP3.pool16.epochs24`、`RP3.slides50.epochs6` |
| `CoAE.Q8` | 最後的模型在真實照片上到哪裡 | 正式 arm |
| `CoAE.Q9` | 特徵對位移的反應是什麼形狀（64 px 附近有沒有斷崖） | `M-offset` |
| `CoAE.Q10` | 描述子與 cofig 是否解決源頭問題；cofig 怎樣才有貢獻 | `RP3`、`RN3`、四格 |
| `CoAE.Q11` | 怎樣的探針能預測召回（因子卡） | `M-card`、`M-dense` |
| `CoAE.Q12` | winembed 改讀 CoAE 的 latent，能否勝過 slidewin gigapath | `GigaCoAE+RN3:WinEmbed::latent` |

## 3. 各方法的 arm 語法

### 3.1 CoAE：arm 代號
一個 arm 代號由三位核心與零到多個修飾組成，是 `CoaeConfig.arm` 的輸出；`config_of_arm` 讀回，讀回的 config 再算出的代號與輸入不同就拒絕（一個 config 只有一個代號）。

```
arm      ::= core { "." modifier }
core     ::= local global sources
local    ::= "R" | "D" | "L" | "x"                                   # 局部支（latent → decoder）的損失
global   ::= ( "P" | "N" ) [ "H" ] [ "V" ] | "H" [ "V" ] | "V" | "x"   # 全域支（cls′ → 線性頭）的損失，依此順序
sources  ::= digit                                                   # 模擬來源的個數；3、2、0 是固定的三組
```

| core 的字母 | 意義 | 權重鍵 | 標準權重 |
|---|---|---|---|
| `R` | cofig 重建 | `w_recon` | 1 |
| `D` | decoder 輸出區塊的 twin 對比 | `w_dnce` | 0.5 |
| `L` | latent 的 twin 對比 | `w_lnce` | 0.5 |
| `P` | 描述子回歸 | `w_pool` | 1 |
| `N` | 描述子回歸加目標對比（`nce` 附在 `pool` 上） | `w_pool` 加 `w_nce` | 1、0.5 |
| `H` | 線性頭輸出的 view 對比 | `w_hnce` | 0.5 |
| `V` | cls′ 的 view 對比 | `w_vnce` | 0.5 |
| `x` | 這一支沒有損失 | — | — |

局部支只能有一個損失；全域支的字母依 `LOSS_TERMS` 的順序。`sources` 的 3、2、0 是固定的三組：`Sources.all3`（`bench`、`bench-real`、`ad-chroma4`）、`Sources.holdout-chroma`（`bench`、`bench-real`）、`Sources.refonly`（沒有）；其他個數或其他組合要加修飾 `sims-<a+b>`。

修飾依下表的順序出現，與預設相同就不寫（`NAME_PARTS`）：
| 順序 | 修飾 | config 欄位 | 預設（不寫） | 合法值 |
|---|---|---|---|---|
| 1 | `dep`、`ind` | `data.mechanism` | `mix` | `dep`、`ind` |
| 2 | `vdist`、`vavg` | `head.variant` | `vref` | `vdist`、`vavg` |
| 3 | `fmresidual` | `model.cls_residual` | 關 | — |
| 4 | `noperturb`、`lightperturb` | `data.level` | `large` | `0`、`light` |
| 5 | `desc<c>` | `head.pool_cells`（描述子的格數） | 4 | 整除 `cofig.out_cells` 的整數 |
| 6 | `noise<σ>` | `model.noise` | 0.5 | 非負數 |
| 7 | `lora` | `fm.lora` | 關 | — |
| 8 | `sims-<a+b>` | `data.sims` | 個數 3、2、0 的固定組 | 模擬器名以 `+` 連接 |
| 9 | `weight<字母><值>` | 某個損失的權重 | 上表的標準權重 | 每個非標準的損失一項 |
| 10 | `pool<n>` | `data.pool_cap`（每格留幾個位置） | 128 | 非負整數 |
| 11 | `slides<n>` | `data.slides`（只用前 n 張） | 全部 | 正整數 |
| 12 | `epochs<n>` | `train.epochs` | 3 | 非負整數；0 = 只量探針 |
| 13 | `seed<n>` | `train.seed` | 0 | 非負整數 |

不進名字、也不能偏離預設的設定（偏離就拒絕命名，`UNNAMED`）：`head.tau`、`head.twin_cells`、`head.w_koleo`、`head.w_adv`。不進名字、可以不同的設定：FM 權重的精度、compile、每步的位置數、worker 數。

### 3.2 CoAE：結果目錄與 log 的長名
結果目錄與 log 用長名，由 `CoaeConfig.dir_name` 產生，`config_of_dir` 讀回；一個 arm 代號加一個 FM 對應一個長名（`config_of_arm(<代號>, <FM>).dir_name`；長名含 FM，代號不含）。結果在 `result/<job>/<長名>/`，log 在 `log/<job>_<長名>`，checkpoint 在 `result/CoaeTrain/<長名>/weights/epoch<k>.pt`。

長名的形式是 `<level>-<mechanism>-<variant>` 接 `DIR_PARTS` 中偏離預設的部分，各以 `-` 連接：
| 順序 | 部分 | 預設（不寫） | 備註 |
|---|---|---|---|
| 1 | `sims-<a+b>`、`refonly` | 三個來源 | 兩個來源寫 `sims-bench+bench-real` |
| 2 | `noise<σ>` | 0.5 | |
| 3 | `pool<c>` | 4 | 描述子的格數，等於 arm 代號的 `desc<c>` |
| 4 | `gigapath`、`uni2` | `gigapath` | |
| 5 | `lora`、`fmcls` | 關 | `fmcls` = arm 代號的 `fmresidual` |
| 6 | `wrecon<w>`、`wpool<w>` | 1 | 權重為 0 也寫（`wpool0`、`wrecon0`） |
| 7 | `nce` | 關 | |
| 8 | `vnce`、`vnceonly` | 關 | `vnceonly` = 只有 cls′ 的 view 對比，權重 1，沒有 `recon` 與 `pool` |
| 9 | `dnce`、`lat`、`hnce` | 關 | `lat` = latent 的 twin 對比 |
| 10 | `seed<n>` | 0 | |
| 11 | `cap<n>` | 128 | 池子，等於 arm 代號的 `pool<n>` |
| 11 | `slides<n>`、`epochs<n>` | 全部、3 | 非預設時才寫，寫在最後 |

長名與代號有兩處同字不同義：長名的 `pool<c>` 是描述子的格數（代號的 `desc<c>`），代號的 `pool<n>` 是池子（長名的 `cap<n>`）。對比類損失只能以標準權重寫進長名（`vnceonly` 例外）；非標準的權重沒有長名，`dir_name` 拒絕。

### 3.3 CoAE：arm 文法與 stage 2 cache 的 label
CoAE 的 checkpoint 在 stage 2 的 arm 裡是滑動視窗的 encoder，pooling 位置寫搜尋時讀的特徵：

```
arm:<Fm>CoAE+<arm 代號>:SlidingWindow::<特徵>+<mean|geomean|min>
```

- `<arm 代號>` 必填，字元限於 `[A-Za-z0-9._+-]`，必須是某個 config 的代號（`config_of_arm(<代號>, <FM>)`）。編碼器名稱是 `<Fm>CoAE+<arm 代號>`，`<Fm>` 是 `Giga`（gigapath）或 `Uni2`（uni2）（`ArmSpec.COAE_FMS`）；arm 代號不含 FM（`RN3` 對每個 FM 是同一個代號），FM 只由前綴說一次；目錄名含 FM（`Uni2CoAE+RN3` 的目錄是 `large-mix-vref-uni2-nce`）。
- checkpoint 是 run 的最後一個 epoch：`CoaeTrain/<長名>/weights/epoch<k>.pt`，k = epochs − 1（`CoaeConfig.last_checkpoint`、`ArmSpec.coae_weights`）；反向的 `coae_encoder_name` 由長名讀回代號，路徑不是最後一個 epoch 就報錯。
- CoAE encoder 只能是 arm 的第一段，可由 `SlidingWindow` 或 `WinEmbed` 讀；其後的段要自己指定 encoder（例 `::gigapath:Dual::cls_avg+dual`）。
- `WinEmbed` 讀 CoAE：`arm:<Fm>CoAE+<arm 代號>:WinEmbed::<特徵>`（不加 `+op`；CoAE 凍結，只當逐 tile 的輸入）。權重 `WinEmbed/weights/<data>--<Fm>CoAE+<arm 代號>--<特徵>--winembed--best.pt`。例：`GigaCoAE+RN3:WinEmbed::latent`。
- `WinEmbed` 的 `+op` 是它的 embedder，可省略（省略 = 訓練過的 winembed，label、id 與權重名不變）。沒訓練的 embedder（`ArmSpec.WINEMBED_EMBEDDERS`）：`+pca<dim>` 每個 (slide level, 窗形狀) 一個 PCA（查詢用 stage 1 選的 level 的那一個）、`+pca<dim>all` 每個窗形狀一個 PCA（所有 level 的窗合起來，對照）、`+rand<dim>` 固定種子的隨機投影（各 level 同一個）；`<dim>` 目前是 512、1024。另有 `+anc<dim>`（WinViT 起點，不訓練），`<dim>` 為 512、1024；WinViT 訓練後是 `+vit<dim>-<機制碼>`（§3.5）。權重 `WinEmbed/weights/<data>--<Fm>CoAE+<arm 代號>--<特徵>--pca<dim>[all]|rand<dim>--best.pt`（`training/WinEmbed/fit_proj.py` 寫，只有 `best`）。例：`Uni2CoAE+RPV2:WinEmbed::cls+pca512`，label `winembed-Uni2CoAE-RPV2-cls-pca512`。
- `<特徵>` 是 `ArmSpec.COAE_PARTS` 的鍵：`fm`、`cls`、`place`、`head`、`latent`、`latent_avg`、`latent_dev`、`latent2`、`latent4`、`cofig`、`fm_cls`、`cls_latent`、`cls_latent_avg`、`fm_cls_latent`、`fm_cls_latent_avg`、`fm_head`、`latent4_head`、`fm_latent4_head`；特徵後可加 `-M`（只搜主格點）。
- stage 2 cache 的 label：`slidewin-<Fm>CoAE-<arm 代號>-<特徵>-<mean|geomean|min>`，特徵裡的 `_` 寫成 `-`。例：`GigaCoAE+RN3:SlidingWindow::fm_head+mean` 的 label 是 `slidewin-GigaCoAE-RN3-fm-head-mean`。

### 3.4 CoAE：現有與已排的 arm
定義句式：「`CoAE:<代號>` = <組成>」。長名是 `config_of_arm(<代號>, <FM>).dir_name` 的結果（表列的是 gigapath；其他 FM 的長名加 `-<FM>`）。
| arm 代號 | 組成 | 長名 | 回答 |
|---|---|---|---|
| `RP3` | 重建加描述子，三個模擬來源；其餘預設 | `large-mix-vref` | `CoAE.Q1` |
| `RP0` | 同上，只有 ref | `large-mix-vref-refonly` | `CoAE.Q2` |
| `RP3.dep` | `RP3` 的機制改 `dep` | `large-dep-vref` | `CoAE.Q3` |
| `RP3.ind` | `RP3` 的機制改 `ind` | `large-ind-vref` | `CoAE.Q3` |
| `RP3.vdist` | `RP3` 的變體改 `vdist` | `large-mix-vdist` | `CoAE.Q3` |
| `RP3.fmresidual` | `RP3` 的 cls′ 帶 FM 的 CLS 當殘差 | `large-mix-vref-fmcls` | `CoAE.Q3` |
| `Rx3` | `RP3` 沒有描述子損失 | `large-mix-vref-wpool0` | `CoAE.Q3` |
| `RN3` | 重建加描述子與目標對比 | `large-mix-vref-nce` | `CoAE.Q4` |
| `RP2` | `RP3` 留出 `ad-chroma4` | `large-mix-vref-sims-bench+bench-real` | `CoAE.Q5`、`CoAE.Q6` |
| `RP2.seed1` | `RP2` 的第二個種子 | `…-sims-bench+bench-real-seed1` | `CoAE.Q5`、`CoAE.Q6` |
| `xV2.weightV1` | 只有 cls′ 的 view 對比，權重 1 | `…-sims-bench+bench-real-vnceonly` | `CoAE.Q5` |
| `RPV2` | 重建加描述子加 cls′ 的 view 對比 | `…-sims-bench+bench-real-vnce` | `CoAE.Q5` |
| `RPV2.seed1` | `RPV2` 的第二個種子 | `…-sims-bench+bench-real-vnce-seed1` | `CoAE.Q5` |
| `RH2` | 重建加 head 對比（全域支換成對比） | `…-sims-bench+bench-real-wpool0-hnce` | `CoAE.Q6` |
| `DP2` | decoder 對比加描述子（局部支換成對比） | `…-sims-bench+bench-real-wrecon0-dnce` | `CoAE.Q6` |
| `DH2` | 兩支都是對比 | `…-sims-bench+bench-real-wrecon0-wpool0-dnce-hnce` | `CoAE.Q6` |
| `LH2` | 同 `DH2`，局部支的對比加在 latent | `…-sims-bench+bench-real-wrecon0-wpool0-lat-hnce` | `CoAE.Q6` |
| `RV2` | 重建加 cls′ 對比（對照 `RH2`） | `…-sims-bench+bench-real-wpool0-vnce` | `CoAE.Q6` |
| `RP3.pool16.epochs24` | 每格位置數 1/8、總步數相同 | `large-mix-vref-cap16-epochs24` | `CoAE.Q7` |
| `RP3.slides50.epochs6` | slide 減半、總步數相同 | `large-mix-vref-slides50-epochs6` | `CoAE.Q7` |
| `RP3.pool512.epochs12` | 正式的版本（核心依 `CoAE.Q6` 選出的為準） | `large-mix-vref-cap512-epochs12` | `CoAE.Q8` |
| `RP3.epochs0`、`RP3.noperturb.epochs0`、`RP3.lightperturb.epochs0`、`RP3.desc8.epochs0` | 訓練前審核：只建探針、量一次 | `large-mix-vref-epochs0`、`0-mix-vref-epochs0`、`light-mix-vref-epochs0`、`large-mix-vref-pool8-epochs0` | `CoAE.Q1` 的前置 |

`RP2` 以下各列的 `…` 代表 `large-mix-vref`。實驗用的對比 arm（含 `V`、`H`、`D`、`L` 的）只用來比較來源泛化，不當預設 arm、正式 arm 或 `M-realtest` 的被測 arm（見 CoAE `spec.md` 的損失節）。

### 3.5 WinViT：機制縮寫與 embedder 名
訓練後的 WinViT 以「開了哪些機制」命名，不以第幾輪、第幾個 run 命名。唯一的表是 `training/WinViT/Mechanisms.py` 的 `MECHANISMS`（有序；不含 torch，arm 文法也讀它）；碼 = run 自己的設定（`train.py` 的旗標，或 checkpoint 存的 `extra`／`args`）中開著的機制的縮寫，依表的順序、以 `+` 連接；關著（預設）的機制不寫。embedder = `vit<寬度>-<碼>`（寬度 1024 或 512），它同時是權重檔名的 `<embedder>` 段、檔內 `extra['embedder']`、arm 的 `+op`：`Uni2CoAE+RPV2:WinEmbed::cls+vit1024-RankInfoNCE+SwDistill+OSA+CVCF`，label `winembed-Uni2CoAE-RPV2-cls-vit1024-RankInfoNCE-SwDistill-OSA-CVCF`，權重 `WinEmbed/weights/pure-train--Uni2CoAE+RPV2--cls--vit1024-RankInfoNCE+SwDistill+OSA+CVCF--best.pt`。連接符 `+` 不與 arm 文法衝突：文法只在 `<pooling>+<op>` 的第一個 `+` 處切開，op 內的 `+` 屬於 op（文法沒有特例）；縮寫只含 ASCII 英文字母，（沒有修飾符號：一個縮寫就是一個機制，label 的 slug 因此也只有字母與 `-`）。同一機制的變體各有名字且互斥（`Mechanisms.EXCLUSIVE`：`CatInfoNCE`／`CatCos`，`OSAphs`／`OSA`），碼裡的字跟著設定走（`--cat-form`、`--attn-heads`）。arm 文法只驗縮寫（未知縮寫、順序不對或重複、互斥的兩個、空碼、舊的單字母碼 `RDCA`…、寬度不是 512／1024 都拒絕）；沒有碼的 `+vit1024`、`+vit512` 已刪（不留別名）。`anc<寬度>`、`pca*`、`rand*` 不變。

| 縮寫 | 全名 | 開的條件（設定） |
|---|---|---|
| `RankInfoNCE` | Ranking InfoNCE（`rank`） | `losses` 含 `rank` 且不含 `desc_vcreg` |
| `RankNCEVCReg` | `rank` 加描述子層級的 VCReg（`desc_vcreg`：L2 正規化後乘 sqrt(dim) 的描述子，std hinge 加非對角共變異懲罰，權重 `--desc-vcreg-std`、`--desc-vcreg-cov`），兩者都有梯度；與 `RankInfoNCE`、`RankVCReg` 互斥，三者恰選一 | `losses` 含 `rank` 與 `desc_vcreg` |
| `RankVCReg` | 描述子對齊（`desc_align`：1 − cos(query, 答案窗)）加 `desc_vcreg`，皆有梯度；`rank` 只算值不給梯度（`rank_nograd`，作監看） | `losses` 含 `rank_nograd`（須與 `desc_align`、`desc_vcreg` 同時） |
| `SwDistill` | slidewin-score distillation | `losses` 含 `distill` |
| `CatInfoNCE` | Cross-Attention Teacher，token 級 InfoNCE（預設形式，`--cat-tau`）：學生（推論的 Encoder，被遮 tile 換成 mask token）在被遮位置的預測，要比對老師（live CrossDecoder，stop-gradient，無 EMA）同位置的 token，勝過同一 step 其他位置的 | `losses` 含 `cat` 且 `cat_form == infonce` |
| `CatCos` | Cross-Attention Teacher，負 cosine（`--cat-form cosine`），目標同上 | `losses` 含 `cat` 且 `cat_form == cosine` |
| `VCReg` | Variance-Covariance Regularization（選用，預設關）：學生 token 每維 std 的 hinge（目標 1，VICReg）加非對角共變異懲罰，權重 `--vcreg-std`、`--vcreg-cov`；需要 `cat` | `losses` 含 `vcreg` |
| `OSAphs` | Overlap-Support Attention on partial heads：−log（cross-attention 落在與該 Query tile 有重疊的 Ref tile 上的總和），只監督最後一層前 `attn_heads` 個 head，其餘自由 | `losses` 含 `attn_support` 且 `attn_heads > 0` |
| `OSA` | Overlap-Support Attention，每個 head 都監督 | `losses` 含 `attn_support` 且 `attn_heads == 0` |
| `CVCF` | Cross-View Completion of the tile Feature：目標是 twin 照片（同幾何、無光度差）該 tile 的 cls′（單位化、減 `tile_mean`），負 cosine | `losses` 含 `recon_feat` |
| `TokCorr` | Token Correspondence | `losses` 含 `match` |
| `TopoAlign` | Second-order Topology Alignment | `losses` 含 `topo` |
| `NRP` | Neighbour Relation Prediction | `losses` 含 `adjacent` |
| `NearNeg` | Near-Ring Negatives | `negatives` 含 `near_ring`（`slidewin_top`、`random_level` 是預設來源，不寫） |
| `SelfNeg` | Self-mined Negatives（`negatives` 的 `winvit_top`，`--mined`）：每個 visit 開始時用當下的 WinViT 與推論相同的路徑對該 level 的全部窗排名，每個 FoV 取前 `--mined` 個標為負例的窗，該 visit 的每一步都用這份清單 | `negatives` 含 `winvit_top` |
| `SharedNeg` | Shared Negative pool（`--shared N`）：每一步，每個 FoV 的 softmax 另含同一步其他 FoV 的候選窗中不放回抽出的至多 N 個（每步重抽），用這個 FoV 自己的標籤重新標 | `shared > 0`（後加的設定，舊 checkpoint 視為 0＝關） |
| `OvlMask` | Overlap Mask（`--zones overlap`，`--fn-overlap` 預設 0.30）：沒有近窗、沒有 soft target；真值旋轉下、非答案、與真值範圍重疊（交集面積 ÷ 窗面積）> `fn_overlap` 的窗不進 softmax（不是正例也不是負例，不被 embed），其餘是負例 | `zones == overlap`（後加的設定，舊 checkpoint 視為 `near`＝關，即舊規則：近窗加 soft target） |
| `OvlGrade` | Overlap Grade（`--zones overlap_grade`，`--fn-overlap` 預設 0.30，`--soft-gamma` 預設 2.0；與 `OvlMask` 互斥）：與 `OvlMask` 同一批窗（真值旋轉下、非答案、與真值範圍重疊 o > `fn_overlap`）不被丟掉，改成 soft target ＝ `((o − fn_overlap) / (1 − fn_overlap)) ** soft_gamma`（o＝0.30 → 0，o＝1 → 1），沒有窗被忽略；o ≤ `fn_overlap` 與錯旋轉的窗是負例（2026-11-26 取代 `OvlSoft`） | `zones == overlap_grade` |
| `MQR` | Masked-Query Ranking：rank 的 query 向量只用遮罩後可見 tile | `rank_mask_share > 0` |
| `SubJitter` | Sub-tile Jitter：子 tile 位移的放置 | `place == subtile`（`lattice` 不寫） |

順序（2026-11-24 改名）：`RankInfoNCE`／`RankNCEVCReg`／`RankVCReg`（互斥，恰選一）、`SwDistill`、`Cat*`、`VCReg`、`OSAphs`／`OSA`、`CVCF`、其餘舊機制照舊（`TokCorr`、`TopoAlign`、`NRP`、`NearNeg`），`NearNeg` 之後是 `SelfNeg`、`SharedNeg`、`OvlMask`（2026-11-25 加）、`OvlGrade`（與 `OvlMask` 互斥，2026-11-26 加，取代同日前一天加的 `OvlSoft`：`OvlSoft`／`overlap_soft`／`--soft-alpha` 已刪，帶 `OvlSoft` 的舊權重檔名留在磁碟上，但碼不再合法，arm 文法拒絕），然後 `MQR`、`SubJitter`。2026-11-25 刪除舊的 `OA`（loss `attn`）、`CVC`（loss `recon`）與 `ReconPyr`（`--recon-cells`）及其程式，以及 `NegNoGrad`（`--neg-nograd`，試過、有害：420 對 465）；帶這些縮寫的舊權重檔名（含 `...+SubJitter+NegNoGrad`）留在磁碟上，但碼不再合法，arm 文法拒絕。例：第一輪 A `vit1024-RankInfoNCE+SwDistill`。第三輪：基準 `vit1024-RankInfoNCE+SubJitter`；新 run `vit1024-RankInfoNCE+CatInfoNCE+OSAphs+CVCF+SubJitter`。負例與重疊規則：`vit1024-RankInfoNCE+OvlMask+SubJitter`、`vit1024-RankInfoNCE+SelfNeg+SharedNeg+OvlMask+SubJitter`。舊名 `InfoNCE`、`CAT`、`OSA`+`PHS`（兩個字）已廢，不留別名。加新機制 = 加在所屬那一組、變體加在同組（既有各列的相對順序不改，否則舊碼讀法會變；與 `Mechanisms.py` 一致）。`attn_heads`、`cat_form`、`shared`、`zones` 是後加的設定：舊 checkpoint 沒有這些鍵，分別視為 0、`infonce`、0、`near`（`Mechanisms.LATER_SETTINGS`）。已訓練的舊檔（單字母碼）以 `scratch/winvit/rename_weights.py` 依檔內存的設定改名。

## 4. 量測
| 名字 | 量什麼 | 對象與條件 | job |
|---|---|---|---|
| `M-tile` | 真實照片 tile 對其區域全部 tile：raw 與 H 的 R@K（主讀數 R@100）、z、t、e、消耗、展開、第一名干擾的類別 | arm`:`用法、FM、封閉式訊號 | `ExpTileConfusion` |
| `M-card` | 因子卡（真實照片版，只驗證）：① 區分性、② 干擾尾端 t、③ 跨 domain、④ 位移、⑤ 尺度與旋轉、⑥ 視窗聚合，各以 e 的變化（Δe = Δz + Δt）表示，預測 R@100 | arm`:`用法、FM、相位類 | `ExpPhaseSeparation`（`PS_OFF_SCHEDULE=card`，位置 `realphoto`） |
| `M-dense` | 因子卡（模擬查詢版，設計用的探針），與 `M-card` 同一份程式、同一套因子 | 同上 | `ExpPhaseSeparation`（`PS_OFF_SCHEDULE=card`，位置 `dense`） |
| `M-offset` | 相似度隨候選中心偏離的衰減 | 位置來源、半徑排程、特徵 | `ExpPhaseSeparation` |
| `M-realtest` | 全部真實照片的端到端：找到的張數 | arm`:`用法 | `RealTestGroups.sh` |

「raw」= 層級已知、尺度未知的實際條件；「H」= 尺度對齊的天花板。結論只用 raw。

每個 query：z =（正解分數 − 干擾平均）÷ 干擾 sd；t =（第 100 名干擾 − 干擾平均）÷ 干擾 sd（常態約 3.12）；e = z − t。R@100 = 比例(e > 0)，是等式。

## 5. 判準
| 名字 | 檢查什麼 | 條件的出處 |
|---|---|---|
| `Gate.CoAE.signal-untrained` | 訓練前：不訓練的描述子接上 FM 是否有用（下界式） | CoAE `spec.md` 的量測與判準節 |
| `Gate.CoAE.map-untrained` | 訓練前：共通圖本身可分、對來源穩（停止條件） | 同上 |
| `Gate.CoAE.map-with-fm` | 訓練前：共通圖接上 FM（只當訊號） | 同上 |
| `Gate.CoAE.trained` | 訓練有效：沒看過的來源上勝過 FM、重建達標 | 同上 |
| `Gate.CoAE.fm-kept` | 接上 FM 不拖累 FM | 同上 |
| `Gate.CoAE.from-target` | 不變性來自目標（只用 ref 訓練仍不變） | 同上 |
| `Gate.CoAE.source-gap` | 來源泛化：一致、不一致、未定 | `coae_gap.py`、CoAE `spec.md` |
| `Gate.CoAE.branch-swap` | 兩支各用訊號目標或對比：較好、較差、兩面、看不出 | `coae_gap.py`、CoAE `spec.md` |
| `Gate.shared.tile` | `M-tile` 的 raw R@100 ≥ 0.60 才送 `M-realtest`（以 uni2 cls_avg 0.605、找到 1690 校準；z 只列，不判） | `.claude/changespec/coae/answer.md` 的 `CoAE.Q11` |
| `Gate.shared.realtest` | `M-realtest` 的找到張數（全部 2009 張；找到 = 非 retrieval-only 且 ncc ≥ 0.6） | 下表 |

`Gate.shared.realtest` 的分段（一套，CoAE 與其他方法共用）：
| 找到的張數 | 結論 |
|---|---|
| ≥ 1805 | 追平 phasetiles |
| ≥ 1708 | 通過（85 %） |
| 1419–1707 | 有幫助、未通過 |
| 1269–1418 | 持平 |
| < 1269 | 變差 |

「有幫助」另有附帶條件（遺失數與真值命中），寫在 CoAE `spec.md`。

## 6. 資料與照片組
| 名字 | 定義 |
|---|---|
| `Data.train` | `@pure-train`：ki67_pure 的 train 分割，Ki67 100 張 |
| `Data.probe` | `@pure-half-val`：Ki67 10 張，不訓練、沒有真實照片 |
| `Data.real` | ki67_with_photo：16 張 slide、2009 張真實照片；只驗證，不訓練、不選設定 |
| `Sources.all3` | `ref` 加 `bench`、`bench-real`、`ad-chroma4` |
| `Sources.holdout-chroma` | 去掉 `ad-chroma4`：`ref` 加 `bench`、`bench-real` |
| `Sources.refonly` | 只有 `ref` |
| `Photos.all` | `Data.real` 的全部 2009 張 |
| `Photos.truth` | checklist `correct == 1` 的 1332 張 |
| `Photos.sampled` | tile 層級量測用過的 691 張（`ExpPhaseSeparation/samples.csv`） |
| `Photos.unsampled` | 其餘 1318 張；其中有真值的 641 張是 `Photos.unsampled-truth` |

## 7. 變更紀錄
| 日期 | 改了什麼 | 為什麼 | 出處 |
|---|---|---|---|
| 2026-11-16 | 新檔：名稱體系 v2 的唯一存放處 | 一個代號一份定義；CoAE 的 arm 代號與長名由 `Config.py` 的表產生 | 變更書的名稱體系 v2 節與文件規範節 |
| 2026-11-17 | 加 `CoAE.Q10`–`Q12`、`M-card`、`M-dense`、z/t/e 的定義、`WinEmbed` 讀 CoAE 的文法；checkpoint 改讀最後一個 epoch；`Gate.shared.tile` 改以 raw R@100 ≥ 0.60 判；`M-probe`、`M-audit`、`M-gap` 停用 | z 與召回不一致（干擾尾端非常態）；舊探針量不到召回；使用者決定 | `.claude/changespec/coae/answer.md` `CoAE.Q10`–`Q12` |
| 2026-11-17 | CoAE 的 FM 只寫在編碼器名稱的前綴 `<Fm>CoAE+<arm>`（`Giga`、`Uni2`）；arm 代號不再含 `.fm-<名>`（`NAME_PARTS` 刪該條，修飾順序 8–14 前移為 7–13）；`config_of_arm` 與 `coae_weights` 加 FM 參數；目錄名仍含 FM | 一個 FM 只說一次；gigapath 的名稱、目錄、cache id 不變 | 使用者 2026-11-17 同意；`.claude/changespec/coae-fm/spec.md` |
| 2026-11-24 | `WinEmbed` 的 `+op` 成為 embedder（可省略）：加 `+pca<dim>`（每 level 一個 PCA）、`+pca<dim>all`（合併 level 的對照）、`+rand<dim>`；權重由 `fit_proj.py` 寫 | 不訓練的窗向量（Wr）：問 512／1024 維線性壓縮保住多少 slidewin，與分層是否有幫助 | 使用者 2026-11-24 的決定；`.claude/changespec/coae/spec_winvit.md` Part 1 |
| 2026-11-24 | `WinEmbed` 的 embedder 再加四個：`+anc512`、`+anc1024`（WinViT 的起點，不訓練，`fit_init.py` 寫）、`+vit512`、`+vit1024`（訓練後，`training/WinViT/train.py` 寫）；權重 `WinEmbed/weights/<data>--<Fm>CoAE+<arm 代號>--<特徵>--<embedder>--best.pt`，檔內 arch 為 `winvit`；512 檔是 1024 檔的 G 前 512 列 | WinViT（2 層 pre-LN ViT + 5x5 anchor pool）：窗向量與查詢向量同一個函數，問訓練是否勝過起點與 slidewin | 使用者 2026-11-24 的決定；`.claude/changespec/coae/spec_winvit.md` Part 3 |
| 2026-11-24 | 訓練後的 WinViT 以機制命名：embedder `vit<寬度>-<碼>`（碼 = `Mechanisms.MECHANISMS` 中開著的機制字母，§3.5）；`+vit512`、`+vit1024` 刪除；`train.py` 的檔名與 `extra[embedder]` 寫新名；舊檔以 `scratch/winvit/rename_weights.py` 依檔內設定改名 | 第 1、2 輪的 run 都叫 `vit1024`，權重互相覆蓋；名字要說出機制 | 使用者 2026-11-24 的決定（根據機制命名） |
| 2026-11-24 | WinViT 的機制碼由單字母改為縮寫（`InfoNCE`、`SwDistill`、`CVC`、`OA`…，以 `+` 連接，§3.5）；`rename_weights.py` 把單字母碼的檔改成新名 | 單字母碼（`RDCA`）看不出機制 | 使用者 2026-11-24 的決定 |
| 2026-11-25 | WinViT：加機制 `NegNoGrad`（`--neg-nograd`）；刪舊的 `OA`、`CVC`、`ReconPyr` 與其 loss `attn`、`recon`、`--recon-cells`（§3.5） | 負例不帶梯度要比較；`OA`、`CVC` 修過 bug 後篩選仍無增益 | 使用者 2026-11-25 的決定 |
| 2026-11-25 | WinViT：加 `OvlMask`（`--zones overlap`，新預設；`--fn-overlap` 0.30；沒有 soft target）、`SelfNeg`（`winvit_top`、`--mined`）、`SharedNeg`（`--shared`）；刪 `NegNoGrad`（§3.5） | 與真值重疊 > 30 % 的窗不是負例（使用者的規則）；slidewin 選的難負例會變舊；`NegNoGrad` 有害（420 對 465） | 使用者 2026-11-25 的決定；`.claude/changespec/coae/spec_winvitneg.md` |
