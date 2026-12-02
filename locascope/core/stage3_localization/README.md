## stage3_localization

### 原則（stage module = 可重用純邏輯）

- **資料流**：Input（data + config）→ Output（結果 + metadata）
- **不做的事**：CLI 解析、print/plot、讀寫結果檔、挑最後候選人的 heuristics（這些放外層 main / orchestrator）
- **輸出要明確**：不要只回傳 tensor/array；請回傳結構化結果（dataclass）

### 檔案狀態標籤

每個模組標一個狀態，判準是「這是誰在用」，不是主觀印象：

- **canonical** — 這個 stage 目前真正被呼叫的實作。一個 stage 最多一個；
  `LocaScopePipeline`（或它委派的呼叫端）import 的就是它。
- **primitive** — 沒有自己的呼叫端，是被別的實作（canonical 或 legacy）拆出來
  共用的邏輯，通常是一個函式而非整個模組。
- **legacy** — 曾經負責跟 canonical 一樣的責任、現在被取代了，但還沒被移除
  ——通常是因為還有測試在測它，或它的一部分被 canonical 當 primitive 用。
  目標是被替換掉，不是被擴充。
- **baseline** — 從一開始就不是 canonical 的候選，是刻意獨立的對照方法，存在
  的價值是拿來比較，不是要接手 production。
- **diagnostic** — 拿來回答「系統現在的狀態／行為是什麼」的工具，沒有任何
  模組 import 它；通常在 `*/cli/` 或 `tests/` 底下。

legacy 跟 baseline 最容易混——判準是「它曾不曾是跟 canonical 同一個責任的候
選」：legacy 曾經是（或就是被取代前的 canonical），baseline 從來就不是。

### 方法一覽

stage 3 的點方法只有**一個** localizer：`PointLocalizer`。它的設定 `PointLocalizerConfig` 由各 phase 的小 config 組成，每個 phase 一張 registry、
一個小 config、一張 recipe 表；不同的「做法」是 phase 的提供者（一個類別、一個小 config、各表一列），不是子類別。整個 localizer 換掉的只有清單策略
`cascade-list`（`METHODS` 只有它）。

| phase | 責任 | registry | 提供者（檔） |
|---|---|---|---|
| finder = extractor + matcher | 找 query 與 crop 的點對 | `EXTRACTORS`、`MATCHERS`、`FINDERS`（`PointMatching.py`） | extractor：`sift`、`akaze`（`PhaseOpenCV.py`）；`aliked`、`superpoint`、`disk`、`lgsift`（lightglue 套件自己的 SIFT：opencv backend、RootSIFT、附 scale/ori，sift_lightglue 權重所訓練的 extractor）（`PhaseLightGlue.py`）；`keynet-affnet-hardnet`、`dedode`（recipe `dedode-b`、`dedode-g`，G 另載 DINOv2）（`PhaseKornia.py`）。matcher：`nn-ratio`（`PhaseOpenCV.py`）；`lightglue`；`adalam`、`dual-softmax`。joint（特徵與匹配一體）：`loftr`（`PhaseKornia.py`）|
| fitter | 擬合 | `ESTIMATORS`、`WARPS`（`PointFit.py`） | `FitterConfig`：ransac／magsac × 單應／仿射／相似 |
| confirmer | 信心與停止 | `CONFIDENCE`（`PointFit.py`） | `ConfirmerConfig`：`ratio`、`ncc`、`ncc-stop` |
| ops | 接受的擬合之後做的事 | `OPS`（`PointFit.py`） | `EccOpConfig`：`ecc` |

| 檔 | 責任 |
|---|---|
| `PointMatching.py` | finder 的契約與共用：`Features`、`Requirements`、`Extractor`、`PairMatcher`、`PairFinder`、`ExtractMatch`（extractor + matcher 的 finder；鎖、`torch.no_grad`、旋轉、計時由它一人擁有）、`PhaseClock`、`QueryFeatureCache`、`unrotate_points`、`check_installed`；基底 config `ExtractorConfig`、`MatcherConfig`、`FinderConfig`、`ExtractMatchConfig`；registry |
| `PointFit.py` | 擬合、確認、op：`is_invertible`、`FitFrame`、`CONFIDENCE`、`ESTIMATORS`、`WARPS`、`OPS`；小 config `FitterConfig`、`ConfirmerConfig`、`EccOpConfig` |
| `PhaseOpenCV.py`、`PhaseLightGlue.py`、`PhaseKornia.py` | 各套件的提供者與它們的小 config（套件在建構模型時才 import） |
| `PhaseRecipes.py` | 文法的詞彙表：`EXTRACTOR_RECIPES`、`JOINT_RECIPES`、`MATCHER_RECIPES`、`FITTER_RECIPES`、`CONFIRMER_RECIPES`、`OP_RECIPES`、`DEFAULT_MATCHER` |
| `Grammar.py` | arm 文法：`parse`、`spell` |
| `PointLocalizer.py` | 唯一的 localizer：`PointLocalizerConfig`（finder、fitter、confirmer、ops 加搜尋外框）、`PointLocalizationResult`、`PointLocalizer`、`verify_pairs`、`verify_in_rank_order` |
| `LocalizerCascadeList.py` | 清單策略 `cascade-list`（見下） |
| `StageInterface.py`、`FitView.py` | 共有介面；擬合結果的視圖與 ncc |
| `__init__.py` | `METHODS`（`cascade-list`）；`recipe(spec)`；`localizer_class(cfg)` |
| `LocalizerSift.py`、`LocalizerLoftr.py`、`LocalizerAlikedLightGlue.py` | 已退役（只剩一行說明內容搬去哪）；刪檔待使用者同意 |

#### arm 文法

`--stage3 [x<N>:]<extractor>[-<matcher>]:<fitter>-<confirmer>[-<op>...]`；joint 佔 `<extractor>[-<matcher>]` 的位置。
matcher 省略時用 `DEFAULT_MATCHER`（sift、akaze→`nn-ratio`；aliked、superpoint、disk、lgsift→`lightglue`；keynet→`adalam`；
dedode-b、dedode-g→`dual-softmax`）。名字以各表的名字切，不盲切 `-`。沒有權重的組合
（`akaze-lightglue`）在解析時 `ValueError`。label 一律寫出 matcher：`sift:magsac-ncc-stop` 與 `sift-nn-ratio:magsac-ncc-stop` 是同一個
config、同一個 `Stage.id`（`sift-nn-ratio-magsac-ncc-stop-<hex>`）；joint 的 label 就是它的名字（`loftr`）。例：`sift:ransac-ratio`、`x2:sift:magsac-ncc-stop-ecc`、`disk-lightglue:magsac-ncc-stop`、`loftr:ransac-ncc-stop`。`loftr` 一律不縮小（`LoftrConfig(side=0)`，圖原尺寸右/下裁到 8 的倍數）。
`loftr-builtin`（`side=840`，長邊至多 840、照片同比例縮、邊長取 8 的倍數，點換回原解析度）是 LoFTR 原本的做法，只給擬真值用（以 recipe 欄位帶，
預設 0 = 不縮小，所以 `loftr` 不變）。
`roma`（`PhaseRoma.py`，joint）：RoMa outdoor，clone `<OUTPUT_ROOT>/repo/RoMa`（`paths.REPOS_DIR`） 在 commit `77f8d688…`（HEAD 與 23 個原始檔的 sha256 都檢查），權重
`roma_outdoor.pth`＋`dinov2_vitl14_pretrain.pth` 只讀本地。`roma` = 量測：原尺寸、只做 coarse（tensor 輸入、`upsample_preds=False`、`use_custom_corr=False`）；
照片與 crop 一對必須同尺寸（不同就 `ValueError`，不補邊：補 0 會讓 coarse 全域比對崩掉，ExpDiagRoma 881096：76 內點對未補邊的數千）；邊長不是 14 的倍數也 `ValueError`。
`roma-builtin` = RoMa 自己的做法（PIL、coarse 560、upsample 864，圖被縮成方形），只給擬真值用。
舊寫法（`sift:ncc-stop-magsac`）不留別名，只存在於一次性的遷移程式裡。外框（`padding` 2、`topk` 100、`coarsen` 1、`workers` 12、
`flat`）只寫在 `Grammar.parse` 一處。

#### 加一個提供者

一個類別（`CONFIG` 指回自己的 config）、一個 `@register('<phase>_<kind>')` 的 frozen dataclass 小 config（`KIND`、literal `BASELINE`、`VERSION`；
extractor 另有 `MAX_COARSEN`）、`PhaseRecipes.py` 該 phase 表的一列（每個欄位都寫出來）、`PointMatching.py` registry 的一列；extractor 還要
`DEFAULT_MATCHER` 一列，matcher 的 `TAKES` 寫它接受的 extractor 與權重。不改 `PointLocalizer`、bench、pipeline。提供者的 `extract`／`match`
不自己計時、不上鎖。

#### `cascade-list` — 級聯確認：兩張候選名單、兩段檢查

`--stage3 cascade-list:<recipe>`。stage 2 交來一張原始的窗名單（後面不接 Merge）；`cascade-list` 用兩個 Merge recipe 各合併一次
（`RetrieverMergeBoxes.merged_candidates`，合併的唯一擁有者），第一段名單 A 交給內層 localizer a，有結果達到內層的停止條件就結束；
沒找到才跑第二段名單 B 與內層 localizer b。回傳的 `LocalizationResultSet` 第一段在前、第二段在後，`rank` 是合起來的順序。
recipe 名字 `<名單A>-x<a>-<名單B>-x<b>-<內層 arm>`，例 `nms-x4-seed-x2-sift-magsac-ncc-stop`；每段的解析度是內層設定的
`coarsen`，檢查的框數是內層的 `topk`（100）。`x<N>:cascade-list:...` 不接受（沒有自己的 coarsen）。`STAGE3_TOPK` 必須等於兩段
`merge.topk_in` 的較大者（300），否則建構時報錯。每個 output 列多 `list_pass`、`list_name`、`pass_rank`、`merge_s`（該段做名單的秒數）、
`pass_s`（該段整段秒數，含合併）與框的欄位；照片的 `t_s` 是兩段加合併的總和。`merge_s` 由 `timed_merge` 量，stage 2 的 `Merge` phase 用同一個
函式量自己的合併（輸出的 `merge_s` extra）。

#### `PointLocalizer` — canonical

`LocaScopePipeline`（`locascope/core/pipeline.py`）由 `stage3_localization.recipe` 建出定位器。把 retrieval 給的 tile 級精度（誤差 ≤ 1 tile）
用點對 + 穩健擬合細化到 sub-pixel。`StageInterface.py` 定義所有定位器共有的介面：`Localizer` protocol、
`LocalizationResult`（一個驗證過的候選）、`LocalizationResultSet`（`.best` = confidence 最大者，平手取名次較前的）。

- **入口**：`PointLocalizer(stage3_localization.recipe('sift:ransac-ratio')[2], device=None).build(wsi)`（`recipe` 回
  `(method, name, config, localizer class)`）。然後 `localize(query, CandidateSet, topk) → LocalizationResultSet`：驗證 stage 2 名次最前的 `topk`
  個候選，query 的特徵只算一次，各候選的 crop／配對／擬合各用一條 thread。要單獨跑一個候選（畫圖、`test_locascope_stages`）用
  `localize_one(query, cs, rank=0) → PointLocalizationResult`。用自己 `build` 建的 `SlideReader` 讀圖，不向 retriever 借。`workers`、`schedule`
  不進 identity。`device` 是 CUDA 時 sift 的配對在 GPU 上做（`knn_ratio_matches`，在 `PhaseOpenCV.py`），否則用 OpenCV BFMatcher；配對結果相同。
- **三步**（畫圖時可逐步跑，先 `prepare(query, cs, rank)`）：
  1. `read_wsi_crop(padding)` — 候選視窗 `±padding` tile，夾在它的 region 內，在候選集的
     level 上讀；`crop_origin_l0` 是這次讀圖真正的 level-0 整數起點
  2. `detect_and_match()` — query 與 crop 的點對，由 `finder` 找
  3. `estimate_homography()` — 擬合 H（query px → crop px）；crop 的像素 (u, v) 在 level-0
     的 `crop_origin_l0 + (u, v) * ds`，所以 query 的 (0, 0) 和中心經 H 後直接得到 level-0
     位置，保留小數。inlier 不足或 H 退化時 fallback 回候選視窗本身的位置。
- **Output** `PointLocalizationResult`（`LocalizationResult` 的子類）：`x0/y0`、`center_x0/y0`（level-0，
  float）、`confidence`（`confirmer.kind` 說的值；失敗為該類型的 `no_fit`）、`H`、
  `inlier_count`、`match_count`、`success`、`rank`、`candidate`、`ds`、`level`、`crop_l0`
  （crop 的 level-0 框）、`pairs`（每個配對：query 像素、crop 配對點的 level-0
  位置、描述子距離、是否為 inlier）。擬合失敗時位置退回候選視窗本身，呼叫端不必另外判斷成功與否。
  中心點優先於左上角：query 繞自己中心旋轉，中心不受旋轉影響。
- **crop 原點記讀圖起點**，不記 `int(region.x / ds) + x0`：後者截掉 region 原點的小數，而 openslide 以 bilinear 取樣，回報位置會偏 `-frac(region.x / ds) * ds` 個 level-0
  像素（BRACS L1 約 1 µm、L2 約 4 µm）。記讀圖起點的誤差 < 0.025 level 像素（量測記在 `log/TODO.log`）。

### 有外部依賴的提供者的 VERSION 規則（aliked、superpoint、disk、lgsift、keynet、dedode、lightglue、adalam、loftr ...）

1. **誰帶**：提供者的小 config 在自己的類別本體宣告 `VERSION`，從 1 起（`AlikedExtractorConfig`、`LightGlueMatcherConfig`、`LoftrConfig` ...）；
   record 的 `versions` 寫 `{'AlikedExtractorConfig': 1, 'LightGlueMatcherConfig': 1}`。沒有外部依賴的提供者（sift、akaze、nn-ratio）`VERSION = 0`
   （不入 record）。
2. **代表什麼**：該提供者的 `Requirements`（`pins`：套件版本或 git commit；`weights`：權重檔路徑 → sha256），以及提供者程式本身。
3. **何時 bump**：pins 或 weights 的字面值有任何改變（升級 kornia／lightglue、換權重檔、fine-tune 後的新權重取代原權重），或提供者的前後處理改了輸出。
   修 bug 而輸出不變則不 bump。
4. **效果**：`record_diff` 比對 `versions`，舊 VERSION 的快取條目變 `stale`。
5. **pins／weights 的角色**：建構 localizer 時 `check_installed(F.requirements(cfg.finder), ...)` 比對已安裝的套件與權重檔，不符就 `RuntimeError`。
   每個權重的 sha256 都釘在提供者裡（來源 `model_weights/torch/hub/checkpoints/SHA256SUMS_2026-11-27.txt`）；提供者建模型前呼叫 `use_local_hub()`（torch hub 指向 `model_weights/torch/hub`，不連網）；sha 不符就拒絕。`dual-softmax` 的原始碼檔（DeDoDe repo commit `6d156183…`）也以 sha256 釘在它的 `TAKES`。
6. **守門**：`tests/test_config_identity.py` 的 `_LEARNED_PINS` 釘「head → finder 的 VERSIONs → `short_id(pins 與 weights)`」；
   改了 pins／weights 卻沒 bump，`TestConfig` 失敗並印出要釘的新值。

