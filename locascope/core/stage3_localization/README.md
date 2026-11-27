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

#### 檔案（一個做法一個模組；共用的三個、方法的三個）

| 檔 | 責任 |
|---|---|
| `PointMatching.py` | 點對尋找器的契約 `PointMatcher`（`rotates`、`PINS`、`WEIGHTS`、`from_config`、`query_features`、`match`）與共用零件：`unrotate_points`、`check_installed`（建構時比對 `PINS`／`WEIGHTS`）、`QueryFeatureCache` |
| `PointFit.py` | 擬合工具（不是基底類別；不載入 torch）：`is_invertible`、`FitFrame`、`CONFIDENCE`、`ESTIMATORS`、`WARPS`、`REFINERS` |
| `PointLocalizer.py` | 「點對 → 擬合」這一族定位器的基底：`PointLocalizerConfig`（共用欄位）、`PointLocalizationResult`、`PointLocalizer`（流程只寫一次；子類別只宣告 `CONFIG` 與 `MATCHER`）、`verify_pairs`、`verify_in_rank_order` |
| `LocalizerSift.py` | 方法 `sift`：`SiftMatcher`、`knn_ratio_matches`、`LocalizerSiftConfig`（多一個 `ratio`）、`SIFT_RECIPES`、`LocalizerSift` |
| `LocalizerLoftr.py` | 方法 `loftr`：`LoftrMatcher`、`LocalizerLoftrConfig`、`LOFTR_RECIPES`、`LocalizerLoftr` |
| `LocalizerAlikedLightGlue.py` | 方法 `aliked-lightglue`：`AlikedLightGlueMatcher`、`LocalizerAlikedLightGlueConfig`、`ALIKED_LIGHTGLUE_RECIPES`、`LocalizerAlikedLightGlue` |
| `LocalizerCascadeList.py` | 方法 `cascade-list`（級聯確認；不是點方法，見下）：`CascadePass`、`LocalizerCascadeListConfig`、`CASCADE_LIST_RECIPES`、`CascadeListResult`、`LocalizerCascadeList` |
| `StageInterface.py`、`FitView.py` | 共有介面（見下）；擬合結果的視圖與 ncc |
| `__init__.py` | `METHODS`：`sift`、`loftr`、`aliked-lightglue`、`cascade-list`；`recipe(spec)`；`localizer_class(cfg)` |

#### `cascade-list` — 級聯確認：兩張候選名單、兩段檢查

`--stage3 cascade-list:<recipe>`。stage 2 交來一張原始的窗名單（後面不接 Merge）；`cascade-list` 用兩個 Merge recipe 各合併一次
（`RetrieverMergeBoxes.merged_candidates`，合併的唯一擁有者），第一段名單 A 交給內層 localizer a，有結果達到內層的停止條件就結束；
沒找到才跑第二段名單 B 與內層 localizer b。回傳的 `LocalizationResultSet` 第一段在前、第二段在後，`rank` 是合起來的順序。
recipe 名字 `<名單A>-x<a>-<名單B>-x<b>-<內層方法>-<內層 recipe>`，例 `nms-x4-seed-x2-sift-ncc-stop-magsac`；每段的解析度是內層設定的
`coarsen`，檢查的框數是內層的 `topk`（100）。`x<N>:cascade-list:...` 不接受（沒有自己的 coarsen）。`STAGE3_TOPK` 必須等於兩段
`merge.topk_in` 的較大者（300），否則建構時報錯。每個 output 列多 `list_pass`、`list_name`、`pass_rank`、`merge_s`（該段做名單的秒數）、
`pass_s`（該段整段秒數，含合併）與框的欄位；照片的 `t_s` 是兩段加合併的總和。`merge_s` 由 `timed_merge` 量，stage 2 的 `Merge` phase 用同一個
函式量自己的合併（輸出的 `merge_s` extra）。

#### `PointLocalizer` — canonical

stage 3 的方法在 `stage3_localization/__init__.py` 的 `METHODS` 註冊（`sift`、`loftr`、
`aliked-lightglue`；規格 `--stage3 <method>:<recipe>`，例 `sift:default`、`loftr:ncc-stop`），
`LocaScopePipeline`（`locascope/core/pipeline.py`）由此建出定位器。
把 retrieval 給的 tile 級精度（誤差 ≤ 1 tile）用點對（SIFT／LoFTR／ALIKED+LightGlue）+ RANSAC homography
細化到 sub-pixel。`StageInterface.py` 定義所有定位器共有的介面：`Localizer` protocol、
`LocalizationResult`（一個驗證過的候選）、`LocalizationResultSet`（`.best` = confidence 最大者，
平手取名次較前的）。

- **入口**：`LocalizerSift(SIFT_RECIPES['default'], device=None).build(wsi)`，或
  `stage3_localization.recipe('<method>:<recipe>')`（回 `(method, recipe, config, localizer class)`）。
  設定是 `PointLocalizerConfig`（共用欄位：`min_inliers=10, padding=2, ransac_px=5.0, topk, stop,
  confidence_type, min_confidence, estimator, warp, refine, workers`）加各方法自己的欄位
  （`LocalizerSiftConfig.ratio=0.75`）；`sift:default` 的 `topk=100, workers=8`，`workers` 不進 identity。
  然後 `localize(query, CandidateSet, topk) → LocalizationResultSet`：驗證 stage 2 名次最前的 `topk`
  個候選，query 的特徵只算一次，各候選的 crop／配對／擬合各用一條 thread。要單獨跑一個候選
  （畫圖、`test_locascope_stages`）用 `localize_one(query, cs, rank=0) → PointLocalizationResult`。
  用自己 `build` 建的 `SlideReader` 讀圖，不向 retriever 借。`device` 是 CUDA 時 sift 的配對在 GPU 上
  做（`knn_ratio_matches`，在 `LocalizerSift.py`），否則用 OpenCV BFMatcher；配對結果相同。
- **三步**（畫圖時可逐步跑，先 `prepare(query, cs, rank)`）：
  1. `read_wsi_crop(padding)` — 候選視窗 `±padding` tile，夾在它的 region 內，在候選集的
     level 上讀；`crop_origin_l0` 是這次讀圖真正的 level-0 整數起點
  2. `detect_and_match()` — query 與 crop 的點對，由該方法的 matcher 找（sift：SIFT keypoint + BFMatcher(knn=2) + Lowe ratio；loftr、aliked-lightglue：各自的模型）
  3. `estimate_homography()` — RANSAC H（query px → crop px）；crop 的像素 (u, v) 在 level-0
     的 `crop_origin_l0 + (u, v) * ds`，所以 query 的 (0, 0) 和中心經 H 後直接得到 level-0
     位置，保留小數。inlier 不足或 H 退化時 fallback 回候選視窗本身的位置。
- **Output** `PointLocalizationResult`（`LocalizationResult` 的子類）：`x0/y0`、`center_x0/y0`（level-0，
  float）、`confidence`（接受的擬合為 `inlier_count / match_count`，失敗為 0.0）、`H`、
  `inlier_count`、`match_count`、`success`、`rank`、`candidate`、`ds`、`level`、`crop_l0`
  （crop 的 level-0 框）、`pairs`（每個配對：query 像素、crop 配對點的 level-0
  位置、描述子距離、是否為 inlier）。擬合失敗時位置退回候選視窗本身、`confidence` 為 0，
  呼叫端不必另外判斷成功與否。
  中心點優先於左上角：query 繞自己中心旋轉，中心不受旋轉影響。
- **2026-10-05 前的記帳**把 crop 原點記成 `int(region.x / ds) + x0`，截掉 region 原點的
  小數；openslide 以 bilinear 取樣，所以回報位置偏 `-frac(region.x / ds) * ds` 個 level-0
  像素（BRACS L1 約 1 µm、L2 約 4 µm）。現在直接記讀圖起點；新舊記帳在已知位置上的
  比對（舊的誤差等於 -frac，新的 < 0.025 level 像素）記在 `log/TODO.log`。

### 學習式方法的 VERSION 規則（`loftr`、`aliked-lightglue`）

1. **誰帶**：方法的設定類別（`LocalizerLoftrConfig`、`LocalizerAlikedLightGlueConfig`）在自己的類別本體宣告
   `VERSION`，從 1 起；record 的 `versions` 會寫 `{'LocalizerLoftrConfig': 1}`。sift 沒有外部模型，`VERSION = 0`
   （不入 record，既有快取仍 hit）。
2. **代表什麼**：該方法 matcher 的 `PINS`（套件版本或 git commit）與 `WEIGHTS`（權重檔路徑 → sha256），以及
   matcher 程式本身。
3. **何時 bump**：`PINS` 或 `WEIGHTS` 的字面值有任何改變（升級 kornia／lightglue、換權重檔、fine-tune 後的新權重
   取代原權重），或 matcher 的前後處理改了輸出。修 bug 而輸出不變則不 bump。
4. **效果**：`record_diff` 比對 `versions`，舊 VERSION 的快取條目變 `stale`，下次執行重算並覆寫同名檔
   （id、`Stage.id` 不變）。
5. **`PINS`／`WEIGHTS` 的角色**：建構時 `check_installed` 比對已安裝的套件與權重檔，不符就 `RuntimeError`。
6. **守門**：`tests/test_config_identity.py` 的 `_LEARNED_PINS` 釘「VERSION → `short_id(PINS 與 WEIGHTS)`」；
   改了 `PINS`／`WEIGHTS` 卻沒 bump，`TestConfig` 失敗並印出要釘的新值。

### 各 recipe 的實測比較（2026-11-20，`scratch/realtest/ExpStage3.sh` 的 recheck）

量法：RealTest 的 stage 2 候選（快取）不變，只換 stage 3，對照舊方法 `sift:default` 的答案。找到 = ncc ≥ 0.6。
分類（舊方法找到的照片）：新答案離舊答案中心 ≤ 32 level-0 px 為 **same**（不論新 ncc）；新答案找到但 > 32 px 為
**moved**；沒找到且 > 32 px 為 **lost**。舊方法沒找到的照片：新答案找到為 **gained**。時間是每張照片 stage 3 的牆鐘中位數。

**全量**（2009 張，8 GPU 一個 job、每個 stage 2 切 4 份同時跑）

| stage 3 | stage 2 | 舊找到 | lost | moved | 舊沒找到 | gained | 秒（找到／沒找到） | 結果目錄 |
|---|---|---|---|---|---|---|---|---|
| `sift:ncc-stop-magsac-ecc` | `phasetiles:localphase` | 1805 | 0 | 0 | 204 | 3 | 5.45／17.57 | `recheck_sift-ncc-stop-magsac-ecc-7dd87b09a0786ed5/every`（805681，70 分） |
| `sift:ncc-stop-magsac-ecc` | `slidewin:uni2-avg` | 1690 | 0 | 1 | 319 | 1 | 5.38／17.78 | 同上 |
| `sift:ncc-stop-magsac` | `phasetiles:localphase` | 1805 | 0 | 0 | 204 | 0 | 3.96／13.65 | `recheck_sift-ncc-stop-magsac-c02a0e7d26b0d998/every`（813348，52 分） |
| `sift:ncc-stop-magsac` | `slidewin:uni2-avg` | 1690 | 0 | 1 | 319 | 1 | 4.11／13.80 | 同上 |
| `loftr:ncc-stop` | `phasetiles:localphase` | 1805 | 8 | 0 | 204 | 2 | — | `recheck_loftr-ncc-stop-36faeb34844589dd/every`（805787） |
| `loftr:ncc-stop` | `Uni2CoAE+RN3:SlidingWindow::latent-map-move96+mean`* | 1771 | 4 | 0 | 238 | 2 | — | 同上 |
| `aliked-lightglue:ncc-stop` | `phasetiles:localphase` | 1805 | 7 | 0 | 204 | 2 | — | `recheck_aliked-lightglue-ncc-stop-36faeb34844589dd/every`（805788） |
| `aliked-lightglue:ncc-stop` | `Uni2CoAE+RN3:SlidingWindow::latent-map-move96+mean`* | 1771 | 3 | 0 | 238 | 2 | — | 同上 |

\* 這個 stage 2 的舊答案是 `sift:ncc-stop`（它的快取只有這一個），其他列的舊答案是 `sift:default`。  這個 stage 2 在 2026-11-22 前叫 `Uni2CoAE+RN3:PhaseTiles::latent`，快取已改名。

**樣本**（`phasetiles:localphase`，300 張舊找到 + 30 張舊沒找到，含 22 張低 ncc 清單；單 GPU）

| stage 3 | 自由度 | lost | moved | gained（30） | 秒（找到／沒找到） |
|---|---|---|---|---|---|
| `sift:ncc-stop`（RANSAC） | 單應 8 | 0 | 0 | 0 | 4.00／12.96 |
| `sift:ncc-stop-magsac` | 單應 8 | 0 | 0 | 0 | 2.89／9.89 |
| `sift:ncc-stop-magsac-ecc` | 單應 8 + ECC | 0 | 0 | 2 | 4.48／12.95 |
| `sift:ncc-stop-magsac-affine` | 仿射 6 | 0 | 0 | 0 | 3.94／13.02 |
| `sift:ncc-stop-similarity`（RANSAC） | 相似 4 | 0 | 0 | 0 | 3.40／11.09 |

**單程序速度**（`MODE=time`，同 31 張照片，`phasetiles:localphase`，12 worker）：`sift:ncc-stop-magsac-ecc` 每張平均
7.82 秒；`loftr:ncc-stop` 3.21 秒；`aliked-lightglue:ncc-stop` 5.54 秒。sift 每個候選 1.28 秒，其中 crop 的 SIFT 佔
1.16 秒（約 90%）。

**結論**
- 不丟照片：sift 的各 recipe 在全量與樣本上 lost 都是 0；`loftr` 丟 8／4、`aliked-lightglue` 丟 7／3。
- 有 gained 的 sift recipe 只有加 ECC 精修的 `magsac-ecc`（全量 3＋1），使用者已看過 gained 的圖並接受。
- 最快且不丟：`sift:ncc-stop-magsac`（比 `magsac-ecc` 快約 25%，但 gained 0）。
- 學習式方法快（loftr 約 sift 的 2.4 倍），但會丟照片；`loftr` 的 lost 有一半是位置對、ncc 差一點（0.54–0.60）。
- 沒量過的：仿射或相似再加 ECC；loftr／aliked 換擬合器或加 ECC；仿射、相似、RANSAC 的全量。
