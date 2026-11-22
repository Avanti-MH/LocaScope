# LocaScope.py — v1 Design

> **這份設計已經實作，只是名字不同。** 實作在 `locascope/core/pipeline.py`
> （見 MILESTONE M5）：
>
> | 本文件 | 實作 |
> |---|---|
> | `class LocaScope` | `class LocaScopePipeline` |
> | `locate(query, mpp=None, ...)` | `run(img)` |
> | `LocaScopeResult` | `LocaScopeQueryResult` |
> | `TissuesRegionsMask.from_wsi(wsi, ds=seg_ds).filter_regions(r)` | `TissueMaskConfig.build(wsi)`（recipe 由 `mask_cfg` 決定；cache 走 `MaskMaker`） |
> | `mask.filter_patchable(tile_size, ds)` | `mask.patchable(side_l0)`，回傳 view，不改原 mask |
> | `GigaPathSlidingWinSim(...)`（已移除） | sliding window 是 stage 2 的一種 retriever：`--stage2 slidewin:gigapath`（`stage2_retrieval/RetrieverSlidingWinSimRot.py`）；stage 1 同理，`--stage1 knn:gigapath` 等 |
> | `.find_best()` → `SlideWinSimResult` | `retriever.retrieve(EstMppResult, query)` → `RetrievalOutput`，其 `.candidates` 是 `CandidateSet`（`stage2_retrieval/Retriever.py`、`StageInterface.py`）；retriever 之後可接 reranker，合成一個 `MultiPhases` |
> | `SiftRansacLocalizer(container, query, location).read_wsi_crop()...` | `LocalizerSift(...).build(wsi).localize(query, CandidateSet, topk)` → `LocalizationResultSet`，位置以 level-0 記帳 |
> | `retrieval.best_x0` 等像素欄位 | `cs.origin_l0(cs.best)`、`cs.centre_l0(...)`：由候選集換算，不另存 |
>
> 實作另外多了本文件沒有的：每個 stage 以 spec（`"method:recipe"`）或已建好的物件傳入、
> 整條 pipeline 共用同一個 mask（`build()` 時綁定）、三個 stage 各自 try/except 並保留前面
> stage 的結果。pyramid level 不在 pipeline 裡選：stage 2 搜哪一層、routed 那一層放不下 query
> 時怎麼辦，是 retriever 自己的事（`CandidateSet.level`、`irretrievable_lvl`、`alter_lvl`）。
> 下面保留為當初的設計紀錄，不再同步更新；開放問題的現況見 `log/TODO.log`。

## Pipeline

```
query image (np.ndarray / PIL)
    │
    ├─ QueryPatchContainer.extract_all(tile_size, overlap)
    │
    ├─ [mpp=None] KnnEstMpp.estimate(qpc)  →  mpp_est
    │  [mpp=float] skip, use directly
    │
    ├─ TissuesRegionsMask.from_wsi(wsi, ds=seg_ds)
    │    .filter_regions(min_region_ratio)
    │    .filter_patchable(tile_size, ds_est)
    │
    ├─ GigaPathSlidingWinSim(wsi, encoder, mask, mpp, tile_size, overlap)
    │    .build_wsi_features()
    │    .build_query_features(qpc)
    │    .compute_sim_maps()
    │    .find_best()                               →  SlideWinSimResult
    │
    └─ LocalizerSift(wsi_container, qpc, retrieval)       (a PointLocalizer subclass)
         .read_wsi_crop()
         .detect_and_match()
         .estimate_homography()                     →  PointLocalizationResult
                                                    →  LocaScopeResult
```

---

## Result

```python
@dataclass
class LocaScopeResult:
    x: int                      # level-0 top-left X  (sift.x0 if success, else retrieval.best_x0)
    y: int                      # level-0 top-left Y
    mpp: float                  # mpp used (estimated or provided)
    retrieval: SlideWinSimResult
    sift: PointLocalizationResult

    @property
    def sift_success(self) -> bool:
        return self.sift.success
```

---

## Class

```python
class LocaScope:
    def __init__(
        self,
        wsi: openslide.OpenSlide | str,
        device: str | torch.device = 'auto',
        tile_size: int = 256,
        overlap: bool = True,
        seg_ds: float = 32.0,
        min_region_ratio: float = 0.10,
        batch_size: int = 1024,
    )

    def build(self) -> None
        """建 tissue mask + WSI patch features，多 query 只需呼叫一次"""

    def locate(
        self,
        query: np.ndarray | PIL.Image.Image,
        mpp: float | None = None,
        sift_padding: int = 2,
        min_inliers: int = 10,
    ) -> LocaScopeResult
```

### `__init__` 參數

| 參數 | 說明 |
|---|---|
| `wsi` | path 或已開啟的 OpenSlide object |
| `device` | `'auto'` = cuda if available |
| `tile_size` | patch 邊長（px @ target level） |
| `overlap` | sliding window 是否做 half-tile overlap |
| `seg_ds` | 組織分割用的 downsample（傳給 `from_wsi`） |
| `min_region_ratio` | filter_regions 閾值 |
| `batch_size` | GigaPath encode batch size |

### `build()`

1. load GigaPath model（若尚未載入）
2. `TissuesRegionsMask.from_wsi(wsi, ds=seg_ds)`
3. `mask.filter_regions(min_region_ratio)`
4. `GigaPathSlidingWinSim.build_wsi_features()`（feature cache 存在 self）

### `locate(query, mpp, ...)`

1. `QueryPatchContainer.extract_all(tile_size, overlap)`
2. `mpp=None` → `KnnEstMpp.estimate(qpc)` → `mpp_est`
3. `mask.filter_patchable(tile_size, ds_est)`（每次 locate 用當次 mpp 算）
4. `GigaPathSlidingWinSim.build_query_features(qpc)`
5. `.compute_sim_maps()` → `.find_best()` → `retrieval`
6. `LocalizerSift(...).estimate_homography()` → `sift`
7. 回傳 `LocaScopeResult`

---

## 開放問題

- `filter_patchable` 每次 locate 重跑 → 可能改變 `mask.tissue_regions`，多 query 時有副作用，考慮 copy 或在 locate 內用 temp list
- `wsi` 由呼叫者管理 lifetime（LocaScope 不 close），需在 docstring 說明
- MPP 估算失敗時的 fallback 策略（目前 KnnEstMpp 一定給結果）
- 是否暴露 `wsi_container`、`localizer` 供外部 debug 用
