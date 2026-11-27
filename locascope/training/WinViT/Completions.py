'''What the decoder's token of a masked, covered query tile must rebuild: the strategies of the cross-view completion, in a registry (`COMPLETIONS`:
the loss name -> the strategy). The trainer takes the head, the target and the end-of-epoch step of each from the `Completion` interface and knows nothing else
of them.

    TwinFeature      `recon_feat`  the feature (cls') the frozen encoder gives the tile of the TWIN photo (the same place and geometry, no photometric
                                    gap), unit and centred by the network's `tile_mean`; the head is `Aux.FeatureHead`; its copies of the window and of
                                    the photo's own tile are only for monitoring
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from locascope.core.stage2_retrieval.Context import QueryFeatures, encode_query
from locascope.training.WinEmbed.Embed import require_finite
from locascope.training.WinEmbed.Visits import FovResult
from locascope.training.WinViT.Aux import FeatureHead
from locascope.training.WinViT.Negatives import WinViTFov


@dataclass(frozen=True)
class CompletionContext:
    '''What a completion is built from: the token and feature widths, the device.'''
    dim: int
    in_dim: int
    device: torch.device


@dataclass
class CompletionInput:
    '''The G FoVs of one step that have one grid `shape` (a, b), as a completion sees them: `fovs`, `pick` `[G, n]` bool (masked and covered; `pick_host` the
    same on the host), `overlap` `[G, n, m]`, the raw features of the windows' tiles `window_raw` `[G, m, F]` and of the queries' `query_raw` `[G, n, F]`
    (row-major), the network's `tile_mean` `[F]`.'''
    fovs: List[WinViTFov]
    shape: Tuple[int, int]
    pick: torch.Tensor
    pick_host: np.ndarray
    overlap: torch.Tensor
    window_raw: torch.Tensor
    query_raw: torch.Tensor
    tile_mean: torch.Tensor


class Completion:
    '''One way to say what the decoder's token of a masked, covered query tile must rebuild. `scan` is the key of `Geometry.SCANS` it reads ('': none).'''
    scan: str = ''

    def head(self) -> nn.Module:
        '''The prediction head: a token `[k, dim]` -> the prediction (training only, kept in `Trainee.aux[<loss name>]`).'''
        raise NotImplementedError

    def prepare(self, res: FovResult) -> None:
        '''Called once on the thread that makes the FoVs, while `res` is valid (before the next is asked for).'''
        return None

    def targets(self, seen: CompletionInput, device: torch.device) -> Any:
        '''The target of the picked tiles of the FoVs of `seen` (no gradient): one row a picked tile, the FoVs in order, a FoV's tiles row-major (the order of
        `seen.pick.nonzero()`).'''
        raise NotImplementedError

    def split(self, pred: Any, target: Any, counts: List[int]) -> List[Tuple[Any, Any]]:
        '''`(pred, target)` of each FoV, from the rows of all of them (`counts` the picked tiles of each FoV, in order); the default is for two tensors.'''
        return list(zip(pred.split(counts), target.split(counts)))

    def state_dict(self) -> Dict[str, Any]:
        '''What a resumed run needs of this completion's own state (nothing by default).'''
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        '''Take `state_dict` back.'''
        return None

    def end_epoch(self, epoch: int, world: int) -> str:
        '''Called by every process after epoch `epoch` (from 0); returns a line to log ('': nothing to say).'''
        return ''


@dataclass
class FeatureTarget:
    '''`y` `[k, F]` the centred unit feature of each picked tile of the twin; `copy` `[k, F]` the overlap-weighted mean of the window's centred unit
    features (what copying the slide by the known overlap gives); `own` `[k, F]` the photo's own tile, centred. `copy` and `own` are only monitored.'''
    y: torch.Tensor
    copy: torch.Tensor
    own: torch.Tensor


@torch.no_grad()
def encode_upright(rgb: np.ndarray, retriever: Any) -> torch.Tensor:
    '''`[rows, cols, F]`: the main tile grid of an upright RGB image, cut and encoded as the retriever cuts and encodes a query at rotation 0.'''
    qf: QueryFeatures = encode_query(rgb, retriever.encoder, int(retriever.cfg.tile_size), False, rotations=(0,))      # overlap False: the main grid only
    return qf.features[0].main_feature_grid().detach().clone()


class TwinFeature(Completion):
    '''The feature of the twin's tile; see the module docstring (`CVCF`). `encode(rgb, retriever)` is what makes the twin's grid (a seam for tests).'''
    scan: str = 'q_scan_rgb'

    def __init__(self, ctx: CompletionContext, encode: Callable[[np.ndarray, Any], torch.Tensor] = encode_upright) -> None:
        self.dim: int = ctx.dim
        self.in_dim: int = ctx.in_dim
        self.encode: Callable[[np.ndarray, Any], torch.Tensor] = encode

    def head(self) -> nn.Module:
        return FeatureHead(self.dim, self.in_dim)

    def prepare(self, res: FovResult) -> None:
        rgb: np.ndarray = res.extra.pop('q_scan_rgb')                          # already turned upright; encoded and dropped (4.4 MB a photo)
        grid: torch.Tensor = self.encode(rgb, res.retriever)
        require_finite(grid, f'twin {res.slide} L{res.level} FoV {res.index}')
        res.extra['q_twin_grid'] = grid

    def targets(self, seen: CompletionInput, device: torch.device) -> FeatureTarget:
        a, b = seen.shape
        grids: List[torch.Tensor] = []
        for fov in seen.fovs:
            twin: torch.Tensor = fov.extra['q_twin_grid']
            if tuple(twin.shape[:2]) != (a, b):
                raise ValueError(f'{fov.slide} L{fov.level} FoV {fov.index}: the twin has {tuple(twin.shape[:2])} tiles and the query grid {(a, b)}')
            grids.append(twin.reshape(a * b, -1))
        twins: torch.Tensor = torch.stack(grids).to(device)                                            # [G, n, F]

        def unit(t: torch.Tensor) -> torch.Tensor:
            '''The tile features as `WinViT.embed_tiles` sees them before `P`: unit, centred.'''
            return F.normalize(t.float(), dim=-1) - seen.tile_mean

        y: torch.Tensor = unit(twins[seen.pick])
        own: torch.Tensor = unit(seen.query_raw[seen.pick])
        copy: torch.Tensor = torch.bmm(seen.overlap.to(y.dtype), unit(seen.window_raw))[seen.pick]    # rows add to 1: a weighted mean
        return FeatureTarget(y=y, copy=copy, own=own)

    def split(self, pred: torch.Tensor, target: FeatureTarget, counts: List[int]) -> List[Tuple[Any, Any]]:
        '''`pred` and each of the target's three tensors cut by `counts`.'''
        y: Tuple[torch.Tensor, ...] = target.y.split(counts)
        copy: Tuple[torch.Tensor, ...] = target.copy.split(counts)
        own: Tuple[torch.Tensor, ...] = target.own.split(counts)
        return [(p, FeatureTarget(y=y[j], copy=copy[j], own=own[j])) for j, p in enumerate(pred.split(counts))]


#: loss name -> the completion it is fed by
COMPLETIONS: Dict[str, Callable[[CompletionContext], Completion]] = {'recon_feat': TwinFeature}
