'''Training WinViT (`core/networks/WinViTNet.py`), the window embedder with a small transformer inside a window
(`.claude/changespec/coae/spec_winvit.md`, Part 3).

    fit_init.py    the start of the network: the PCAs of `P` and `G` on the windows of slides; writes the untrained arms `+anc512`, `+anc1024`
    train.py       the training: the rank loss and the distillation on the candidate windows of synthetic FoVs, and, for the masked cross-view
                   reconstruction, a decoder that reads the window of the slide (`Aux.py`)
    Negatives.py   the candidate windows of a FoV (strategies in a registry)       Masks.py     the masks of the reconstruction (registry)
    Losses.py      the losses (a registry), each on what the forward gave          Geometry.py  where a photo stands on its slide, and the scan's own pixels there
    Aux.py         the parts that are only there while training
    Completions.py what the decoder's token of a masked tile must rebuild (strategies in a registry)
'''
