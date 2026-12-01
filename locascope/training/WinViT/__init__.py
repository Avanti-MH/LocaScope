'''Training WinViT (`core/networks/WinViTNet.py`), the window embedder with a small transformer inside a window
(`.claude/changespec/coae/spec_winvit.md`, Part 3).

    fit_init.py    the start of the network: the PCAs of `P` and `G` on the windows of slides; writes the untrained arms `+anc512`, `+anc1024`
    train.py       the training: the rank loss on the candidate windows of synthetic FoVs
    Negatives.py   the candidate windows of a FoV (strategies in a registry)       Geometry.py  where a photo is placed on its slide (placers in a registry)
    Losses.py      the losses (a registry), each on what the forward gave          Mechanisms.py  the code of a trained WinViT, and the retired names
'''
