"""Multilabel MLP. Select architecture and epoch on validation only."""

from train_comparison import *
import torch
from torch import nn
from copy import deepcopy

torch.set_num_threads(2)
xt, xv, xq, yt, yv = [torch.Tensor(a) for a in (X, V, T, Y, y[va])]
loss = nn.BCEWithLogitsLoss()
best = -1
trials = []
for width, drop in [(32, 0.1), (96, 0.25)]:
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(X.shape[1], width),
        nn.ReLU(),
        nn.Dropout(drop),
        nn.Linear(width, 24),
        nn.ReLU(),
        nn.Linear(24, 5),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    start = perf_counter()
    for epoch in range(25):
        model.train()
        for ids in torch.randperm(len(X)).split(256):
            optimizer.zero_grad()
            loss(model(xt[ids]), yt[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            a, b = model(xt), model(xv)
            val = b.sigmoid().numpy()
            auc = roc_auc_score(y[va], val)
            history.append([float(loss(a, yt)), float(loss(b, yv)), auc])
            if auc > best:
                best = auc
                winner = deepcopy(model)
                choice = dict(width=width, dropout=drop, epoch=epoch + 1)
                result = dict(
                    val=val,
                    train=roc_auc_score(Y, a.sigmoid().numpy()),
                    seconds=perf_counter() - start,
                    params=json.dumps(choice),
                )
    trials.append(
        dict(params=dict(width=width, dropout=drop), auc=max(h[2] for h in history))
    )
    if choice["width"] == width:
        curves = history
with torch.inference_mode():
    start = perf_counter()
    test = winner(xq).sigmoid().numpy()
    infer = perf_counter() - start
torch.save(winner.state_dict(), CACHE / "MLP.pth")
np.savez(CACHE / "MLP.npz", test=test, infer=infer, trials=json.dumps(trials), **result)
(OUT / "history.json").write_text(json.dumps(curves))
print(choice, best)
