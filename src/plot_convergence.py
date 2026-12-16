from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT/'results/eurosat_all_results.csv')
for c in ['lr','epoch','train_loss','val_acc','batch_size']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
keys = ['model','coreset','optimizer','batch_size','lr']
df = df.dropna(subset=keys+['epoch','train_loss','val_acc'])
df = df[df.optimizer.isin(['AMH','adamw','sgd_momentum'])]
for model in ['resnet18','efficientnet_b0']:
    data = df[df.model.eq(model)]
    scores = data.groupby(keys, as_index=False).val_acc.max()
    best = scores.sort_values(['val_acc','lr'], ascending=[False,True]).drop_duplicates(['model','coreset','optimizer'])
    selected = data.merge(best[keys], on=keys)
    fig, axes = plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax, fraction in zip(axes,['100%','25%','5%']):
        for opt, run in selected[selected.coreset.eq(fraction)].groupby('optimizer'):
            run = run.drop_duplicates().sort_values('epoch')
            if run.epoch.duplicated().any():
                raise ValueError(f'Ambiguous duplicate epochs: {model}, {fraction}, {opt}')
            ax.plot(run.epoch,run.train_loss,label=opt)
        ax.set(title=f'Coreset {fraction}',xlabel='Epoch',ylabel='Training loss')
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ROOT/f'figures/eurosat_{model}_selected.png',dpi=200); plt.close(fig)
