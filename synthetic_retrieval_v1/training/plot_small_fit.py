"""Render saved training-fit curves using Matplotlib; never load a model."""
import argparse
import csv
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        parser.exit(1,'Plotting requires Matplotlib in the plotting environment; fitting itself does not.\n')
    rows=list(csv.DictReader((args.run_dir/'curves.csv').open()))
    if not rows:parser.exit(1,'No curve rows found.\n')
    outputs=[args.run_dir/'training_curves.png',args.run_dir/'training_curves.pdf']
    if any(path.exists() for path in outputs):parser.exit(1,'Curve output already exists.\n')
    epochs=[int(row['epoch']) for row in rows]
    figure,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    axes[0].plot(epochs,[float(row['full_bank_loss']) for row in rows],label='Full repository bank')
    axes[0].plot(epochs,[float(row['training_mask_loss']) for row in rows],label='Training mask',linestyle='--')
    axes[0].set(ylabel='Fixed-weight InfoNCE loss',xlabel='Epoch')
    axes[1].plot(epochs,[float(row['full_hit_at_1']) for row in rows],label='Full repository bank')
    axes[1].plot(epochs,[float(row['masked_hit_at_1']) for row in rows],label='Training mask',linestyle='--')
    axes[1].set(ylabel='Exact Hit@1',xlabel='Epoch',ylim=(-.02,1.02))
    for axis in axes:axis.grid(alpha=.25);axis.legend()
    figure.suptitle('20 verified training pairs — linear projection fit (not generalization)')
    for path in outputs:figure.savefig(path,dpi=180)
    plt.close(figure)
    print('Saved '+', '.join(str(path) for path in outputs))


if __name__=='__main__':main()
