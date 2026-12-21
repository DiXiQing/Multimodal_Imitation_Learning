"""Quick evaluation for 1206Yang: same data, split, features and models as
Train_Yang_Three_Models_LinearFit5_CV5.py, but only selected folds, fewer epochs,
no final all-600 fit and no per-trial plots. For a rough look only; report the full CV."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Train_Yang_Three_Models_LinearFit5_CV5 as base  # noqa: E402
import torch  # noqa: E402

# ===== Settings: edit here, then run directly in the IDE =====
FOLDS = [1]                 # which of the 5 folds to run, e.g. [1] or [1, 2, 3]
EPOCHS = 200
MC_SAMPLES = 32
WITHOUT_VELOCITY = False
REDUCED_CAPACITY_CONTROL = False
DEVICE = 'auto'             # 'auto' / 'cpu' / 'cuda'
# =============================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=int, nargs='+', default=FOLDS, help='Which of the 5 folds to run (1-5)')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--mc-samples', type=int, default=MC_SAMPLES)
    parser.add_argument('--without-velocity', action='store_true', default=WITHOUT_VELOCITY)
    parser.add_argument('--reduced-capacity-control', action='store_true', default=REDUCED_CAPACITY_CONTROL)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default=DEVICE)
    parser.add_argument('--data-root', type=Path, default=base.ROOT)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    if any(k not in range(1, 6) for k in args.folds):
        parser.error('folds must be in 1..5')
    if args.epochs < 1 or args.mc_samples < 1:
        parser.error('epochs and mc-samples must be positive')
    base.ROOT = args.data_root.resolve()
    base.MC_SAMPLES = args.mc_samples
    args.mlp_width = 16 if args.reduced_capacity_control else 32
    args.spline_lambda = 1e-2 if args.reduced_capacity_control else 1e-4
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(4, torch.get_num_threads()))

    start = time.time()
    folds = base.partition()
    print(f'Loaded data in {time.time()-start:.1f} s', flush=True)

    mode = base.VELOCITY_METHOD + ('_MatchedBaseline' if args.without_velocity else '_CurrentV')
    if args.reduced_capacity_control:
        mode += '_MLP16_Spline1e-2'
    fold_tag = ''.join(map(str, sorted(set(args.folds))))
    out = args.output_dir or base.ROOT/'Result'/f'Quick_Yang_{mode}_F{fold_tag}_E{args.epochs}_{datetime.now():%Y%m%d_%H%M%S}'
    out.mkdir(parents=True, exist_ok=False)

    metrics = []
    for number in sorted(set(args.folds)):
        train, test = folds[number-1]
        base.configure_velocity(train, test, args)
        print(f'Fold {number}: {len(train)} train / {len(test)} test, {args.epochs} epochs', flush=True)
        t0 = time.time()
        current = base.run_fold(train, test, args, out/f'fold_{number:02d}', number)
        print(f'Fold {number} done in {time.time()-t0:.0f} s', flush=True)
        metrics.extend(current)

    summary = base.summarize(metrics)
    base.write_csv(out/'test_per_trial_metrics.csv', metrics)
    base.write_csv(out/'test_mean_sd.csv', summary)
    base.plot_summary(out, summary)

    print(f'\nQuick result (folds {fold_tag}, {args.epochs} epochs, MC {args.mc_samples}) — mean ± SD over test trials')
    print(f"{'size':>5} {'model':<10} {'MAE mm':>14} {'RMSE mm':>14} {'R2':>14}")
    for size in [*base.SIZES, 'all']:
        for model in ('Function', 'MLP 5f', 'LSTM Full'):
            cells = []
            for metric in ('mae_mm', 'rmse_mm', 'r2'):
                r = next(r for r in summary if r['size_cm'] == size and r['model'] == model and r['metric'] == metric)
                cells.append('-' if r['mean'] is None else f"{r['mean']:.3f} ± {(r['sd'] or 0):.3f}")
            print(f"{str(size):>5} {model:<10} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14}")
    print(f'\nTotal {time.time()-start:.0f} s. Saved {out}')


if __name__ == '__main__':
    main()
