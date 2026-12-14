# LSST time-series classification

Research notebook comparing frozen representations, supervised heads, full adaptation, LoRA and time-series baselines on UEA LSST. Run `notebook_final.ipynb` from the repository root so it can import `experiment_utils.py`.

## Corrected protocol

The official training split is stratified into 80% training and 20% validation with seed 0. Preprocessing interpolates and normalizes each series independently. PatchTST search uses validation labels only. Final evaluation uses the official test split after selecting settings; do not use the displayed test results to choose models or training budgets. The final PatchTST fit uses the training subset for a fixed 100 epochs. Other reported methods use that same training subset.

MANTIS LoRA now uses a differentiable per-channel torch forward, preserving gradients to adapter parameters. `MantisTrainer.transform` is suitable for frozen feature extraction, but disables gradients and must not be used inside adaptation training. The LoRA head starts fresh and infers its input width. Its checkpoint includes optimizer state. Fitted logistic regression is labeled linear probing, and fitted heads over frozen encoders are labeled accordingly.

Artifacts live under `runs/stratified-validation-v2/seed-0/`, isolated from historical experiments. Keep the protocol, data order, pretrained revisions, seed and settings fixed when resuming. Delete or change the run directory when changing them. Do not reuse old caches. Source outputs have been cleared: previous test-tuned scores and LoRA adaptation claims need fresh experiments. No corrected benchmark scores are claimed yet.

## Environment and execution

Use Python 3.12 and a CUDA PyTorch environment for practical full runs. CPU is selected when CUDA is absent but full training/search is expensive. The notebook contains optional model-specific installation cells and downloads model weights and LSST data. Start with a clean kernel and install only the backends you run. Downloading TS2Vec from Git requires internet access; pin that upstream revision in any published experiment.

`requirements-checks.txt` records the environment used for the CPU regression tests; it is not a validated full environment for MOMENT, TS2Vec, TensorFlow/aeon and every optional notebook backend. Those full dependency combinations and pretrained model revisions remain to be validated on the training machine. Run `python -m pytest -q` for split isolation, a real MANTIS LoRA optimizer step, and notebook protocol checks. Full dataset/GPU training has not been rerun.

Export fresh results after the final cell with `pd.DataFrame(all_results).to_csv(os.path.join(CHECKPOINT_DIR, 'results.csv'), index=False)` and record package versions, hardware, seed, checkpoint revisions and settings alongside them.
