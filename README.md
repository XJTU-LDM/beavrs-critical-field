# BEAVRS critical boron and three-dimensional fission shares

Companion software for *Critical-state supervision for neural prediction of three-dimensional fission shares under multiple control-bank configurations in BEAVRS*.

The final model H estimates critical boron by locating a zero of a fitted Gaussian process for reactivity. At that concentration, a neural network predicts the coefficients of 64 spatial modes. The resulting field gives the fraction of total core fissions in each assembly and axial interval of the low-power [BEAVRS benchmark](https://github.com/mit-crpg/BEAVRS).

## Run one prediction

Use Python 3.11–3.13 in a fresh environment. From the extracted repository, run

```sh
python -m pip install -r requirements.txt
python predict.py AB 68 127 --output ab08.npz
```

The two inputs give withdrawal steps in the order of the bank pair. The example sets A to 68 and B to 127. The predicted critical boron concentration is approximately 780.987818 ppm. The output path must be new. Omit the output option to print a summary.

| Pair | Other regulating banks | Shutdown banks |
| --- | --- | --- |
| CD | A and B fully withdrawn | Fully withdrawn |
| BC | A fully withdrawn, D fully inserted | Fully withdrawn |
| AB | C and D fully inserted | Fully withdrawn |

Withdrawal runs from 0 to 228 steps. The predictor checks for one candidate root with a negative local slope in the family search interval. Its outputs are surrogate estimates for numerical comparisons in this benchmark. Transport references provide the separate qualification used in the study.

```python
from predict import Predictor

model = Predictor()
p = model.predict("AB", 68, 127)
assert p.shares.shape == (193, 24)
assert abs(p.shares.sum() - 1.0) < 1e-10
print(p.cbc_ppm, p.shares.sum(axis=0))  # concentration and axial profile
```

The NPZ output provides the assembly centers in `assembly_xy_cm` and the 25 axial boundaries in `z_edges_cm`. Entries in `shares` are dimensionless fractions, ordered by assembly and then by height. Load the numeric arrays with `numpy.load(path, allow_pickle=False)`.

## Check the comparisons

Run `python check_results.py` using only the Python standard library. The four CSV files contain derived errors and paired differences for the development and follow-up comparisons. The script checks the published arithmetic from these records, including the six follow-up configurations (four candidates and two diagnostic cases). Development configurations informed model selection.

## Files and scope

* `predict.py`, `gp.npz` and `field.npz` contain the portable NumPy/SciPy implementation, fitted GP parameters, field basis, scaling and neural weights. Predictions were checked against the archived implementation on 19 development configurations. The paper's timing refers to the original implementation.
* [TRAINING.md](TRAINING.md) describes the optional PyTorch field training script, its input arrays and the original selection procedure. Repeating the fit requires the original transport fields and precomputed scalar inputs, which are outside this release.
* `SHA256SUMS` covers the distributed files. On Linux, run `sha256sum -c SHA256SUMS` in the repository directory.
