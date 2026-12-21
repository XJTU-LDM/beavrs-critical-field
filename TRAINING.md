# Training the field predictor

`train_field.py` implements the final rank-64 L1 field model for seed 531.
The script fits the spatial basis and network from an archive that you supply.
For ordinary predictions, use the released weights with `predict.py`.

The archive requires transport fields and precomputed scalar estimates. The
repository includes the parameters for inference and selected result summaries.
It omits the original training fields, per-row training inputs from A2 and
the scalar model fitting workflow. Repeating the historical fit requires
the original arrays in the original order.

## Run

Use Python with NumPy, SciPy and PyTorch. The packaging checks used NumPy
2.4.4, SciPy 1.17.1 and PyTorch 2.6.0. The following examples assume an
archive named `fields.npz` and an output directory that does not yet exist.

```sh
python train_field.py fields.npz --check-only
python train_field.py fields.npz --output run531 --device cuda
```

The default device is CPU. For a GPU run, select a CUDA-capable PyTorch
installation and a single available device. The structural check reads the
arrays, verifies the bank constraints and checks the partition. It leaves the
POD rank check to the fitting step. Numerical qualification of the reference
fields must take place before assembling the archive.

## Input contract

Supply 12 numeric arrays in one NPZ file. For each group in the table, use
its prefix and the suffixes `_x`, `_b` and `_field`, for example `anchor_x`,
`anchor_b` and `anchor_field`. Use the same row order across each triple.
The reader converts real numeric arrays to float64 and disables pickle.

| Prefix | Rows in study | Input concentration in ppm | Target | Use |
| --- | ---: | --- | --- | --- |
| `fit` | 1,702 | Prescribed | Field at prescribed concentration | POD and minibatch training |
| `anchor` | 43 | Frozen A2 estimate | Reference field at criticality | Additional supervision |
| `internal` | 54 | Prescribed | Field at prescribed concentration | Checkpoint selection |
| `development` | 19 | Frozen A2 estimate | Reference field at criticality | Checkpoint selection |

For a group with `n` rows, the shapes and units are as follows.

* `_x` has shape `(n, 12)`. The first nine entries per row are bank insertion
  fractions `1 - withdrawal_steps / 228` in the order A, B, C, D, SA, SB, SC,
  SD, SE. Withdrawal is measured in integer steps from 0 through 228. The last
  three entries are the one-hot family flags in the order CD, BC, AB.
  Shutdown banks are fully withdrawn. CD has A and B fully withdrawn. BC has
  A fully withdrawn and D fully inserted. AB has C and D fully inserted.
* `_b` has shape `(n,)` and stores concentrations in ppm. Provide unscaled
  inputs. The network subtracts 902, 810 or 750 ppm according to the family
  and divides by 100. Each training anchor and each development row uses the
  estimate from the frozen A2 branch for seed 531. The common GP estimate
  used by model H at evaluation serves a different purpose.
* `_field` has shape `(n, 4632)`. Each target contains the fraction of total
  core fissions in each of 193 assembly regions and 24 axial intervals.
  Flatten the assembly-by-height matrix in row-major order, with height
  varying fastest. Preserve the scoring order and include the top interval.
  Shares must be nonnegative and sum to one per field within an absolute
  tolerance of `1e-10`. For critical targets, use the qualified numerical
  reference at the same bank positions. The estimated input concentration
  and the reference concentration can differ.

Partition by the full nine-bank configuration before selecting concentrations.
Each anchor must correspond to a fitting configuration. The study used 559
fitting configurations and 18 disjoint internal configurations. Development
configurations are separate from both. Anchor and development configurations
each have one critical target. Development results inform checkpoint selection.
Keep all follow-up, calibration and confirmation cases outside this archive.

## Training and outputs

1. Center the fitting fields and use a thin SVD. At least 65 rows and
   numerical rank 64 are required. Standardize the coefficients using the
   training population statistics. Reconstruct the field, clip negative
   values and normalize over all regions.
2. Use a 13–128–128–128–64 network with SiLU hidden units. The original
   initialization used the CPU default float32 linear layers with seed
   1,000,531 and then converted to float64. The minibatch generator uses
   seed 2,000,531.
3. Draw 64 fitting rows without replacement within each minibatch. For
   steps 1 through 1,000 the loss is ten times the minibatch mean of
   the squared relative field error divided by 0.05 squared. Starting at
   step 1,001, add the mean of the same scaled loss over all anchors.
4. Use AdamW with weight decay 1e-6, gradient norm clipping at 10 and
   cosine learning rate decay from 0.001 to 0.0001 over 40,000 updates.
   Evaluate after step 1 and every 250 updates. Minimize the mean scaled
   loss on development rows plus 0.25 times its mean on internal rows.
   Stop after 8,000 updates without improvement or at 40,000 updates.
   The standalone script stops on nonfinite losses, gradients or scores.

The selected network and fixed POD arrays are written to `field.npz` in
the output directory. This file has the same numeric keys and shapes as
`field.npz`. The log `history.csv` records the objective at the
training update, the subsequent selection score, mean relative errors in
percent and the best step so far. The historical run selected step 39,750.
Recomputed modes and optimization trajectories can vary with the SVD
implementation, minibatch order, device and software environment.
