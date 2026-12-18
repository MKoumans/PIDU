# Data

## Use cases

| | Use case 1 (simulated) | Use case 2 (SrTiO₃) |
| --- | --- | --- |
| Sample | Single layer (50 µm) | Bulk SrTiO₃ (60.6 µm reflectance, 27.5 µm transmission) |
| Channels | Transmittance, 1–2001 cm⁻¹ (2048 pts) | Reflectance 1–1025 cm⁻¹ (2048 pts) + complex transmission 1–91 cm⁻¹ (512 pts) |
| Oscillators | 0–4 Lorentz oscillators (`w0`, `wp`, `g`) | 2 oscillators + low-frequency soft mode |
| Training noise | None | White Gaussian + empirical noise from measured residuals |
| Experimental test set | — | 75 measured spectra (4–300 K, 4 K steps) |

## Downloading datasets

The paper datasets are hosted on Hugging Face ([`MKoumans/pidu-data`](https://huggingface.co/datasets/MKoumans/pidu-data)) and download directly into `data/datasets/usecase<N>/`:

```bash
python -m pidu.hub download --what data                       # simulated train/val/test sets
python -m pidu.hub download --what experimental --usecase 2   # SrTiO3 measurements & test set
```

Each use case uses 2¹⁴ training spectra and 2¹⁰ validation and test spectra:

| Use case | Train | Val | Test | Experimental |
| --- | --- | --- | --- | --- |
| 1 | `case1_train_n2_14_nwsn` | `case1_val_n2_10_nwsn` | `case1_test_n2_10_nwsn` | — |
| 2 | `case2_train_n2_14_wsn` | `case2_val_n2_10_wsn` | `case2_test_n2_10_wsn` | `case2_experimental` |

(`wsn` = with structured noise; `nwsn` = without structured noise.)

## Generating datasets

You can regenerate the simulated datasets (and build `case2_experimental` from the measurements) using the helper scripts:

```bash
bash paper/data.sh 1
bash paper/data.sh 2
```

Or run the generators directly:

```bash
PIDU_USECASE=1 python -m pidu.data.simulation --n_train 14 --n_val 10 --n_test 10
PIDU_USECASE=2 python -m pidu.data.simulation --n_train 14 --n_val 10 --n_test 10
PIDU_USECASE=2 python -m pidu.data.importer   # builds case2_experimental (requires GPU + STO measurements)
```

Parameter sampling is seeded, so regenerated sets match the released datasets in distribution.

### Using datasets in Python

```python
from pidu.data.simulation import init_usecase, create_dataset, load_sim_ds

# Load an existing dataset
ds = load_sim_ds('usecase1/case1_test_n2_10_nwsn')

# Or simulate a new one (saved under data/datasets/usecase1/my_set.npz)
p_gen, sys_pars = init_usecase(usecase=1, device='cpu')
ds = create_dataset(usecase=1, setname='my_set', n_samples=256,
                    system_params=sys_pars, p_gen_params=p_gen, verbose=False, export=False)
wn, x_sys, x_osc, y, idx = ds[0]
```

## Experimental SrTiO₃ data

Running `python -m pidu.hub download --what experimental --usecase 2` places the 75 measured SrTiO₃ spectra, expert RefFIT reference fits, and empirical fit residuals in `data/experimental_data/STO/`. The residuals are used to add realistic structured noise during use case 2 simulation. See the [Hugging Face dataset card](https://huggingface.co/datasets/MKoumans/pidu-data) for the file breakdown.
