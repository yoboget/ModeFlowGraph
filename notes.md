# Notes

## Corrector sampling
- Small corrector (eta~0.05, lambda=0) is quite systematically the best config.
- The new path called sparse seems to yield the best results (c=4 is a good setting).
- The sufficient statistics input produces slightly better results.
- Extra feature with dirichlet seems to help in qm9. To be confirmed on zinc. 

## TODO

1. SDM is missing from the experiments.
7. **Variability on molecules.** The QM9 and ZINC tables have no standard deviations and don't say how many sampling runs were used. The DNA tables do.
8. **Molecular coverage:**
   - the vector field vs. quantile map comparison and the timing only cover QM9, not ZINC;
   - uniqueness and novelty, which are standard on these benchmarks, are not reported.

9. **An algorithm box for the generalized sampler.** One step would be: sample the weights (λ), transport with the quantile map, then apply the corrector (η). It helps reproducibility more than any paragraph.


## Conclusion

The gains actually come from two places:
the quantile map's stability and speed;
the η corrector, used at a setting that is not the exact deterministic sampler.

## Distillation:

- States: each training graph gets either one of the teacher's 16 stored states or, half the time (--synthetic 0.5), a synthetic state. A synthetic state is x₀ transported along the conditional quantile path towards x₁ at a random t. To build it in one call I added an optional target step to the quantile maps in utils/noising.py. A direct jump matches step-by-step composition to 1e-15, on the cosine and sparse schedules.
- Loss: cross-entropy towards the teacher's x₁, over nodes and edges. --data_weight adds the usual denoising loss on real data (default 0).
- Selection: --invalid drop (default), keep or correct, and --drop_duplicates (off by default). NaN graphs are always left out.
- Evaluation, before training and every epoch:
  - Sampling with 1, 2, 4 and 8 quantile-map steps, logged as sampling_ema_nfe<K>/. For this I added a log_suffix argument to the sampling metrics.
  - On 1,000 held-out pairs: the loss on teacher and synthetic states, and the share of graphs predicted exactly. exact_x0 is the one-step map from x₀; it is the number to watch.
- Checkpoints: best_run_fcd_nfe<K>_ema.pt for each K, best_run_fcd_ema.pt for --select_nfe (default 4), and last.pt. They carry