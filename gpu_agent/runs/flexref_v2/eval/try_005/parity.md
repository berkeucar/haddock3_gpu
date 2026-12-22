# parity: PASS

- stage: flexref
- n_pairs: 2
- development_input: {'job': '9986809', 'number': 5, 'revision': 'flexref_v2', 'source_tree': '6cb2f199e046f86b652839c7090b87bbcf547f0f', 'worker': 'f2ad15a9767c8f1772e8c58147c1c57edcf400ade65814f1b5297c1a6b094dd9', 'device': '2', 'receipt': 'ce9aaca2c9b5d8b755336ade178269c5ded8b5a1bdb2522b55e1f7135e3cbcff', 'sha256': '5908b7501d9c5033b9343d28a761278433e0026e7a875a567b3b7f146c36329f'}

| term | n | frac_within_tol | pearson_r | median_abs_err | pass_ |
|---|---|---|---|---|---|
| bonds | 240 | 1 | 1 | 0.00024 | True |
| angles | 240 | 1 | 1 | 0.002504 | True |
| improper | 240 | 1 | 1 | 0.002506 | True |
| dihe | 240 | 1 | 1 | 0.002292 | True |
| vdw | 240 | 1 | 1 | 2.528e-05 | True |
| elec | 240 | 1 | 1 | 4.163e-05 | True |
| air | 240 | 1 | 1 | 3.01e-05 | True |
| desolv | 240 | 1 | 1 | 0.0001162 | True |
| bsa | 240 | 1 | 1 | 0.004534 | True |
| score | 240 | 1 | 1 | 0.0001883 | True |
