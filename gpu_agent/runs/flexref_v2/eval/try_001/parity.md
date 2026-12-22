# parity: PASS

- stage: flexref
- n_pairs: 2
- development_input: {'job': '9986620', 'number': 1, 'revision': 'flexref_v2', 'source_tree': '1c8f883815d5bc8e1788a127e5ae70d5c25a508d', 'worker': 'f2ad15a9767c8f1772e8c58147c1c57edcf400ade65814f1b5297c1a6b094dd9', 'device': '1', 'receipt': '7b10468bced6ebc73427286f6a9da059687b94322bffd518274eed0019b0b2db', 'sha256': 'c5b0d5e9a7dc8df15bdd1093e7d3dd6c3c8614ca7651fba1ef5a5db59bf82056'}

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
