# Maximal Degree Growth for a Second Mod-Eight Congruence Family of Skew Pentagram Maps

Symbolic SymPy certificates and supporting algebraic-stability verification scripts accompanying the manuscript:

> **Maximal Degree Growth for a Second Mod-Eight Congruence Family of Skew Pentagram Maps**  
> Xuhao Yang  
> College of Physics, Sichuan University, Chengdu, China  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788) · Email: `noahmeanspeace@gmail.com`

## Repository Structure

- `Pentagram_Octagons/verify.py` — Primary standalone SymPy certificate verifier (`verification.txt` records reference output).
- `2026-11-11_ban/work/` & `2026-11-26_ch/work/` — Supporting iterate-degree and line-probe scripts.
- `Agent交接包/` — Supporting derivation and symbolic cross-check scripts (`fact_graph.json`, `skew_pentagram_harness.py`).

## Setup & Verification

```bash
python -m pip install -r requirements.txt
python Pentagram_Octagons/verify.py
```

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{yang2026skewpentagrammod8,
  title   = {Maximal Degree Growth for a Second Mod-Eight Congruence Family of Skew Pentagram Maps},
  author  = {Yang, Xuhao},
  journal = {Advances in Mathematics},
  year    = {2026}
}
```
