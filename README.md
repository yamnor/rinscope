# RINscope

RINscope is a Streamlit app for residue interaction network (RIN) analysis and visualization from PDB, mmCIF, and MD trajectory files.
It follows the residue/protein contact network view of structures, where residues are nodes and physicochemical contacts are edges [1-5].

## Features

- Detects H-bond, van der Waals, ionic, disulfide, pi, halogen, and metal interactions.
- Supports multi-model PDB/mmCIF and MD trajectories, including AMBER PRMTOP plus trajectory/restart files.
- Visualizes 2D RIN graphs and 3D structures.
- Exports CSV, JSON, GraphML, RING 4.0-like TSV, Cytoscape JSON, and SIF.

## Installation

Clone the repository:

```bash
git clone https://github.com/yamnor/rinscope.git
cd rinscope
```

Install dependencies with `uv`:

```bash
uv sync
```

If you do not have `uv` installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

See the official `uv` installation guide for other platforms: https://docs.astral.sh/uv/getting-started/installation/

## Usage

```bash
uv run streamlit run app.py
```

Then open the local URL printed by Streamlit, usually http://localhost:8501.

## Development

```bash
uv sync --extra test
uv run pytest -q
```

## References

1. Doncheva, N. T., Klein, K., Domingues, F. S., & Albrecht, M. (2011). Analyzing and visualizing residue networks of protein structures. *Trends in Biochemical Sciences*, 36(4), 179-182. https://doi.org/10.1016/j.tibs.2011.01.002
2. Martin, A. J. M., Vidotto, M., Boscariol, F., Di Domenico, T., Walsh, I., & Tosatto, S. C. E. (2011). RING: networking interacting residues, evolutionary information and energetics in protein structures. *Bioinformatics*, 27(14), 2003-2005. https://doi.org/10.1093/bioinformatics/btr191
3. Piovesan, D., Minervini, G., & Tosatto, S. C. E. (2016). The RING 2.0 web server for high quality residue interaction networks. *Nucleic Acids Research*, 44(W1), W367-W374. https://doi.org/10.1093/nar/gkw315
4. Clementel, D., Del Conte, A., Monzon, A. M., Camagni, G. F., Minervini, G., Piovesan, D., & Tosatto, S. C. E. (2022). RING 3.0: fast generation of probabilistic residue interaction networks from structural ensembles. *Nucleic Acids Research*, 50(W1), W651-W656. https://doi.org/10.1093/nar/gkac365
5. Di Paola, L., De Ruvo, M., Paci, P., Santoni, D., & Giuliani, A. (2013). Protein contact networks: an emerging paradigm in chemistry. *Chemical Reviews*, 113(3), 1598-1613. https://doi.org/10.1021/cr3002356
