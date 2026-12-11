# Third-party notices

This runtime includes or adapts source from the following projects. Their
licences remain applicable to the corresponding source files.

- Uni-Mol / Uni-Mol tools, copyright DP Technology, MIT License. The adapted
  inference source is under `src/sam_agent/specialists/property/unimol/`.
- Retro*, copyright Binghong Chen, Chengtao Li, Hanjun Dai and Le Song, MIT
  License. The adapted search source is under
  `src/sam_agent/specialists/synthesis/retro_star/`.
- RDChiral, copyright Connor Coley, MIT License. The adapted reaction source is
  under `src/sam_agent/specialists/synthesis/rdchiral/`.

The RetroStar building-block table, reaction-template table and pretrained model
files are not included in this repository or the companion Zenodo packages. The
original authors distribute them separately as `retro_data.zip`; users must obtain
that archive directly from the source linked in the README. The upstream README
does not provide a separate redistribution licence for those external files, so
this release does not relicense or redistribute them.

The runtime also depends on separately installed open-source Python packages,
including LangChain, PyTorch, RDKit, scikit-learn, NumPy, SciPy, pandas and
requests. Consult each installed package for its applicable terms. Model weights,
datasets and retrieval resources are distributed separately and retain the
licence and attribution information in their companion Zenodo packages.
