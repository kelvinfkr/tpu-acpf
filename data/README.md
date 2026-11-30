# Network inputs

`texas_grid_ac.json.gz` is the PowerModels-format electrical case bundled with ITCPG.jl. Decompressed SHA-256: `46d243f7b2e8b0ba8a54da650f39854ca2f73a4d76ed6f492db0f8ce4ddce3b7`. The source has 2,000 synthetic buses, 3,206 branch records and a 100 MVA base. Ninety buses have type 4 and are removed before the base operating case is solved. The suite filters out offline equipment and preserves the remaining external IDs.

The ACTIVSg2000 case is a synthetic model published by Texas A&M. Network locations and equipment do not identify actual grid assets. [Texas A&M case page](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000/) · [Stürmer et al.](https://doi.org/10.1038/s41560-023-01434-1) · [ITCPG.jl release](https://doi.org/10.5281/zenodo.10077864)

The 14-, 30- and 118-bus cases are loaded from the corresponding `case14`, `case30` and `case118` functions in PYPOWER 5.1.19. The loader converts their MATPOWER-format physical-unit inputs to per unit and radians. [PYPOWER](https://github.com/rwl/PYPOWER)


The speed suite also reads four checksum-pinned inputs from MATPOWER 8.1. The PEGASE cases were published by Josz, Fliscounakis, Maeght and Panciatici. They have 9,241 and 13,659 buses and retain the published line impedances, transformer taps and phase shifts. The ACTIVSg10k case is the 10,000-bus synthetic Western US system by Birchfield and colleagues. ACTIVSg25k has 25,000 buses and covers the northeastern and mid-Atlantic US footprint. The benchmark fetches the original case files, preserves the source notices and checks their SHA-256 before conversion. [MATPOWER 8.1 case files](https://github.com/MATPOWER/matpower/tree/8.1/data) · [PEGASE dataset description](https://arxiv.org/abs/1603.01533) · [Texas A&M ACTIVSg10k](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg10k/) · [Texas A&M ACTIVSg25k](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg25k/)
