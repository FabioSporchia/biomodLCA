# Readme

\---

# biomodLCA

\---



This is a Python package designed to take the European Commission Joint Research Centre (JRC) biomass flows dataset, turn it into a life cycle inventory-like matrix, implement future scenarios based on forecast of supply and demand of biomass sources and biobased products to generate an updated future version of the matrix, and support the identification of the marginal mix for LCA studies of bio-based products.

This library is developed based on [**EU Biomass flows**](https://data.europa.eu/doi/10.2905/JRC.GEJXSR8) dataset.

## 📖 Background Knowledge

\---

### EU Biomass flows

[EU Biomass flows](https://data.europa.eu/doi/10.2905/JRC.GEJXSR8) is a dataset that stores harmonised data on biomass supply, uses and flows in the EU. This dataset mirrors the diagrams displayed in the interactive [EU Biomass Flows tool](https://datam.jrc.ec.europa.eu/datam/mashup/BIOMASS_FLOWS/) that represent the flows of biomass for each sector of the bioeconomy (agriculture, fisheries, forestry), from supply to uses including trade and food waste. The tool enables deeper analysis and comparison of the different countries and sectors across a defined time series. The EU Biomass Flows tool is based on the energy Sankey tool developed by Eurostat

### Sankey diagram

A Sankey diagram is a flow diagram that visually represents the movement of quantities of varius type (e.g., energy, money, and material) from one set of values to another. It uses directed arrows or bands where the width of each flow is proportional to its magnitude, facilitating the identification of the most significant flows and the losses or bottlenecks within a system. Nodes represent the stages or categories, and the flows connect them, moving from sources on one side to destinations on the other. 

The underlying data is therefore a table of sources, destinations and flow sizes (in a consistent unit), with optional details on each flow. The details can distinguish two flows of different types that link the same two nodes.

In the EU Biomass Flows data, each sector passes through a **hub** (*Biomass supply* in agriculture and fisheries, *Roundwood* in forestry): a node that collects what many sources supply and passes it on to many destinations, without saying which source supplies which destination.

### Life Cycle Inventory (LCI)

A life cycle inventory (LCI) matrix is a structured table that shows everything that goes into and comes out of a product throughout its life, from raw material extraction to disposal. In its technology matrix, each column represents a process and each row a product; the entries show how much of each product a process produces (positive) or uses (negative).

The matrix built by this library has the same sign convention, but it holds absolute flows (kt of dry matter) instead of amounts per unit of output: it is a **scaled technology matrix**. Its rows and columns are the same **nodes**: products and industries (as in the supply and use tables framework, where both appear as rows and as columns of a single matrix), final uses, and the supply entering the system.

* The **diagonal** of a node is its total output.
* An **off-diagonal** element is the flow from the row node to the column node, recorded negatively.
* The **row sum** of a node is its net output: what it produces and does not pass on to other nodes.
* The **column sum** of a node is its balance: zero for a node that only passes biomass on, the incoming supply for a primary node.

## ✨ Features

\---

This library allows four main operations:

### 1\. Conversion of the Sankey data into an LCI-like matrix

* **Extraction.** Selects the raw data of interest for each sector: year, geopolitical entity, Sankey level and unit.
* **Disaggregation.** Replaces each hub by direct flows from its sources to its destinations. The flows match the data's totals exactly and use only the links that a set of validity rules allows (e.g., cultivation residues cannot go to food). Which source supplies which destination is estimated with an allocation method:

|Method|What you give|What it does|
|-|-|-|
|`proportional` (default)|nothing|every source is split in the same proportions over the destinations it shares with the others|
|`prior`|relative weights|keeps the pattern of the weights as far as the totals allow|
|`coefficients`|use shares per source|starts from the shares and reports how far the totals moved them|
|`fixed`|known flows|freezes them and fits the rest|
|`priority`|an order of destinations|serves the destinations one after the other|
|`optimization`|bounds on shares|the allocation closest to the proportional one within the bounds|

The validity rules are written as dictionaries, and can optionally be kept in a rules table (`rules.csv`) or edited in an Excel grid.

* **Matrix construction.** Converts the disaggregated flows into the matrix, preserving the absolute values. The same allocation methods resolve the split of *Feed \& food products* between feed and food.
* **Checks.** An audit confirms that every source supplies, and every destination receives, what the raw data says.

### 2\. Mapping of the bioeconomy matrix

The nodes of the matrix are classified as:

* **Primary sources:** the nodes where biomass enters the bioeconomy (e.g., cultivation, forestry, fisheries, imports).
* **Final outputs:** the nodes where bio-based products leave the matrix as final products, or can be taken up by industries outside the bioeconomy, including waste treatment and exports.
* **Intermediates:** the nodes that are neither primary sources nor final outputs, and represent flows that require further processing in other nodes of the bioeconomy.

The classification is proposed automatically and can be adjusted. A set of rules safeguards specific relationships between nodes:

* **Row ratios** fix the proportions among the outputs of a node, e.g., co-production (cereal cultivation generating grain and straw) or fixed shares going to waste.
* **Column ratios** fix the proportions among the inputs of a node, e.g., a bill of materials.

The default rules can be adjusted, and helper functions list the candidate ratios and check that they act as intended.

### 3\. Assessment of demand competition

The library assesses how an increased demand for a bio-based product competes with the other products for the same limited pool of biomass:

* The matrix can be expanded with a new product, linked to the appropriate sources (primary or intermediate), with the rules updated accordingly.
* An optimization (linear programme) adjusts the matrix so that the target product reaches the requested output. Meeting the demand is a constraint: if the system cannot supply it, the scenario is reported as infeasible rather than partly met.
* Every node keeps its balance, the ratios hold, and primary supply stays fixed by default.
* The biomass needed is taken from the other final outputs: the products linked to the target lose the same share of their output (proportional deficit sharing). Cuts of intermediate and primary nodes, and biomass left unused, are penalized and avoided where possible.
* The affected products incur a **deficit**: the net loss that the new demand causes as an unintended consequence.
* The optimization can be adjusted: protected products that cannot lose output (e.g., food first), products exempt from the common share (special rows), the weights, and preferences that choose among equally good solutions (e.g., cereals first for bioenergy).

> \*\*NOTICE:\*\* The model can handle demands for several newly introduced products, for existing products, or for a mix of the two.

### 4\. Analysis of the results

* **Ranges:** for each result, the lowest and highest value among all equally optimal solutions, showing which results are determined and which depend on how the solver breaks ties.
* **Maximum demand:** the largest demand a product can reach.
* **Diagnosis:** which products should be exempt from the common share when its rules are over-constrained.
* **Ensembles:** the same scenario across allocation variants and any modelling choice, showing which results change and because of what.



## 👩‍💻 Getting Started

\---

### Requirements

* This library was developed using **Python 3.13.5** and requires Python 3.10 or later.

### Dependencies

You need the following packages:

* `pandas`
* `numpy`
* `pulp` (2.9 – 4.x). PuLP up to 3.x includes the CBC solver. PuLP 4.x includes no solver: install `highspy` as well.
* `scipy`
* `openpyxl` (for the optional Excel grid of the rules)

Optional:

* `gurobipy`: used only to write the infeasibility report of an infeasible scenario. Without it, everything else works; a message says so when the library is imported.
* `pytest`: to run the tests.

```bash
pip install pandas numpy pulp scipy openpyxl
pip install -r requirements.txt pytest
pytest tests/ -q        # should end with "21 passed"
```

### Prepare the directory

Unzip the zip folders and make sure the directory structure is the following:

```
your_project_folder/
│
├── __init__.py
├── raw_mapping.py
├── disaggregation.py
├── allocation.py
├── matrix_assembling.py
├── matrix_inspection.py
├── competition.py
├── ensemble.py
├── node_labels.py
├── lp_compat.py
├── README.md
├── reference_and_troubleshooting.md
├── CHANGELOG.md
├── requirements.txt
├── data/
│   ├── JRC_biomass_flows_snippet.csv
│   └── README_data_snippet.md
├── tests/
│   └── test_analytic.py
└── notebooks/
    ├── 1-Raw_to_disaggregated.ipynb
    ├── 2-Disaggregated_to_matrix.ipynb
    ├── 3-Demand_competition_examples.ipynb
    └── 4-Scenario_ensemble.ipynb
```

### Required files

#### External database file

The library uses the raw JRC dataset [EU Biomass flows](http://data.europa.eu/89h/34178536-7fd1-4d5e-b0d4-116be8e4b124) as its starting point (also viewable in the [EU Biomass Flows tool](https://datam.jrc.ec.europa.eu/datam/mashup/BIOMASS_FLOWS/)).

**Note:** the full raw dataset is not provided with the library and must be downloaded separately. Point the notebooks at the downloaded CSV file.

**Data snippet** The library includes a snippet of this dataset, `data/JRC_biomass_uses_and_flows_snippet.csv`: exactly the rows that the filters of notebook 1 extract, with the columns of the JRC export unchanged. The notebooks read this file by default, so every example can be reproduced exactly, whatever later releases of the dataset change. See `data/README.md` for its provenance.

**Other countries, years or a newer release.** Download the full dataset from the links above and change `file_path` in notebooks 1 and 4. The format is the same, so no other change is needed. The snippet contains only the rows of the examples: with other filters, use the full dataset.

### Notebooks

* [1-Raw_to_disaggregated.ipynb](notebooks/1-Raw_to_disaggregated.ipynb): extraction, validity rules (as dictionaries, optionally as a rules table and Excel grid), allocation method, disaggregation and audit; writes `Disaggregated_data.csv`
* [2-Disaggregated_to_matrix.ipynb](notebooks/2-Disaggregated_to_matrix.ipynb): matrix construction settings, renamings and checks; writes `bioeconomy_matrix.csv`
* [3-Demand_competition_examples.ipynb](notebooks/3-Demand_competition_examples.ipynb): classification, ratios and worked scenarios (bioenergy, food first, aquatic food, fibres, energy, solid wood, a new product), with ranges and preferences
* 4-Scenario_ensemble.ipynb:the whole workflow in one notebook, then one scenario run across allocation variants and modelling choices

|Notebook|Content|
|-|-|
|`1-Raw_to_disaggregated.ipynb`|extraction, validity rules (as dictionaries, optionally as a rules table and Excel grid), allocation method, disaggregation and audit; writes `Disaggregated_data.csv`|
|`2-Disaggregated_to_matrix.ipynb`|matrix construction settings, renamings and checks; writes `bioeconomy_matrix.csv`|
|`3-Demand_competition_examples.ipynb`|classification, ratios and worked scenarios (bioenergy, food first, aquatic food, fibres, energy, solid wood, a new product), with ranges and preferences|
|`4-Scenario_ensemble.ipynb`|the whole workflow in one notebook, then one scenario run across allocation variants and modelling choices|

Run notebooks 1 → 2 → 3 in order. Notebook 4 is self-contained.

### Units

All amounts are in kt of dry matter. The numerical tolerances of the library are set for this unit.

## 💬 Contacts

\---

If you encounter any issues or would like to contribute to the library, please contact:

* Fabio Sporchia (fabios@plan.aau.dk)
* Kíra Lancz (kiral@plan.aau.dk)
* Massimo Pizzol (massimo@plan.aau.dk)

### Documentation

* `CHANGELOG.md`: what changed from the previous version.
* The mathematical formulations of the disaggregation and of the optimization model, and the code reference in Simplified Technical English, are provided as separate documents.

## Funding

\---

This contribution is funded by the [LCA4BIO project](https://lca4bioproject.eu/) (Horizon Europe, grant number 101135371)\[^note].

## License

This project is licensed under the MIT License — see the LICENSE file for details.
This package depends on Gurobi (gurobipy), which requires a separate commercial or academic license.
See https://www.gurobi.com for details.

\---

\[^note]: Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency. Neither the European Union nor the granting authority can be held responsible for them



