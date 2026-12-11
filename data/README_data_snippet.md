# Data snippet

`JRC_biomass_uses_and_flows_snippet.csv` is a snippet of the JRC dataset
[EU Biomass flows](http://data.europa.eu/89h/34178536-7fd1-4d5e-b0d4-116be8e4b124): exactly the rows that the
filters of notebook 1 extract. It is included so that every example of the library can be reproduced exactly,
whatever later updates of the dataset change.

| Property | Value |
| :--- | :--- |
| Source | European Commission, Joint Research Centre (JRC): EU Biomass flows ([dataset](http://data.europa.eu/89h/34178536-7fd1-4d5e-b0d4-116be8e4b124), [interactive tool](https://datam.jrc.ec.europa.eu/datam/mashup/BIOMASS_FLOWS/)) |
| Downloaded | *YYYY-MM-DD* (to be filled in) |
| Dataset version | *as shown on the dataset page at download* (to be filled in) |
| Selection | the filters of notebook 1: EU27, Sankey level L3, unit KT_DRY_NET; agriculture and fisheries 2023, forestry 2021 |
| Unit | KT_DRY_NET (kt of dry matter) |
| Rows × columns | *to be filled in* × 17 |
| Columns | exactly those of the JRC export, unchanged |
| SHA-256 | *to be filled in* |

The rows are those of the export, without any modification.

**Check that your copy is identical:**

```bash
sha256sum JRC_biomass_flows_snippet.csv                 # Linux
shasum -a 256 JRC_biomass_flows_snippet.csv             # macOS
certutil -hashfile JRC_biomass_flows_snippet.csv SHA256 # Windows
```

**Other countries, years or a newer release:** the snippet holds only the rows of the examples. Download the full
dataset from the links above and change `file_path` in notebooks 1 and 4. The file has the same format, so no
other change is needed.

**Reuse:** the data remain the property of the European Commission. Cite the source above when you use them. Check
the reuse conditions on the dataset page.
