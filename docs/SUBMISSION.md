# Journal submission pack

Ready-to-paste statements and a reviewer checklist for the Wahaj manuscript.

## Title

Wahaj: A Remote Sensing and Machine Learning Framework for Evaluating Urban Greening–Energy Trade-Offs in Desalination-Dependent Cities, with a Jeddah Case Study

## Author

Nelly F. Almaktoum, Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia. ORCID 0009-0007-9887-0280. Corresponding author: nalmaktoum0001@stu.kau.edu.sa

## Highlights

- Matched difference-in-differences on a 2014–2025 Landsat 8 panel finds −1.18 °C summer LST per greened 30 m pixel in Jeddah (n = 1,006).
- An XGBoost LST model scores R² 0.795 on held-out spatial blocks, yet overestimates post-greening temperature by +1.0 to +7.2 °C.
- Only 14 of 744 test cells fall inside the model's training feature space.
- A scenario gate blocks model-based planting advice that fails checks against measured effects.
- Measured cooling is converted to conditional irrigation and desalination-energy costs.

Some journals (e.g. Elsevier) limit each highlight to 85 characters; shorten these if required.

## Keywords

Urban greening; land surface temperature; remote sensing; machine learning; spatial cross-validation; matched difference-in-differences; desalination; water–energy nexus; Google Earth Engine; Jeddah

## Data availability statement

The derived Landsat 8 panel, all result tables and figures, and the checksum manifest are openly available on GitHub (https://github.com/nelmkt/Wahaj-Framework) and archived on Zenodo (https://doi.org/10.5281/zenodo.23168529; release v2.4.0: https://doi.org/10.5281/zenodo.25533046). Landsat 8 Collection 2 Level-2 data are courtesy of the U.S. Geological Survey and were accessed through Google Earth Engine; source datasets remain under their providers' terms (see `docs/DATA.md`).

## Code availability statement

All analysis code (Python 3.12 and Google Earth Engine export scripts) is available under the MIT License at https://github.com/nelmkt/Wahaj-Framework and archived at https://doi.org/10.5281/zenodo.25533046. `REPRODUCE.md` maps every reported number to its table, row and producing command.

## Competing interests

The author is the inventor on a patent application covering the Wahaj framework, filed with the Saudi Authority for Intellectual Property (No. 69166665). The author declares no other competing interests.

## Funding

This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.

## Author contributions (CRediT)

Nelly F. Almaktoum: Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Validation, Writing – original draft, Writing – review & editing.

## Acknowledgements

The author thanks her supervisor, Dr. Naif Rajkhan, Faculty of Computing and Information Technology, King Abdulaziz University, for his guidance and supervision of this work.

## Declaration of generative AI use

During the preparation of this work, the author used generative AI tools solely to polish phrasing and correct grammar. The study design, data analysis, code, results and interpretation are the author's own. After using these tools, the author reviewed and edited the text as needed and takes full responsibility for the content of the publication.

If the journal asks for the name of the tool, add it in the first sentence.

## Reviewer checklist

| Check | Where |
| --- | --- |
| Install and rerun the full pipeline | `README.md` "Run it yourself"; `docs/TECHNICAL_DETAILS.md#reproduction` |
| Run the test suite | `python -m pytest code/src -p no:cacheprovider` |
| Trace any reported number to its source | `REPRODUCE.md` |
| Trace the headline claims | `docs/HEADLINE_EVIDENCE.md` |
| Verify files by checksum | `MANIFEST_SHA256.txt`, `tables/SHA256SUMS.txt` |
| Methods, sensitivity analyses and limitations | `docs/TECHNICAL_DETAILS.md` |
| Prospective validation plan for the scenario gate | `docs/VALIDATION_PLAN.md` |
| Data sources and licences | `docs/DATA.md` |
| Revision history | `CHANGELOG.md`, `docs/REVISION_R1.md` |

## Notes for the cover letter

- The main contribution is methodological: strong held-out predictive skill did not translate into valid intervention predictions, and the framework makes that failure visible before any planting recommendation is issued.
- Water and energy figures are conditional on stated assumptions; no metered irrigation or electricity data were available.
- The full framework is demonstrated on Jeddah only; transfer to other cities requires local planting and irrigation records.
