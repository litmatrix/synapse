# Entity extraction precision spot check

Date: 2026-12-19
Source: PubTator3 BioC JSON annotations imported by Stage 2
Scope: `GENE`, `CHEMICAL`, `DISEASE`, `PATHWAY` (default allowed types)

## Method

- **Automated grounding:** every distinct surface form must appear
  case-insensitively in the paper's title/abstract (or BioC passage text for
  fixtures). This is enforced for the fixture corpus by
  `tests/core/test_extraction.py::test_fixture_surface_forms_are_grounded_in_passages`.
  On the 100-paper pre-1986 fish-oil probe used for planning, **1,991 / 1,991**
  allowed-type annotation texts were substrings of the title/abstract.
- **Manual stratified sample:** 32 `(paper, entity)` rows from six papers
  (two fixture papers and four pre-1986 fish-oil probe papers), covering
  `GENE`, `CHEMICAL`, and `DISEASE`. Each row was checked against the abstract
  context and assigned a verdict:
  - `correct`: surface text and assigned canonical entity agree in context;
  - `acceptable-broad`: canonical entity is broader or more umbrella-like than
    the surface phrase, but not misleading in context;
  - `incorrect`: mapping disagrees with context or conflates semantic types.
- **Identifier coverage (100-paper probe):** 1,688 / 1,991 allowed-type
  annotations had a usable canonical identifier (`MESH:…` 1,651; numeric gene
  IDs normalized to `NCBIGene:…` 37). The remaining 303 were skipped: 286
  chemical annotations with identifier `-`, 17 disease annotations with no
  identifier.

## Manual sample

| PMID | Surface text | Assigned CURIE | Canonical name | Type | Verdict | Note |
|---|---|---|---|---|---|---|
| 10092065 | Pig-a | NCBIGene:18700 | Piga | GENE | correct | mouse NCBI Gene ID; species-specific |
| 10092065 | GPI / glycosylphosphatidylinositol | MESH:D017261 | Glycosylphosphatidylinositols | CHEMICAL | correct | two surface forms resolve to one ID |
| 10092065 | glycosylphosphatidylinositol-anchor-deficient | MESH:C537277 | Glycosylphosphatidylinositol deficiency | DISEASE | acceptable-broad | descriptive phrase mapped to deficiency concept |
| 10092065 | Developmental abnormalities | MESH:D006130 | Growth Disorders | DISEASE | acceptable-broad | umbrella mapping |
| 10092065 | cleft palate | MESH:D002972 | Cleft Palate | DISEASE | correct | |
| 11080015 | fish oil | MESH:D005395 | Fish Oils | CHEMICAL | correct | canonical name also resolves as synonym |
| 11080015 | Raynaud's disease | MESH:D011928 | Raynaud Disease | DISEASE | correct | |
| 2861854 | eicosapentaenoic acid | MESH:D015118 | Eicosapentaenoic Acid | CHEMICAL | correct | |
| 2861854 | (n--3) fatty acids / (n--3) fatty-acid | MESH:D015525 | Fatty Acids Omega-3 | CHEMICAL | correct | odd abstract typography retained as aliases |
| 2861854 | fatty acid / fatty acids / saturated fatty acids | MESH:D005227 | Fatty Acids | CHEMICAL | acceptable-broad | generic class includes saturated subset |
| 2861854 | ADP | MESH:D000244 | Adenosine Diphosphate | CHEMICAL | correct | |
| 2861854 | cholesterol | MESH:D002784 | Cholesterol | CHEMICAL | correct | |
| 2861854 | PS | MESH:D010758 | Phosphorus | CHEMICAL | **incorrect** | in context "platelet PE and PS" means phosphatidylserine |
| 2982533 | fish oil | MESH:D005395 | Fish Oils | CHEMICAL | correct | |
| 2982533 | EPA / eicosapentaenoic acid | MESH:D015118 | Eicosapentaenoic Acid | CHEMICAL | correct | two forms resolve to one ID |
| 2982533 | PC / phosphatidylcholine | MESH:D010713 | Phosphatidylcholines | CHEMICAL | correct | |
| 2982533 | PE / phosphatidylethanolamine | MESH:C483858 | phosphatidylethanolamine | CHEMICAL | correct | |
| 2982533 | thromboxane | MESH:D013931 | Thromboxanes | CHEMICAL | correct | |
| 2982533 | A23187 | MESH:D000001 | Calcimycin | CHEMICAL | correct | |
| 2982533 | PS | MESH:D010718 | Phosphatidylserines | CHEMICAL | correct | same surface as PMID 2861854 maps differently in context |
| 3895595 | MaxEpa | MESH:C045153 | Maxepa | CHEMICAL | correct | |
| 3895595 | platelet aggregation | MESH:D001791 | Blood Platelet Disorders | DISEASE | **incorrect** | physiological process mapped to a disorder category |
| 3895595 | bleeding | MESH:D006470 | Hemorrhage | DISEASE | acceptable-broad | from "bleeding time" |
| 3895595 | skin bleeding | MESH:D012871 | Skin Diseases | DISEASE | acceptable-broad | from "skin bleeding time" |
| 3895595 | TIA's / transient ischemic attacks | MESH:D002546 | Ischemic Attack Transient | DISEASE | correct | |
| 3895595 | stroke | MESH:D020521 | Stroke | DISEASE | correct | |
| 3895595 | Aspirin | MESH:D001241 | Aspirin | CHEMICAL | correct | |
| 4015748 | maxEPA | MESH:C045153 | Maxepa | CHEMICAL | correct | case variant resolves to same ID |
| 4015748 | PC / phosphatidyl choline | MESH:D010713 | Phosphatidylcholines | CHEMICAL | correct | |
| 4015748 | PS / phosphatidyl serine | MESH:D010718 | Phosphatidylserines | CHEMICAL | correct | |
| 4015748 | omega-3 fatty acids | MESH:D015525 | Fatty Acids Omega-3 | CHEMICAL | correct | |
| 4015748 | vascular disease | MESH:D014652 | Vascular Diseases | DISEASE | correct | |

## Summary

| Metric | Result |
|---|---:|
| Manual sample rows | 32 |
| Correct | 25 (78.1%) |
| Acceptable-broad | 5 (15.6%) |
| Incorrect | 2 (6.3%) |
| Precision (correct only) | 78.1% |
| Precision (correct + acceptable-broad) | 93.8% |
| Automated grounding (fixture surface forms) | 9 / 9 (100%) |
| Automated grounding (100-paper probe) | 1,991 / 1,991 (100%) |
| Identifier coverage (100-paper probe) | 1,688 / 1,991 (84.8%) |

## Observations and caveats

- **Ambiguous abbreviations:** `PS` mapped to `Phosphorus` in PMID 2861854 but
  to `Phosphatidylserines` in PMID 4015748. The same normalized alias can
  legitimately point to different entities in different contexts; the alias
  table therefore permits multiple entities per alias.
- **Process-to-disorder drift:** `platelet aggregation` was annotated as
  `Blood Platelet Disorders`. This is a PubTator3 semantic-type issue, not an
  import bug.
- **Species-specific genes:** numeric gene IDs are kept as `NCBIGene:<id>`
  without cross-species merging (`Pig-a` → mouse `NCBIGene:18700`).
- **Missing identifiers:** ~15% of allowed-type annotations in the old-paper
  sample had no usable CURIE and are skipped (counted in the Stage 2 manifest).
- **No pathway annotations** were observed from PubTator3 in the sampled
  corpus. `PATHWAY` is accepted by the filter and schema but is a known source
  coverage gap for the MVP.
- **Surface-form grounding is strong:** all audited surface forms were present
  verbatim in the title/abstract.

## Implications for Stage 3+

- Keep the `PATHWAY` type filter for future sources, but do not expect PubTator3
  to populate it.
- Consider down-weighting or flagging very short/ambiguous mention strings
  (for example two-letter abbreviations) during bridge scoring.
- Preserve all surface forms as aliases, and keep alias resolution returning
  all matching entities rather than forcing a single global mapping.
