# Data-source spike: PubMed, PubTator3, Europe PMC, Semantic Scholar, OpenAlex

Captured on 2026-12-19 with small live probes from the Synapse development
environment. Numbers are point-in-time observations used to choose the MVP
client stack, not guarantees about future API behaviour.

## Decision summary

| Source | Verdict | Role in MVP |
|---|---|---|
| PubMed E-utilities | Working | Primary literature search and metadata/abstract source |
| PubTator3 | Working | Primary normalized entity annotations for PubMed PMIDs |
| Europe PMC | Working | Secondary citation/reference graph lookups; annotation fallback |
| Semantic Scholar | HTTP 429 on first probe | Excluded from MVP |
| OpenAlex | Working, credit-billed | Deferred (budget and old-paper coverage concerns) |

## PubMed E-utilities

Endpoints probed:

- `GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&...`
- `GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=...`

Observations:

- Response headers included `x-ratelimit-limit: 3` and
  `x-ratelimit-remaining: 2` after a single request. The documented NCBI limits
  are 3 requests/second without an API key and 10 requests/second with one.
- `efetch` returned XML for 100 PMIDs in one request (about 666 KB).
- Historical coverage in the Swanson fish-oil/Raynaud window:
  - `"fish oil"[tiab]` before 1986: 203 records.
  - `raynaud[tiab]` before 1986: 1,851 records.
  - Intersection before 1986: 0 records (cleanly disjoint).
  - A sample of 100 pre-1986 fish-oil records had abstracts for 85/100 papers
    (years 1976-1985); 15 had no abstract.
- Date filtering works via `mindate`, `maxdate`, and `datetype=pdat`.
- `retmax` is capped at 10,000 per request.
- Constraints: XML parsing needed for structured abstracts, `MedlineDate`
  fallback values, optional DOI/PMCID, and missing abstracts. No annotations.

## PubTator3

Endpoints probed:

- `GET https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson?pmids=...`
- `GET https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocxml?pmids=...`
- `GET https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search/?text=...`

Observations:

- A BioC JSON export for 100 historical PMIDs returned HTTP 200 with 100
  documents (about 1.16 MB) in 2.7 seconds.
- 99/100 documents had at least one annotation; 2,366 annotations total
  (median 24 per document, max 68).
- Annotation types observed: `Chemical` (1,683), `Species` (373), `Disease`
  (271), `Gene` (37), `CellLine` (2).
- Infon keys observed include `identifier`, `name`, `database`, `normalized`,
  `normalized_id`, `type`, `accession`, `biotype`, `ncbi_homologene`, `valid`.
- Chemical/disease identifiers are typically CURIEs such as `MESH:D005395`.
  Gene identifiers are numeric NCBI Gene IDs and need a `NCBIGene:` prefix.
- No relation/predicate annotations were observed in BioC JSON, confirming
  co-occurrence-only bridging for the MVP.
- Error behaviour:
  - A request whose PMIDs are all unknown returns HTTP 400
    `{"detail":"Could not retrieve publications"}`.
  - A batch mixing known and unknown PMIDs returns HTTP 200 with only the known
    documents; unknown IDs are silently omitted.
- The `/search/` endpoint returned a fixed 10 results per page in probes
  (`size` and `page_size` params were ignored) and did not include abstracts.
  Discovery therefore stays on PubMed.
- No rate-limit headers were observed. Treat the service conservatively
  (1 request/second default) and rely on caching and retries.

## Europe PMC

Endpoints probed:

- `GET https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&...`
- `GET https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}/citations?format=json&...`
- `GET https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}/references?format=json&...`
- `GET https://www.ebi.ac.uk/europepmc/annotations_api/annotationsByArticleIds?articleIds=MED:{pmid}&format=JSON`

Observations:

- Search supports `resultType=lite|core`, `pageSize`, and `cursorMark` for
  search pagination. `core` results include `abstractText`, `citedByCount`,
  `hasReferences`, and publication types.
- Citations and references use page-based pagination (`page` and `pageSize`,
  1-based). For PMID 11080015: citations `hitCount` 45 (first page 5 records),
  references `hitCount` 10.
- Citation/reference items include `source`, `id`, `title`, `authorString`,
  `journalAbbreviation`, and `pubYear`. An item with `source: "MED"` maps to a
  PubMed PMID.
- Annotation API returns granular types such as `Organisms`, `Cell`,
  `Chemicals`, `Diseases`, `Gene Disease Relationship`, `Gene Ontology`,
  `Gene_Proteins`, `Phenotype`, and `Experimental Methods`. Tags use
  identifier URIs (not always CURIEs) and no relation field was observed. Keep
  as a fallback annotation source behind PubTator3.
- A broad pre-1986 `resultType=core` search timed out at 30 seconds with a large
  response; smaller `EXT_ID` queries returned 5/5 sampled old papers with
  abstracts. Use `lite` + cursor pagination for discovery and avoid broad core
  queries.
- No rate-limit headers were observed; use conservative client-side spacing.

## Semantic Scholar

- `GET https://api.semanticscholar.org/graph/v1/paper/search?...` returned
  HTTP 429 on the first request.
- A retry of `GET https://api.semanticscholar.org/graph/v1/paper/PMID:11080015?...`
  after a 5-second wait also returned HTTP 429 with the message:
  `Too Many Requests. Please wait and try again or apply for a key for higher rate limits.`
- No rate-limit headers were exposed. Not viable for the MVP without an API
  key; excluded.

## OpenAlex

- OpenAlex now uses a credit/budget model. Without a key, a shared `$0.10/day`
  budget applies per network IP; a free verified key provides `$1/day`.
- Observed costs: `title_and_abstract.search` request cost `$0.001`
  (`x-ratelimit-credits-used: 10`); single-work lookup by PMID
  (`/works/pmid:11080015`) cost `$0` (free).
- Old-paper coverage is weak for our use case: of 25 works matching
  `title_and_abstract.search:"fish oil"` limited to 1900-1985, only 9 had
  `abstract_inverted_index` and 10 had a PMID.
- Single-work lookups do expose `referenced_works` and citation counts, but
  Europe PMC is better aligned with PMIDs for the MVP. OpenAlex is deferred.

## Client design consequences

- PubMed client handles `esearch` JSON and `efetch` XML, chunks `efetch` PMID
  batches, and respects the 3/10 requests-per-second limit.
- PubTator3 client chunks PMID batches, recursively splits batches on HTTP 400
  so one bad ID does not drop the whole chunk, filters `Species`/`CellLine`,
  and normalizes numeric gene IDs to `NCBIGene:<id>`.
- Europe PMC client implements citations/references with page-based pagination.
- Every raw HTTP response is stored in the `http_cache` table keyed by the
  canonical request key (secret parameters excluded).
- Captured raw fixtures for these tests were taken from the probes above and
  live under `tests/fixtures/`.
