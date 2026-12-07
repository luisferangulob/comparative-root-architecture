# Statistical and plotting scripts

Run from the repository root after installing the main requirements. The synthetic methods figure needs no research exports:

```sh
mkdir figures
python -B statistics/render_figures.py --output figures
```

The script writes PNG and SVG figures. Optional research modes require separately authorized, exact original inputs. The archive includes neither the atlas, research results, restricted geometry nor the experimental comparator. Do not run on or write outputs into the original laboratory records.

- `extract.py --workspace AUTHORIZED_WORKSPACE_COPY --output EXISTING_EMPTY_DIRECTORY` joins the exact local receipts and saved statistical sources and writes only derived tables. Add `--check` to compare those files to a fresh in-memory extraction. Run `validate.py --data DERIVED_TABLE_DIRECTORY` for independent output checks. Source-hash verification does not establish campaign-wide completeness.
- `render_figures.py --pilot AUTHORIZED_ROOT_MATCHING_PILOT_COPY --output EXISTING_EMPTY_DIRECTORY` adds the receipt-verified retry geometry panel and resolution/attachment diagnostics to the synthetic methods figure. A panel of selected runs is not a sample of population effects.
- `analysis_v2.py --baseline AUTHORIZED_COMPARISON_JSON --selection AUTHORIZED_SELECTION_MANIFEST --output-dir NEW_DIRECTORY` runs the historical descriptor-only 30-candidate sensitivity analysis against frozen input hashes. The checked-in weight config is its default. Its outputs are not cross-model validation or biological similarity probabilities.

Source SHA-256 before packaging:

| Script | SHA-256 |
| --- | --- |
| Portfolio extraction | `8847ca95fd822b3f4a586f8b32fa5b469de76834d2877f207f57ee80a1b8ccb2` |
| Portfolio validation | `d398efaf693a6cc11491181d5f2fb8c7d0811dba7dac554087d65e5bac447316` |
| Portfolio figure rendering | `79825188a45cad2db93c0993cefaf4840b19a7a30163b080cd171ddbc310c068` |
| Wheat v2 sensitivity analysis | `d5cc5f5deafd819870ded09801d948401c2b4d54268ef132e21c9290381731b9` |
| Wheat v2 weight configuration | `573bf17e7d4209b41e4821e36bf1bbda87ce4f98f5329131c77ab7c73b32e6ab` |

Command-line adapters accept separate input and output locations. Scientific formulas and saved-result selection rules are retained.
