## Entities

| Type | Previous | This release | Delta |
| --- | ---: | ---: | ---: |
| chemical | 199,826 | 199,214 | -612 |
| disease | 3,177 | 13,298 | +10,121 |
| flavor | 1,117 | 0 | -1,117 |
| food | 10,270 | 10,270 | +0 |
| **TOTAL** | **214,390** | **222,782** | **+8,392** |

- **New** entity IDs: 12,990
- **Removed** entity IDs: 4,598
- **Stable** entity IDs: 209,792

_Per-type deltas in the table can exceed the New/Removed totals because an existing entity can change its type between releases._

## Triplets

| Relationship | Previous | This release | Delta |
| --- | ---: | ---: | ---: |
| r1 (CONTAINS) | 54,994 | 155,144 | +100,150 |
| r2 (IS_A) | 11,682 | 308,570 | +296,888 |
| r3 (POS_CORRELATES) | 89,114 | 84,099 | -5,015 |
| r4 (NEG_CORRELATES) | 49,678 | 46,757 | -2,921 |
| r5 (HAD_FLAVOR) | 6,169 | 0 | -6,169 |
| **TOTAL** | **211,637** | **594,570** | **+382,933** |

- **New** triplets: 414,312
- **Removed** triplets: 31,379
- **Stable** triplets: 180,258

## Source coverage

Attestations by source:

- `chebi`: 269,443
- `dmd`: 242,470
- `ctd`: 218,361
- `lit2kg:gpt-5.2`: 135,181
- `lit2kg:gpt-4`: 95,656
- `lit2kg:gpt-3.5-finetuned`: 72,387
- `fdc`: 13,565
- `foodon`: 11,682
- `foodatlas`: 4,417
- `cdno`: 958

Evidence by source type:

- `dmd`: 242,470
- `pubmed`: 121,770
- `ctd`: 93,698
- `fdc`: 287
- `foodatlas`: 2
- `foodon`: 1
- `chebi`: 1
- `cdno`: 1

## Notable entity updates

- Renamed: 594 entities

