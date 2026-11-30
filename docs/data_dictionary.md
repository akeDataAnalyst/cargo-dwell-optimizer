# Cargo 2000 & Pipeline Column Glossary

## Shipment & Milestone Columns

| Column Name | Plain-English Meaning | Operational Notes |
| :--- | :--- | :--- |
| `nr` | Shipment identifier | Unique shipment record number in Cargo 2000 |
| `legs` | Shipment leg count | Number of transport legs (`1`, `2`, or `3`) |
| `i1_hops` / `o_hops` | Flight hop count | Number of intermediate stops/hops on incoming (`i1`) or outgoing (`o`) segments |
| `i1_dep_1_place` | First incoming departure station | Station code where the first departure milestone occurs (`>= 10` shipments used for station ranking) |
| `i1_dep_1_delay` | First departure delay | Delay offset at first departure; values greater than `0` indicate a late departure |
| `o_dlv_delay` | Final delivery delay | Delay offset at final delivery (`o_dlv_delay > 0` defines the binary late-delivery target) |

## KPI, Bottleneck & Risk Columns

| Column Name | Plain-English Meaning | How It Is Calculated |
| :--- | :--- | :--- |
| `late_dep_pct` | Late departure rate (%) | Share of shipments with departure delay greater than `0` |
| `median_dep_delay` | Typical departure delay | 50th percentile departure delay (resistant to extreme outliers) |
| `p90_dep_delay` | High-end departure delay | 90th percentile departure delay; captures severe tail congestion |
| `late_dlv_pct` | Late delivery rate (%) | Share of shipments with final delivery delay greater than `0` |
| `bottleneck_tier` | Station priority tier | `Critical Departure Bottleneck`, `High Dwell / Tail Risk`, or `Monitor / Standard` |
| `severity_rank` | Station severity rank | Rank ordered by median departure delay and late rate (`1` = most severe) |
| `late_delivery_risk_prob` | Predicted late risk score | Probability (`0.0` to `1.0`) of late delivery from `HistGradientBoostingClassifier` |
| `delivery_risk_tier` | Actionable risk band | `Low Risk` (`<= 0.35`), `Medium Risk` (`0.35` to `0.65`), or `High Risk` (`> 0.65`) |