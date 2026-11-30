# KPI & Bottleneck Findings

## Stage-Level SLA Summary (`3,942` Shipments)

Departure milestones drive the widest operational friction across the dataset:

- **Incoming first departure (`i1_dep_1`):** `13.47%` on-time SLA (`86.53%` late), median delay `305.00`, P90 delay `1,151.90`.
- **Outgoing first departure (`o_dep_1`):** `10.58%` on-time SLA (`89.42%` late), median delay `403.00`, P90 delay `1,325.00`.
- **Final delivery (`o_dlv`):** `70.40%` on-time SLA (`29.60%` late), median delay `-2,136.50`, but severe right-tail exposure (`P90 = 4,606.50`).

## Leg & Hop Patterns

- **Shipment legs (`1`, `2`, `3`):** Multi-leg shipments record higher median departure delays (`329.00` for 2 legs and `314.00` for 3 legs vs. `285.00` for 1 leg) and slightly tighter median delivery slack.
- **Hop count (`i1_hops`, `o_hops`):** Two-hop incoming shipments (`i1_hops = 2`) show a `33.53%` late delivery rate vs. `27.92%` for single-hop (`i1_hops = 1`), indicating less schedule buffer recovery when multi-hop connections slip.

## Station Bottleneck Tiers (`58` Stations, `min_shipments = 10`)

- **Critical Departure Bottleneck (`14` stations):** High late-departure rates and high median departure offsets, including high-volume hubs such as `456` (`141` shipments, `96.45%` late, `728.00` median delay), `349` (`160` shipments, `92.50%` late, `501.50` median delay), and `597` (`60` shipments, `98.33%` late, `860.50` median delay).
- **High Dwell / Tail Risk (`27` stations):** Elevated departure dwell or delivery tail risk requiring targeted monitoring.
- **Monitor / Standard (`17` stations):** Lower relative departure delay severity across qualifying stations.