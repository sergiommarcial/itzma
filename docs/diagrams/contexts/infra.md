# Infrastructure

Not a subdomain: CPU lanes and byte buffers, with no word of the business in them. Any context may use it; it uses none.

Code: `src/infrastructure/` (`cpu`, `buffer`).

## Rules it guards

- Results never depend on thread count.

## A buffer being built

```mermaid
stateDiagram-v2
  [*] --> Memory
  Memory --> Spill: past its limit
  Memory --> Uploaded
  Spill --> Uploaded
```
