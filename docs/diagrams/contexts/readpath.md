# Read path

Supporting. How much a read may cost and how it is made cheap on object storage: the read budget, the fetch planner, the IO gate and the two caches. Any context may use it; it names none.

Code: `src/domain/readpath/` (`budget`, `fetch`, `gate`, `cache`, `decoded`).

## Rules it guards

- A cache is correct only for write-once objects ([pattern](../../patterns/write-once-cache-forever.md)).
- Every object is charged to the budget before its body is read.

## One cached read

```mermaid
stateDiagram-v2
  [*] --> Miss
  Miss --> Fetching: single flight
  Fetching --> Ram
  Fetching --> Miss: error
  Ram --> Nvme: evicted from RAM
  Nvme --> Ram: read again
  Nvme --> Miss: evicted
```
