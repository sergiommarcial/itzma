# Shared kernel

The one error type, `itzmaError`, that every context returns (`src/domain/error.rs`). Any context may use it; it uses none. Document's values are shared too, but Document is a context of its own.

## Where an error goes

```mermaid
flowchart LR
  Context["any context"] --> itzmaError
  itzmaError --> Caller["the caller"]
  itzmaError --> Python["classify, in itzma-python"]
```
