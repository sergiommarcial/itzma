# Shared kernel

The one error type, `ItzmaError`, that every context returns (`src/domain/error.rs`). Any context may use it; it uses none. Document's values are shared too, but Document is a context of its own.

## Where an error goes

```mermaid
flowchart LR
  Context["any context"] --> ItzmaError
  ItzmaError --> Caller["the caller"]
  ItzmaError --> Python["classify, in itzma-python"]
```
