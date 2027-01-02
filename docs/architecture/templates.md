# Templates

Write in plain English; draw states and entities from the code, not from memory.

## Context file: `docs/diagrams/contexts/<context>.md`

    # Context: <Name>

    What it is for, in two or three sentences.

    Entry: `crates/itzma-core/src/<context>/mod.rs`. Objects it owns: ...

    ## Words
    Terms it owns, each linked to the glossary.

    ## Rules it guards
    Aggregates and invariants.

    ## Neighbours
    A flowchart: what it uses, who uses it, what it needs declared.

    ## Data
    An erDiagram or a key layout.

    ## States
    A stateDiagram-v2 per thing that has states.

    ## Layers
    Which files are domain, application, infrastructure.

    ## Known smells
    Each with location, principle and next step.

## Glossary entry

    **Term.** *(Context)* What it means, in one or two sentences.

A word with two meanings gets one entry per meaning, each with its context.

## Pattern

    ### <Name>
    Context:
    Problem:
    Forces:
    Solution:
    code: <path>
    test: <path>::<name>
