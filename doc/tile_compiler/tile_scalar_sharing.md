# Scalar sharing in final forward IR

Repeated coordinate expressions can share IR handles while still expanding at
every use in generated C++. Row-pointer arrays amplify this expansion. The
final forward pipeline therefore materializes eligible scalar expressions as
ordinary local `Let` statements before rendering C++.

`spe::ShareTileScalars` runs once on the composed forward function, before
`AddFunctionWithoutOptim`. Before scalar sharing,
`RegionLoweredFuncComposer::ComposeWithMetadata` remaps worker references in
each group, including nested arguments of kernel-call `Evaluate` statements.
It remaps loop endpoints and output-ordinal bounds on declarations and uses
together so they describe the same range. It then inserts instrumentation.
No generic optimizer runs after scalar sharing.
The pass synchronizes `body_block` and expression `body` and rechecks the
existing ordinal/counter contract when it changes the function. Initialization
is not passed through this transformation: its
downstream collector accepts only its existing loop/kernel-call grammar and
producer ordering. Init-only registry entries are also ineligible.

## Evaluation and scope rule

Each registered kernel-call `Evaluate` is an independent region. A nonleaf
scalar expression may be shared only when it occurs at least twice and one
original occurrence is necessarily evaluated whenever that statement executes.
The complete emitted argument evaluation must use the closed effect-free
grammar below. The kernel itself remains the sole effect after its arguments.
This rule relies on a defined execution of the original mandatory occurrence;
it does not assume that all integer arithmetic is nontrapping.

Mandatory evaluation propagates through eager arithmetic, comparisons, casts,
Not and Min/Max, and through every array element. And/Or propagate it only to
their left operand; Select propagates it only to its condition. A complete
Boolean or Select tree may itself qualify, but its initializer retains its
internal conditional evaluation. Eligibility is computed from the original
statement before inserting any bindings.

The pass never moves work outside an enclosing loop or branch, or across a
call, store, preparation step, epilogue update, profiling event, or barrier.
Current scalar For, Let and parameter declarations resolve variable identity.
An unbound, ambiguous, unsupported or differently typed use makes the statement
ineligible. Same-name copied uses may resolve to one declaration; sibling
scopes have independent bindings and sharing state. Generated names are fresh
ordinary scalars with no ordinal tag or invented bounds. Dependencies are
declared before their users. When a repeated parent is selected, its children
are counted once for that initializer, avoiding redundant child bindings that
only represented duplicated copies of the parent.

## Scalar types and actual C++ evaluation

The initial grammar accepts exact scalar Bool, Int32 and Int64 IR types and
their supported arithmetic/comparison/Cast/Select nodes. It excludes narrow and
unsigned integers, vectors, floating arithmetic, C++ qualifiers/handles and
custom types. This is conservative: an Int16 IR binary operation commonly
executes as promoted C++ `int`, so introducing a typed Int16 local could create
a new truncation.

Eligibility also checks the expression's actual emitted signed width. Ordinary
For counters render as `int32_t` even when their IR Var is Int64. The outer
parallel worker renders as `ptrdiff_t`; the explicit target must be 64-bit for
this initial pass. For example, two serial counters added together execute in
32 bits, while adding an Int64 literal executes in 64 bits. Only a candidate
whose IR type matches its emitted scalar category/width receives a local.
The signed 64-bit C++ spellings used by literals, `ptrdiff_t` and `int64_t` can
have different integer ranks; within this closed signed scalar grammar their
equal width preserves the value conversions. Unknown types remain unchanged.

Modulo has an additional emitter constraint. The C emitter recognizes a
constant power-of-two divisor and prints a bitmask. Replacing that divisor with
a local could instead print `%` and change negative-input behavior. Therefore
the pass accepts only a positive literal divisor representable in Int32,
preserves that exact divisor leaf, and accounts for the bitmask's emitted
width. Other modulo forms leave the whole statement unchanged. The pass does
not normalize arithmetic, repair undefined expressions, or change existing
compile-time proof diagnostics.

## Structural wrappers and guarded addresses

The outer call must match the namespace-aware kernel registry and its read
arity. Its explicit read arguments are evaluated; write arguments retain
their original metadata. Unknown nested Calls, Loads and other effects make
the entire statement ineligible, including when they appear in a lazy arm.

Known Tensor/Buffer bindings are nonextractable address leaves. The admitted
address computation is the existing `Add(tensor, scalar_offset)` form. The
`spe_array` wrapper retains its type, element order and full-expression
lifetime. `spe_row_ptr` retains its original conditional address construction:
only its condition supplies mandatory facts; no address is formed for an
invalid row. Static pad/null/fill wrappers remain opaque.

An exact scalar descendant inside a guarded pointer offset may be replaced
only after an independent mandatory occurrence in that same statement has
made it eligible. A pointer-only scalar expression cannot qualify. Neither the
pointer base, pointer addition nor conditional/null structure is extracted or
moved. The transformed row pointer still evaluates its address only in its
original valid arm.

Epilogues have distinct statement and argument semantics. A prior statement
materializes the `make_epilogue` / `epilogue_update` chain, including any Loads
and field updates. At kernel argument position, the emitter uses only the
address identified by `spe.epilogue_name`. Such an argument is an opaque leaf
only when a valid same-name declaration chain lexically dominates it. The
original statement and argument-chain handles remain unchanged; their children
are not copied, rewritten or mistakenly evaluated again. Branch-local
declarations cannot establish bindings in sibling or enclosing scopes.

## Representation and verification

Statement-local interning keys contain the node kind, exact admitted IR type,
emitted scalar category, raw index flag, literal value, resolved declaration
identity and child IDs. It does not use printed text, algebraic equality or
generic `IRCompare`. Unsupported argument syntax retains the original statement.
Replacement preserves the original operation grouping and types; private node
shells avoid constructors that would promote or fold shared caller-owned
children in place. The pass does not mutate original expression trees.

The dedicated scalar-sharing suite has been removed; the pass is now covered
indirectly by the E2E model blocks whose epilogues and prepared values exercise
it. The contract below is unchanged. It used to exercise lazy
division/overflow, masked addresses, explicit effects, epilogue address binding,
declaration resolution, sibling and statement boundaries, narrow types, serial
counter promotion, modulo emission, original tree preservation, dependency
ordering, both function representations and init
grammar. Full-model validation must additionally compare the original kernel
calls after expanding only the introduced locals, retain numerical diagnostics,
and measure both the added IR-pass cost and external compilation savings with
fresh artifacts. Smaller source alone is not a runtime or performance proof.
