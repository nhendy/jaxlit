# Shape checks

Two layers: [eincheck](https://eincheck.readthedocs.io/en/main/specifying_shapes.html)
(0.6.3) parses and checks specs, and `jaxlit.common.shapes.batched` wraps it so that a spec
names only the shape of one example. Everything below was tested against the code.

## Which one to use

| Situation | Use |
|---|---|
| a `flax.struct.dataclass` | `@batched.data(pose="3", step="")` |
| a function whose body handles batch dims | `@batched.check("n_points 2 -> n_points")` |
| a body written for one example | `@batched.lift(...)`, which `vmap`s it |
| a trailing `*rest`, or several batch shapes in one call | raw `eincheck.check_func` / `check_shapes` |

## Spec syntax

| Spec | Meaning | eincheck | `batched` |
|---|---|---|---|
| `n_points 2` | named dim, literal dim | yes | yes |
| `(2 * n)` | expression; parentheses required; `+ - *` | yes | yes |
| `_` | one dim of any size | yes | yes |
| `n!` | `n` or 1; `n` must be bound elsewhere | yes | yes |
| empty | a scalar; per example in `batched` | yes | yes |
| `.` | a scalar | yes | **no**, leave it empty |
| `$` | a checked data class | yes | yes |
| `n_keys $` | `n_keys` of them, stacked | **no**, the parser raises | yes |
| `...` | any shape | yes | yes: the whole argument is skipped |
| `*batch`, `*rest` | several dims as a tuple | yes | **no**, batch dims are implied |

Specs are separated by commas, one per parameter: `"2, -> 2"` is a point and a
scalar. In `batched` every parameter that is not keyword-only needs one, `self`
included.

## How eincheck works

1. A Lark grammar parses each spec when the decorator runs. Bad syntax raises
   `UnexpectedCharacters` there. `$` is a whole spec, never part of one.
2. On a call, each argument gives a shape. A `$` is replaced by the fields of the
   data class, which **share their names with the rest of the signature**.
3. A name is bound to the first size it meets and compared with every later one.
   So a name used once binds, and checks only that the dim exists.
4. The outputs are checked the same way, starting from the names the inputs bound.
5. A name is either one dim or a tuple (`*name`), never both in one signature.
   `*batch, *batch` must be equal: it does not broadcast.
6. An expression or `n!` whose name nothing binds raises `Unable to check`.

## What `batched` adds

- Each spec gets `*batch` in front, so `n_points 2` reaches eincheck as
  `*batch n_points 2`.
- Batch dims of the arguments must be equal or 1, and all present or all absent.
  An angle of shape `(n,)` with points `(a, n, 2)` is an error: pass `(1, n)`.
- Every output must have the full batch. With `...`, an argument contributes no
  batch dims, so `"... -> 2"` on a method that reads `self`'s arrays rejects any
  batched output. Write `"$ -> 2"`.
- `n_keys $` never reaches eincheck's parser. `batched` replaces it with one spec
  per field: `key_position="n_keys $"` becomes `key_position.pose="*batch n_keys 3"`,
  `key_position.step="*batch n_keys"`, and so on. In a data class the field must be
  annotated with its class.
- It rejects a wrong number of specs or outputs, which eincheck lets through.

## What is not checked

| Case | What happens |
|---|---|
| `None` | passes any array spec, in and out; only `$` rejects it |
| `...` | nothing is checked |
| a name used once | any size passes |
| an object without `.shape` (raw eincheck) | skipped silently: floats, strings, configs |
| a list or tuple (raw eincheck) | treated as the shape `(len(x),)` |
| parameters or outputs beyond the specs (raw eincheck) | ignored |
| a nested data class with no spec in its parent | checked alone, not against its parent |
| training without `--shape_checks` | all checks are off |

Checks read shapes only, so under `jit` they run while tracing and cost nothing
per step. Never use one for a user-facing error.

## Writing a spec

1. Write one example's shape for each argument and output, with names from the
   vocabulary in `CLAUDE.md`.
2. For each output dim, find the input that has it. If there is none, the size
   comes from a config or an argument: write `_`, or a name if it helps the
   reader, and test the size.
3. For two arguments of the same data class, decide whether they must agree on
   every name. If not, one of them is `...`, with a comment on what checks it.
4. Give every nested data class a `$` in its parent.
5. Test it: change one dim of an input and one of the output, and expect a
   `ValueError`. See `test_specs_tie_the_output_to_the_input` in
   `src/jaxlit/common/nn/transformer/transformer_test.py`.

## Mistakes made here before

| Wrong | What slipped through | Right |
|---|---|---|
| `LocatedToken(feature="_")` | a transformer returning another width | `feature="d_model"` |
| `Attention: "..., t $, s $ -> t w"` | any output width: `w` appears once | `"..., n_queries $, ... -> n_queries d_model"` |
| `Position.xy: "... -> 2"` | nothing: it rejected every batch | `"$ -> 2"` |
| `fused_attention(mask="...")` | a mask of another size | `"n_heads! n_queries! n_keys!"` |
| `AgentExamples` without `inputs="$"` | inputs and targets for different agents | `inputs="$"` |
