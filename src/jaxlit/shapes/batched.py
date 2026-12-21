"""Core-rank shape specs: write the shape of one example, batch dims are implied.

Specs are eincheck's, minus the `*n`: each one is lowered to `*batch <spec>`
before eincheck sees it, so one `batch` is shared by every argument, output and
nested data class.

* `data` declares the core shapes of a data class.
* `check` checks a function whose body already handles leading dims.
* `lift` runs a function written for one example over any leading dims.

Arguments' batch dims broadcast, but only explicitly: each dim must be equal or 1,
and an argument has all of them or none. `(a, 1)` goes with `(a, t)`; `(t,)` does
not, since lining dims up from the right pairs the wrong ones whenever `a == t`.

Two specs are special: `$` is a `data` class, checked by its own specs; `...`
(functions only) is handed over whole, neither checked nor batched. `t $` is a
`data` class with `t` in front of every field's core dims: `t` of them, stacked.

`t $` is ours: eincheck's parser rejects it. It never sees it, because `_shapes` and
`_field_specs` replace it by one plain spec per field, e.g. `*batch t 3` for a `pose`
declared as `3`. How eincheck works, and how to write specs: `docs/shape_checks.md`.
"""

import enum
import functools
import inspect
import typing
from collections.abc import Callable, Mapping
from typing import Any, cast

import attrs
import eincheck
import jax
import jax.numpy as jnp
import numpy as np
from eincheck.contexts import _should_do_checks
from eincheck.parser.grammar import create_shape_spec

_DATA = "$"
_WHOLE = "..."
_BATCH = "batch"
_SPECS_ATTR = "_core_specs"


class NumpyMode(enum.Enum):
    """What `lift` does with a batch when no argument is a jax array."""

    # Refuse: a python loop over a big batch is ~1000x slower than native numpy.
    RAISE = enum.auto()
    # Call the body once per example and stack; numpy in, numpy out.
    LOOP = enum.auto()
    # `jax.vmap` anyway; numpy in, jax out. Also what a body needs when it
    # closes over a tracer, which `lift` cannot see.
    VMAP = enum.auto()


# --- specs --------------------------------------------------------------------


def _core_rank(spec: str) -> int:
    """The number of dims in a core spec.

    Args:
      spec: an eincheck spec of one array.

    Returns:
      Its rank.

    Raises:
      ValueError: if the spec is variadic (the batch dims could not be told
        apart from it) or uses the reserved name `batch`.
    """
    parsed = create_shape_spec(spec)
    if parsed.unknown_n_dims_indices({}):
        raise ValueError(f"spec {spec!r} is variadic; a core spec has a fixed rank")
    if _BATCH in parsed.variables:
        raise ValueError(f"spec {spec!r} uses the reserved dim name {_BATCH!r}")
    return parsed.min_rank({})


def _stacked(spec: str) -> str | None:
    """The core dims in front of a `$`.

    Args:
      spec: a core spec, `$`, `t $` or `...`.

    Returns:
      `t` for `t $`, empty for a bare `$`; None if the spec is not a data class.
    """
    *dims, last = spec.split() or [""]
    return " ".join(dims) if last == _DATA else None


def _stack(dims: str, specs: Mapping[str, str]) -> dict[str, str]:
    """The specs of a data class's fields, with more core dims in front.

    Args:
      dims: the dims to add, e.g. `t`; may be empty.
      specs: core spec by field name.

    Returns:
      The new core spec by field name.
    """
    return {name: f"{dims} {spec}".strip() for name, spec in specs.items()}


def _lower(spec: str) -> str:
    """The eincheck spec of a core spec with its batch dims.

    Args:
      spec: a core spec, `$`, `t $` or `...`.

    Returns:
      `*batch <spec>`; unchanged if it is a data class or `...`.
    """
    if spec == _WHOLE:
        return spec
    dims = _stacked(spec)
    if dims is not None:
        _core_rank(dims)  # validates
        return spec
    _core_rank(spec)  # validates
    return f"*{_BATCH} {spec}".strip()


def _parse(signature: str) -> tuple[list[str], list[str]]:
    """Split a function signature into its specs.

    Args:
      signature: `"spec, spec -> spec"`.

    Returns:
      Input specs, output specs.

    Raises:
      ValueError: if there is not exactly one `->`.
    """
    sides = signature.split("->")
    if len(sides) != 2:
        raise ValueError(f"expected 'inputs -> outputs', got {signature!r}")
    inputs, outputs = ([s.strip() for s in side.split(",")] for side in sides)
    return inputs, outputs


# --- data classes -------------------------------------------------------------


def _specs_of(cls: type) -> dict[str, str]:
    """The core specs `data` stored on a class.

    Args:
      cls: the class.

    Returns:
      Core spec by field name.

    Raises:
      TypeError: if `cls` was not decorated with `data`.
    """
    specs = getattr(cls, _SPECS_ATTR, None)
    if specs is None:
        raise TypeError(f"{cls.__name__} is not a `batched.data` class")
    return specs


def _field_specs(cls: type, core: Mapping[str, str]) -> dict[str, str]:
    """The eincheck specs of a data class, with every `t $` field spelled out.

    eincheck's `$` cannot add dims, so such a field becomes one dotted spec per
    field of its own.

    Args:
      cls: the class.
      core: core spec by field name.

    Returns:
      eincheck spec by field name, dotted for fields of a stacked data class.

    Raises:
      ValueError: if a `t $` field is not annotated with a `data` class.
    """
    out: dict[str, str] = {}
    for name, spec in core.items():
        lowered = _lower(spec)
        dims = _stacked(spec)
        if not dims:
            out[name] = lowered
            continue
        hint = typing.get_type_hints(cls)[name]
        if not hasattr(hint, _SPECS_ATTR):
            raise ValueError(
                f"{cls.__name__}.{name}: {spec!r} needs the field annotated with "
                f"its `batched.data` class, got {hint}"
            )
        inner = _field_specs(hint, _stack(dims, _specs_of(hint)))
        out |= {f"{name}.{field}": s for field, s in inner.items()}
    return out


def _shapes(name: str, x: Any, spec: str) -> dict[str, tuple[Any, str]]:
    """What to hand to `eincheck.check_shapes` for one argument or output.

    Args:
      name: what to call it in errors.
      x: the value.
      spec: its core spec.

    Returns:
      `(array, eincheck spec)` by name; nothing for `...`, and one entry per
      field for a stacked data class.
    """
    if spec == _WHOLE:
        return {}
    dims = _stacked(spec)
    if not dims:
        return {name: (x, _lower(spec))}
    if x is None:
        return {}
    out: dict[str, tuple[Any, str]] = {}
    for field, s in _stack(dims, _specs_of(type(x))).items():
        value = getattr(x, field)
        if value is not None:
            out |= _shapes(f"{name}.{field}", value, s)
    return out


def data[ClassT](
    specs: Mapping[str, str] | None = None, /, **kwargs: str
) -> Callable[[type[ClassT]], type[ClassT]]:
    """Declare the core shape of every array in a `flax.struct.dataclass`.

    Instances are checked when built, with any leading dims as long as every
    field has the same ones. Every field needs a spec unless it is static
    (`pytree_node=False`): `vmap` would slice a forgotten one regardless.

    Args:
      specs: core spec by field name; `$` for a nested `data` class, `t $` for
        `t` of them. The latter must be annotated with its class and not be None.
      **kwargs: more of the same.

    Returns:
      The class decorator.

    Raises:
      ValueError: on a variadic spec, or (at decoration) a field without one.
    """
    core = {**(specs or {}), **kwargs}
    if _WHOLE in core.values():
        raise ValueError("'...' is for functions; mark the field pytree_node=False")
    for spec in core.values():
        _lower(spec)  # fail before decorating

    def decorate(cls: type[ClassT]) -> type[ClassT]:
        """Add the checks to `cls` and remember its specs.

        Args:
          cls: the `flax.struct.dataclass`.

        Returns:
          `cls` itself.
        """
        fields = cast(Any, cls).__dataclass_fields__
        arrays = {n for n, f in fields.items() if f.metadata.get("pytree_node", True)}
        if arrays != set(core):
            raise ValueError(
                f"{cls.__name__}: specs and array fields differ: "
                f"{sorted(arrays ^ set(core))}"
            )
        eincheck.check_data(_field_specs(cls, core))(cls)
        setattr(cls, _SPECS_ATTR, core)
        return cls

    return decorate


def _find_batch(x: Any, spec: str) -> tuple[int, ...] | None:
    """The leading dims of `x` beyond its core spec.

    Args:
      x: an array, scalar, `data` instance or None.
      spec: its core spec, `$` or `t $`.

    Returns:
      The batch shape; None if `x` holds no array to read it from.

    Raises:
      TypeError: if `spec` is `$` but `x` is not a `data` instance.
      ValueError: if `x` has fewer dims than its spec.
    """
    if x is None:
        return None
    dims = _stacked(spec)
    if dims is not None:
        specs = _stack(dims, _specs_of(type(x)))
        found = (_find_batch(getattr(x, name), s) for name, s in specs.items())
        return next((batch for batch in found if batch is not None), None)
    shape, rank = np.shape(x), _core_rank(spec)
    if len(shape) < rank:
        raise ValueError(f"shape {shape} has fewer dims than its spec {spec!r}")
    return shape[: len(shape) - rank]


def batch_shape(x: Any) -> tuple[int, ...]:
    """The batch dims of a `data` instance.

    Args:
      x: the instance.

    Returns:
      Its leading dims; `()` for a single example.

    Raises:
      ValueError: if every field is None.
    """
    batch = _find_batch(x, _DATA)
    if batch is None:
        raise ValueError(f"{type(x).__name__} holds no arrays")
    return batch


# --- functions ----------------------------------------------------------------


@attrs.frozen
class _Argument:
    """One positional argument of a lifted call."""

    # Parameter name, for error messages.
    name: str
    # Its core spec.
    spec: str
    # What the caller passed.
    value: Any
    # Its own leading dims: `()` if shared by the whole batch, 1 where shared
    # along one dim.
    batch: tuple[int, ...]

    @classmethod
    def create(cls, name: str, spec: str, value: Any) -> "_Argument":
        """Work out the argument's batch dims.

        Args:
          name: parameter name.
          spec: core spec.
          value: what the caller passed.

        Returns:
          The argument; `...` and None have no batch dims.
        """
        batch = () if spec == _WHOLE else _find_batch(value, spec) or ()
        return cls(name, spec, value, batch)


def _common_batch(arguments: list[_Argument]) -> tuple[int, ...]:
    """The batch dims of a call: the arguments' own, broadcast together.

    Args:
      arguments: the call's arguments.

    Returns:
      The broadcast batch shape; `()` if no argument has one.

    Raises:
      ValueError: if two arguments have a different number of batch dims, or
        sizes that are neither equal nor 1; or if a PRNG key declared per
        example is shared between examples.
    """
    found = {a.name: a.batch for a in arguments if a.batch}
    try:
        batch = np.broadcast_shapes(*found.values())
    except ValueError:
        batch = None
    if batch is None or any(len(own) != len(batch) for own in found.values()):
        raise ValueError(
            "batch dims must be equal or 1, and all present or all absent "
            f"(add the missing ones as 1), got {found}"
        )
    for a in arguments:
        is_key = isinstance(a.value, jax.Array) and jnp.issubdtype(
            a.value.dtype, jax.dtypes.prng_key
        )
        if is_key and a.batch != batch and a.spec != _WHOLE:
            raise ValueError(
                f"{a.name}: keys {a.batch} for batch {batch} repeat the same noise; "
                "split them, or declare the key '...' to share it on purpose"
            )
    return batch


def _check_inputs(arguments: list[_Argument]) -> dict[str, Any]:
    """Check every argument, with core dims shared between all of them.

    Args:
      arguments: the call's arguments.

    Returns:
      The size of every named core dim; empty when eincheck is off.
    """
    dims: dict[str, Any] = {}
    # One group per batch shape: within a group, `batch` is a single value.
    for group in dict.fromkeys(a.batch for a in arguments):
        shapes: dict[str, tuple[Any, str]] = {}
        for a in arguments:
            if a.batch == group:
                shapes |= _shapes(f"argument {a.name}", a.value, a.spec)
        dims |= eincheck.check_shapes(**shapes, **{**dims, _BATCH: group})
    dims.pop(_BATCH, None)
    return dims


def _check_outputs(
    out: Any, specs: list[str], dims: dict[str, Any], batch: tuple[int, ...]
) -> None:
    """Check that every output has the whole batch and the inputs' core dims.

    Args:
      out: what the function returned; a tuple if it has several outputs.
      specs: core spec of each output.
      dims: core dims bound by the inputs.
      batch: the call's batch dims.
    """
    results = out if len(specs) > 1 else (out,)
    shapes: dict[str, tuple[Any, str]] = {}
    for i, (x, spec) in enumerate(zip(results, specs, strict=True)):
        shapes |= _shapes(f"output {i}", x, spec)
    eincheck.check_shapes(**shapes, **{**dims, _BATCH: batch})


@attrs.frozen
class _Signature:
    """A function's parameters and the core spec of each."""

    # The function's own signature.
    parameters: inspect.Signature
    # Core spec by name, for every parameter that is not keyword-only.
    inputs: dict[str, str]
    # Core spec of each output.
    outputs: list[str]

    @classmethod
    def create(cls, signature: str, function: Callable[..., Any]) -> "_Signature":
        """Match a signature string to a function.

        Args:
          signature: core specs, `"k f 2, k -> f 2"`.
          function: the function it describes.

        Returns:
          The validated signature.

        Raises:
          ValueError: if a spec is malformed or their number is wrong.
        """
        inputs, outputs = _parse(signature)
        for spec in (*inputs, *outputs):
            _lower(spec)  # fail at decoration, not at the first call
        parameters = inspect.signature(function)
        names = [
            p.name
            for p in parameters.parameters.values()
            if p.kind is not inspect.Parameter.KEYWORD_ONLY
        ]
        if len(names) != len(inputs):
            raise ValueError(f"{len(inputs)} input specs for parameters {names}")
        return cls(parameters, dict(zip(names, inputs, strict=True)), outputs)

    def bind(self, *args: Any, **kwargs: Any) -> tuple[list[_Argument], dict[str, Any]]:
        """Sort out the arguments of one call.

        Args:
          *args: the call's positional arguments.
          **kwargs: the call's keyword arguments.

        Returns:
          The arguments with specs, and the keyword-only ones.
        """
        bound = self.parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = [
            _Argument.create(name, spec, bound.arguments[name])
            for name, spec in self.inputs.items()
        ]
        return arguments, bound.kwargs


def check[**P, R](signature: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Check a function that handles leading dims itself.

    The body runs once, on the arguments exactly as passed. Their batch dims
    broadcast as the module docstring says, and every output must have the full
    broadcast batch. Free when eincheck is off.

    Args:
      signature: as for `lift`.

    Returns:
      The function decorator.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        """Wrap `function`.

        Args:
          function: the body, written for any leading dims.

        Returns:
          The checked function.
        """
        specs = _Signature.create(signature, function)

        @functools.wraps(function)
        def checked(*args: P.args, **kwargs: P.kwargs) -> R:
            """Check the arguments, call `function`, check its output.

            Args:
              *args: `function`'s arguments.
              **kwargs: `function`'s arguments.

            Returns:
              `function`'s output.
            """
            if not _should_do_checks():
                return function(*args, **kwargs)
            arguments, _ = specs.bind(*args, **kwargs)
            batch = _common_batch(arguments)
            dims = _check_inputs(arguments)
            out = function(*args, **kwargs)
            _check_outputs(out, specs.outputs, dims, batch)
            return out

        return checked

    return decorate


@attrs.frozen
class _Mapped:
    """A batched argument, ready to be split into examples."""

    # The argument without the batch dims it is shared along.
    value: Any
    # Per batch dim of the call, whether `value` still has it.
    varies: tuple[bool, ...]

    @classmethod
    def create(cls, argument: _Argument, batch: tuple[int, ...]) -> "_Mapped":
        """Drop the size-1 dims that the call's batch stretches.

        Args:
          argument: an argument with batch dims.
          batch: the call's batch dims.

        Returns:
          The argument, not copied along the dims it is shared along.
        """
        varies = tuple(
            own == full for own, full in zip(argument.batch, batch, strict=True)
        )
        index = tuple(slice(None) if v else 0 for v in varies)
        return cls(jax.tree.map(lambda x: x[index], argument.value), varies)

    def example(self, index: tuple[int, ...]) -> Any:
        """The value of one example.

        Args:
          index: the example's position in the call's batch.

        Returns:
          The value at core rank.
        """
        own = tuple(i for i, v in zip(index, self.varies, strict=True) if v)
        return jax.tree.map(lambda x: x[own], self.value)


def _vmap(
    body: Callable[..., Any], mapped: list[_Mapped], batch: tuple[int, ...]
) -> Any:
    """Run `body` over the batch with one `jax.vmap` per batch dim.

    Args:
      body: takes one example of each of `mapped`.
      mapped: the batched arguments.
      batch: the batch dims.

    Returns:
      `body`'s output as jax arrays, with leading dims `batch`.
    """
    for dim in reversed(range(len(batch))):  # the last dim is the innermost vmap
        body = jax.vmap(
            body, in_axes=tuple(0 if m.varies[dim] else None for m in mapped)
        )
    return body(*(m.value for m in mapped))


def _loop(
    body: Callable[..., Any], mapped: list[_Mapped], batch: tuple[int, ...]
) -> Any:
    """Call `body` on each example in turn and stack the results.

    Args:
      body: takes one example of each of `mapped`.
      mapped: the batched arguments.
      batch: the batch dims.

    Returns:
      `body`'s output as numpy arrays, with leading dims `batch`.

    Raises:
      ValueError: on an empty batch: nothing runs, so the output shape is unknown.
    """
    if 0 in batch:
        raise ValueError(f"cannot loop over the empty batch {batch}")
    outputs = [body(*(m.example(index) for m in mapped)) for index in np.ndindex(batch)]
    return jax.tree.map(
        lambda *xs: np.stack(xs).reshape(*batch, *np.shape(xs[0])), *outputs
    )


def lift[**P, R](
    signature: str, *, numpy: NumpyMode = NumpyMode.RAISE
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run a function written for one example over any leading dims.

    If any argument holds a jax array the body is `jax.vmap`ped, once per batch
    dim; otherwise `numpy` decides. Without batch dims the body is just called.

    Batch dims broadcast as the module docstring says: an argument is shared, not
    copied, along dims of size 1, and by every example if it has none. Keyword-only
    arguments are passed through untouched.

    A reduction in the body is per example: a masked mean over a whole batch is
    not the mean of lifted masked means, so do not lift it.

    Args:
      signature: core specs, one per non-keyword-only parameter (`...` for
        `self`) and one per output: `"k f 2, k -> f 2"`.
      numpy: what to do with a batch of numpy arrays.

    Returns:
      The function decorator.

    Raises:
      ValueError: on a malformed signature, or (at decoration) one that does not
        match the function's parameters.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        """Wrap `function`.

        Args:
          function: the body, written for one example.

        Returns:
          The batched function.
        """
        specs = _Signature.create(signature, function)

        @functools.wraps(function)
        def lifted(*args: P.args, **kwargs: P.kwargs) -> R:
            """Find the batch dims, check, run the body over them, check again.

            Args:
              *args: `function`'s arguments, with any batch dims.
              **kwargs: `function`'s arguments, with any batch dims.

            Returns:
              `function`'s output, with the batch dims in front.
            """
            arguments, keyword_only = specs.bind(*args, **kwargs)
            batch = _common_batch(arguments)
            dims = _check_inputs(arguments)

            def body(*examples: Any) -> Any:
                """Call `function` on one example of each batched argument.

                Args:
                  *examples: the batched arguments, at core rank.

                Returns:
                  `function`'s output for that example.
                """
                remaining = iter(examples)
                positional = [
                    next(remaining) if a.batch else a.value for a in arguments
                ]
                return cast(Any, function)(*positional, **keyword_only)

            mapped = [_Mapped.create(a, batch) for a in arguments if a.batch]
            leaves = jax.tree.leaves([[a.value for a in arguments], keyword_only])
            if not batch:
                out = body()
            elif numpy is NumpyMode.VMAP or any(
                isinstance(x, jax.Array) for x in leaves
            ):
                out = _vmap(body, mapped, batch)
            elif numpy is NumpyMode.LOOP:
                out = _loop(body, mapped, batch)
            else:
                raise TypeError(
                    f"{getattr(function, '__name__', function)}: numpy batch {batch} needs "
                    "numpy=NumpyMode.LOOP (slow) or NumpyMode.VMAP (returns jax)"
                )
            _check_outputs(out, specs.outputs, dims, batch)
            return out

        return lifted

    return decorate
