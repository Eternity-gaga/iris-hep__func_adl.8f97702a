from __future__ import annotations

import ast
import copy
import inspect
import logging
from dataclasses import dataclass, is_dataclass, make_dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    get_type_hints,
)

from .object_stream import ObjectStream
from .util_ast import as_literal, scan_for_metadata
from .util_types import (
    get_args,
    get_method_and_class,
    get_origin,
    is_iterable,
    resolve_type_vars,
    unwrap_iterable,
)

# Internal named tuple containing info for a global function
# definitions. Functions with these names can be used inline
# in func_adl expressions, and will trigger the processor and
# also be subject to normal argument resolution.
U = TypeVar("U")
_FuncAdlFunction = NamedTuple(
    "_FuncAdlFunction",
    [
        ("name", str),
        ("function", Callable),
        (
            "processor_function",
            Optional[
                Callable[
                    [ObjectStream[U], ast.Call], Tuple[ObjectStream[U], ast.AST]  # type: ignore
                ]
            ],
        ),
    ],
)
_global_functions: Dict[str, _FuncAdlFunction] = {}


def _load_default_global_functions():
    "Define the python standard functions that map straight through"
    # TODO: Add in other functions

    def my_abs(x: float) -> float: ...  # noqa
    def my_len(x: Iterable) -> int: ...  # noqa

    _global_functions["abs"] = _FuncAdlFunction("abs", my_abs, None)
    _global_functions["len"] = _FuncAdlFunction("len", my_len, None)


_load_default_global_functions()


V = TypeVar("V")


def register_func_adl_function(
    function: Callable,
    processor_function: Optional[
        Callable[[ObjectStream[V], ast.Call], Tuple[ObjectStream[V], ast.AST]]
    ],
) -> None:
    """Register a new function for use inside a func_adl expression.

    * A function registered will have its arguments filled in - defaults,
    keywords converted to positional, etc.
    * If a processor function is provided, it will be called as the call
    site si being examined. Any bit can be modified.

    Args:
        function (Callable): The type definition for the function (type st)
        processor_function (Callable[[ObjectStream[T], ast.Call],
            Tuple[ObjectStream[T], ast.AST]]):
            The processor function that can modify the stream, etc.
    """
    info = _FuncAdlFunction(function.__name__, function, processor_function)  # type: ignore
    _global_functions[info.name] = info


W = TypeVar("W")


def func_adl_callable(
    processor: Optional[
        Callable[[ObjectStream[W], ast.Call], Tuple[ObjectStream[W], ast.AST]]
    ] = None,
):
    """Decorator that will declare a function that can be used inline in
    a `func_adl` expression. The body of the function, what the backend
    translates it to, must be given by another route (e.g. via `MetaData`
    and the `processor` argument).

    ```python
    @func_adl_callable
    def my_func(arg1: float, arg2: float = 10) -> float:
        ...
    ```

    This example will declare `my_func`. If it is used like this:
    `Select(lambda x: my_func(arg1=x))`, it will be translated into
    a call sent to the backend that looks like `Select(lambda x: my_func(x, 10))`.

    If `processor` is provided, it will be called as the call site is being
    processed. One can add items to the `ObjectStream` or even modify/check the
    arguments of the call. An example:

    ```python
    def processor(s: ObjectStream[T], a: ast.Call) -> Tuple[ObjectStream[T], ast.Call]:
        new_s = s.MetaData({'j': 'func_stuff'})
        return new_s, a

    @func_adl_callable(MySqrtProcessor)
    def MySqrt(x: float) -> float:
        ...
    ```

    Args:
        processor (Optional[Callable[[ObjectStream[W], ast.Call],
                  Tuple[ObjectStream[W], ast.AST]]], optional): [description]. Defaults to None.
    """

    # TODO: Do we really need to register this inside the decorator? Can we just register
    #       and return the function?
    def decorate(function: Callable):
        register_func_adl_function(function, processor)
        return function

    return decorate


def _find_keyword(
    keywords: List[ast.keyword], name: str
) -> Tuple[Optional[ast.AST], List[ast.keyword]]:
    """Find an argument in a keyword list.

    Returns:
        [type]: The argument or None if not found.
    """
    for kw in keywords:
        if kw.arg == name:
            new_kw = list(keywords)
            new_kw.remove(kw)
            return kw.value, new_kw
    return None, keywords


@dataclass
class CollectionClassInfo:
    "Info for a collection class"

    obj_type: Type


_g_collection_classes: Dict[Type, CollectionClassInfo] = {}


StreamItem = TypeVar("StreamItem")


@dataclass
class PropertyCallbackInfo(Generic[StreamItem]):
    "Info for a property parameterized callback"

    # Callback
    callback: Callable[
        [ObjectStream[StreamItem], ast.Call, Any], Tuple[ObjectStream[StreamItem], ast.Call, Type]
    ]


_g_parameterized_callbacks: Dict[property, PropertyCallbackInfo] = {}


C_TYPE = TypeVar("C_TYPE")


def register_func_adl_os_collection(c: C_TYPE) -> C_TYPE:
    """Register a func_adl collections

    Args:
        c (type): Class to register

    Returns:
        [type]: [description]
    """
    _g_collection_classes[c] = CollectionClassInfo(c)  # type: ignore
    return c


@register_func_adl_os_collection
class ObjectStreamInternalMethods(ObjectStream[StreamItem]):
    """There are a number of methods and manipulations that are not
    available at the event level, but are at the collection level. For default
    behavior, we collect those here.

    If you have a custom type for your collections, it would probably be easiest to
    in inherit from this and add your own custom methods on top of this.

    Note that these methods are *never* called. The key part of this is following
    the `item_type` through!! This is because this package does not yet know how
    to follow generics in python at runtime (think of this as poor man's type resolution).
    """

    def __init__(self, a: ast.AST, item_type: Union[Type, object]):
        super().__init__(a, item_type)  # type: ignore

    @property
    def item_type(self) -> Type:
        return self._item_type

    def First(self) -> StreamItem:
        return self.item_type  # type: ignore

    def Count(self) -> int: ...  # noqa

    # TODO: Add all other items that belong here


def _load_g_collection_classes():
    "Use for testing to reset a global collection"
    register_func_adl_os_collection(ObjectStreamInternalMethods)


def func_adl_callback(
    callback: Callable[
        [ObjectStream[StreamItem], ast.Call], Tuple[ObjectStream[StreamItem], ast.Call]
    ],
):
    """Decorator to use on either classes or class methods that participate
    in `func_adl` queries. As these classes are traversed by the `func-adl`
    query, the given callback will be called.

    This allows the system to inject `MetaData` and other things into the query
    stream modifying the query on the fly.

    - If applied at the class level, the call back will be invoked any time any
      method is invoked on this class
    - If applied at the method level, when the method is invoked it will be applied.
    - If applied at both levels, the class level callback will be invoked first.

    Args:
        callback (Callable[[ObjectStream[StreamItem], ast.Call],
            Tuple[ObjectStream[StreamItem], ast.Call]]): Callback when object or function is used.
    """

    def decorator(cls: C_TYPE) -> C_TYPE:
        cls._func_adl_type_info = callback  # type: ignore
        return cls

    return decorator


TProp = TypeVar("TProp")


def func_adl_parameterized_call(
    cb: Callable[
        [ObjectStream[StreamItem], ast.Call, Any], Tuple[ObjectStream[StreamItem], ast.Call, Type]
    ],
) -> Callable[[TProp], TProp]:
    """Mark a property access to be treated as a parameterized callback, with `cb` being called
    when the callback is detected. The parameters from the slice operations are passed to the
    callback, but removed from the AST.

    ```python
    jet.getAttribute[cpp_float]('my_attrib')
    ```

    Gets transformed to `jet.getAttribute('my_attrib')`, and then `cb` is called with the current
    stream object (so `MetaData` can be added), the transformed ast (so it can be modified if
    desired), and `cpp_float`.

    The callback must return the updated stream, the updated (or not) ast, and the resulting type
    from the call (like `float`).

    Args:
        cb (Callable[ [ObjectStream[StreamItem], ast.Call, Any],
            Tuple[ObjectStream[StreamItem], ast.Call, Type] ]):
            The callback to be invoked when this node is found in the ast.

    Returns:
        Callable[[TProp], TProp]: Decorator function to capture a property object.
    """

    def decorator(c: TProp) -> TProp:
        if not isinstance(c, property):
            raise ValueError(f"Parameterized methods must start with proper definition ({c})")
        _g_parameterized_callbacks[c] = PropertyCallbackInfo(cb)
        return c

    return decorator


def _fill_in_default_arguments(func: Callable, call: ast.Call) -> Tuple[ast.Call, Type]:
    """Given a call and the function definition:

    * Defaults are filled in
    * A keyword argument that is positional is moved to the end
    * A follower is left to the original to help with recovering modifications to
      nested expressions.

    # TODO: Use python's signature bind to do this:
    #   https://docs.python.org/3/library/inspect.html#inspect.Signature.bind)

    Args:
        func (Callable): The function definition
        call (ast.Call): The ast call site to be modified

    Raises:
        ValueError: Missing arguments, etc.

    Returns:
        Tuple[ast.Call, Type]: The modified call site and return type.
    """
    sig = inspect.signature(func)
    i_arg = 0
    arg_array = list(call.args)
    keywords = list(call.keywords)
    for param in sig.parameters.values():
        if param.name != "self":
            if len(arg_array) <= i_arg:
                # See if they specified it as a keyword
                a, keywords = _find_keyword(keywords, param.name)
                if a is not None:
                    arg_array.append(a)  # type: ignore
                elif param.default is not param.empty:
                    a = as_literal(param.default)
                    arg_array.append(a)
                else:
                    raise ValueError(f"Argument {param.name} is required")

    # If we are making a change to the call, put in a reference back to the
    # original call.
    if len(arg_array) != len(call.args):
        old_call_ast = call
        call = copy.copy(call)
        call.args = arg_array
        call.keywords = keywords
        call._old_ast = old_call_ast  # type: ignore

    # Mark the return type - especially if it is missing
    t_info = get_type_hints(func)
    return_type = Any
    if "return" in t_info:
        return_type = t_info["return"]
    else:
        logging.getLogger(__name__).warning(
            f"Missing return annotation for {func.__name__}" " - assuming Any"
        )
        return_type = Any

    return call, return_type  # type: ignore


def fixup_ast_from_modifications(transformed_ast: ast.AST, original_ast: ast.Call) -> ast.Call:
    "Update the ast, if needed, with modifications"

    class arg_fixer(ast.NodeVisitor):
        def __init__(self, old_copy):
            self._old_copy = old_copy
            self._new_copy = None

        @property
        def redone_ast(self) -> ast.Call:
            if self._new_copy is not None:
                return self._new_copy
            assert self._old_copy is not None
            return self._old_copy

        def _update_copy(self):
            if self._new_copy is None:
                self._new_copy = copy.copy(self._old_copy)
                self._old_copy = None

        def visit_Call(self, node: ast.Call):
            self.generic_visit(node)
            orig_ast = getattr(node, "_old_ast", None)
            if orig_ast is None:
                return node

            self._update_copy()
            n_old_args = len(orig_ast.args)
            for a in node.args[n_old_args:]:
                orig_ast.args.append(a)
            orig_ast.func = node.func

    fixer = arg_fixer(original_ast)
    fixer.visit(transformed_ast)
    return fixer.redone_ast


@dataclass
class _MethodObjectCandidate:
    """Candidate object for a particular call"""

    # The object type the method is actually getting called on
    obj_type: type

    # The object the method is defined on
    # In case of inheritance this is different than above
    method_class: type

    # The method itself
    method: Callable


@dataclass
class _MethodTypeReturnInfo:
    """For a particular method call, the return info"""

    # Update version of the ast
    node: ast.Call

    # Return type
    return_type: Union[Type, object]

    # If full type resolution was done (e.g. lambda following), or
    # if there were no lambda arguments to follow.
    full_type_resolution: bool

    # The object we actually did the call against
    obj_info: Optional[_MethodObjectCandidate]


T = TypeVar("T")


def remap_by_types(
    o_stream: ObjectStream[T], var_type_mapping: Dict[str, Any], a: ast.AST
) -> Tuple[ObjectStream[T], ast.AST, Type]:
    """Remap a call by a type. Given the type of `var_name` it will do its best
    to follow the objects types through the expression.

    Note:
      * Complex expressions are supported, like addition, etc.
      * Method calls are well followed
      * This isn't a complete type follower, unfortunately.

    Raises:
        ValueError: Forgotten arguments, etc.

    Returns:
        ObjectStream[T]
        ast: Updated stream and call site with
        Type: The return type of the expression given. `Any` means it couldn't
    """
    S = TypeVar("S")

    class type_transformer(ast.NodeTransformer, Generic[S]):

        def __init__(self, o_stream: ObjectStream[S]):
            self._stream = o_stream
            self._type_map: Dict[str, Type] = {}
            self._node_type_map: Dict[ast.AST, Type] = {}

        @property
        def stream(self) -> ObjectStream[S]:
            return self._stream

        def lookup_type(self, name: Union[str, object]) -> Type:
            if isinstance(name, str):
                return self._type_map.get(name, Any)
            elif isinstance(name, ast.AST):
                return self._node_type_map.get(name, Any)
            return Any

        def process_method_call_on_stream_obj(self, obj_info: CollectionClassInfo, 
                call_method_name: str, call_node: ast.Call, item_type: type) -> Optional[Tuple[ast.AST, Any]]:
            # Try to find the method in the collection class
            method = getattr(obj_info.obj_type, call_method_name, None)
            if method is None:
                return None

            # Process the call
            new_node = self.process_method_call(call_node, obj_info.obj_type)
            return_type = get_type_hints(method).get('return', Any)
            return new_node, return_type

        def type_follow_in_callbacks(self, m_name: str, call_site_info: _MethodObjectCandidate,
                r_node: ast.Call) -> Optional[_MethodTypeReturnInfo]:
            # Check for class-level callback
            callback = getattr(call_site_info.method_class, '_func_adl_type_info', None)
            if callback is not None:
                new_stream, new_node = callback(self.stream, r_node)
                return_type = get_type_hints(call_site_info.method).get('return', Any)
                return _MethodTypeReturnInfo(new_node, return_type, True, call_site_info)

            return None

        def process_method_callbacks(self, obj_type: type, node: ast.AST, call_method) -> ast.Call:
            # Check for callbacks and apply them
            callback = getattr(obj_type, '_func_adl_type_info', None)
            if callback is not None:
                new_stream, new_node = callback(self.stream, node)
                self._stream = new_stream
                return new_node
            return node

        def process_method_call(self, node: ast.Call, obj_type: type) -> ast.AST:
            # Get the method being called
            if not isinstance(node.func, ast.Attribute):
                return node

            method_name = node.func.attr
            method = getattr(obj_type, method_name, None)
            if method is None:
                return node

            # Fill in default arguments
            new_node, return_type = _fill_in_default_arguments(method, node)
        
            # Process callbacks
            new_node = self.process_method_callbacks(obj_type, new_node, method)

            # Track return type
            self._node_type_map[new_node] = return_type
            return new_node

        def process_function_call(self, node: ast.Call, func_info: _FuncAdlFunction) -> ast.AST:
            # Fill in default arguments
            new_node, return_type = _fill_in_default_arguments(func_info.function, node)
        
            # Process processor function if exists
            if func_info.processor_function is not None:
                new_stream, new_node = func_info.processor_function(self.stream, new_node)
                self._stream = new_stream

            # Track return type
            self._node_type_map[new_node] = return_type
            return new_node

        def process_parameterized_method_call(self, node: ast.Call, obj_type: Type, 
                attr_name: str, slice: ast._SliceT, func: ast.Attribute) -> ast.Call:
            # Get the property being called
            prop = getattr(obj_type, attr_name, None)
            if prop not in _g_parameterized_callbacks:
                return node

            # Process the callback
            callback_info = _g_parameterized_callbacks[prop]
            slice_value = as_literal(slice)
            new_stream, new_node, return_type = callback_info.callback(self.stream, node, slice_value)
            self._stream = new_stream
            self._node_type_map[new_node] = return_type
            return new_node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            # Handle method calls
            if isinstance(node.func, ast.Attribute):
                # Get the object type
                obj_node = node.func.value
                obj_type = self.lookup_type(obj_node)
            
                # Handle parameterized methods (obj.method[param]())
                if isinstance(node.func.ctx, ast.Load) and isinstance(obj_node, ast.Attribute):
                    return self.process_parameterized_method_call(node, obj_type, 
                        node.func.attr, node.args[0], node.func)

                # Regular method call
                return self.process_method_call(node, obj_type)

            # Handle function calls
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name in _global_functions:
                    return self.process_function_call(node, _global_functions[func_name])

            return node

        def visit_Lambda(self, node: ast.Lambda) -> Any:
            # Don't process lambda bodies until they are called
            return node

        def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
            self.generic_visit(node)
            self._node_type_map[node] = self.lookup_type(node.operand)
            return node

        def visit_BinOp(self, node: ast.BinOp) -> Any:
            self.generic_visit(node)
            left_type = self.lookup_type(node.left)
            right_type = self.lookup_type(node.right)
            self._node_type_map[node] = left_type  # Simplistic - could be improved
            return node

        def visit_BoolOp(self, node: ast.BoolOp) -> Any:
            self.generic_visit(node)
            self._node_type_map[node] = bool
            return node

        def visit_Compare(self, node: ast.Compare) -> Any:
            self.generic_visit(node)
            self._node_type_map[node] = bool
            return node

        def visit_IfExp(self, node: ast.IfExp) -> Any:
            self.generic_visit(node)
            body_type = self.lookup_type(node.body)
            orelse_type = self.lookup_type(node.orelse)
            self._node_type_map[node] = body_type  # Simplistic - could be improved
            return node

        def visit_Subscript(self, node: ast.Subscript) -> Any:
            self.generic_visit(node)
            value_type = self.lookup_type(node.value)
            if hasattr(value_type, '__getitem__'):
                self._node_type_map[node] = Any  # Could be improved with proper generic handling
            else:
                self._node_type_map[node] = Any
            return node

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id in self._type_map:
                self._node_type_map[node] = self._type_map[node.id]
            return node

        def visit_Dict(self, node: ast.Dict) -> Any:
            self.generic_visit(node)
            self._node_type_map[node] = Dict[Any, Any]  # Simplistic - could be improved
            return node

        def visit_Constant(self, node: ast.Constant) -> Any:
            self._node_type_map[node] = type(node.value)
            return node

        def visit_Attribute(self, node: ast.Attribute) -> Any:
            self.generic_visit(node)
            value_type = self.lookup_type(node.value)
            if hasattr(value_type, node.attr):
                attr = getattr(value_type, node.attr)
                if isinstance(attr, property):
                    self._node_type_map[node] = get_type_hints(attr.fget).get('return', Any)
                else:
                    self._node_type_map[node] = get_type_hints(attr).get('return', Any)
            else:
                self._node_type_map[node] = Any
            return node

    tt = type_transformer(o_stream)
    r_a = tt.visit(a)

    return tt.stream, r_a, tt.lookup_type(a)


def remap_from_lambda(
    o_stream: ObjectStream[T], l_func: ast.Lambda, known_types: Dict[str, Any]
) -> Tuple[ObjectStream[T], ast.Lambda, Type]:
    """Helper function that will translate the contents of lambda
    function with inline methods and special functions.

    Returns:
        ObjectStream[T]
        ast.AST: Updated stream and lambda function
        Type: Return type of the lambda function, Any if not known.
    """
    assert len(l_func.args.args) == 1
    orig_type = o_stream.item_type
    var_name = l_func.args.args[0].arg
    stream, new_body, return_type = remap_by_types(
        o_stream, {var_name: orig_type} | known_types, l_func.body
    )
    return stream, ast.Lambda(l_func.args, new_body), return_type  # type: ignore


def reset_global_functions():
    """Resets all the global functions we know about.

    Generally only used between tests.
    """
    global _global_functions, _g_collection_classes, _g_parameterized_callbacks
    _global_functions = {}
    _load_default_global_functions()
    _g_collection_classes = {}
    _load_g_collection_classes()
    _g_parameterized_callbacks = {}
